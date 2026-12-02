"""Reproducible CPU experiment entry point for official CICIoMT2024 CSVs."""

import argparse
import hashlib
import platform
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

from app.artifacts import MAX_REPLAY, new_run, persist
from app.data import benchmark, counts, fingerprint, gateway_names, partition
from app.evaluation import APPROACHES, THRESHOLD, classification, predict
from app.federation import GatewayClient, simulate
from app.model import FlowMLP, fit, parameters, set_parameters


@dataclass(frozen=True)
class Settings:
    seed: int = 42
    clients: int = 3
    rounds: int = 5
    local_epochs: int = 1
    partition: str = "non-iid"
    batch_size: int = 64
    learning_rate: float = 0.003

    def validate(self):
        gateway_names(self.clients)
        if not 0 <= self.seed < 2**32:
            raise ValueError("Seed must be between 0 and 4294967295.")
        if not 1 <= self.rounds <= 100 or not 1 <= self.local_epochs <= 20:
            raise ValueError("Choose 1–100 rounds and 1–20 local epochs.")
        if not 1 <= self.batch_size <= 4096 or not 0 < self.learning_rate <= 1:
            raise ValueError("Choose a batch size of 1–4096 and learning rate in (0, 1].")
        if self.partition not in {"iid", "non-iid"}:
            raise ValueError("Choose iid or non-iid partitioning.")


def arguments(parser):
    defaults = Settings()
    for name in ("seed", "clients", "rounds", "local_epochs", "batch_size", "learning_rate"):
        default = getattr(defaults, name)
        parser.add_argument(f"--{name.replace('_', '-')}", default=default, type=type(default))
    parser.add_argument("--partition", choices=("iid", "non-iid"), default=defaults.partition)


def run(dataset, settings, mode, limit=None, root=None):
    settings.validate()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(settings.seed)
    names = gateway_names(settings.clients)
    spec = dataset.spec
    train, valid, test = dataset.train, dataset.validation, dataset.test
    if min(len(train), len(valid), len(test)) < settings.clients:
        raise ValueError("Each split needs at least one row per gateway. Raise the sample cap or use fewer gateways.")
    columns = list(spec.features)
    t_idx = partition(train.label.to_numpy(), settings.clients, settings.seed + 101, settings.partition)
    v_idx = partition(valid.label.to_numpy(), settings.clients, settings.seed + 102, "iid")
    e_idx = partition(test.label.to_numpy(), settings.clients, settings.seed + 103, "iid")
    train_parts = [train.iloc[idx] for idx in t_idx]
    valid_parts = [valid.iloc[idx] for idx in v_idx]
    initial = parameters(FlowMLP(len(columns)))

    def arrays(frame):
        return spec.transform(frame.loc[:, columns]), frame.label.to_numpy(dtype=np.int64)

    def fresh_model():
        model = FlowMLP(len(columns))
        set_parameters(model, initial)
        return model

    clients = [GatewayClient(arrays(local), arrays(validation), settings, index)
               for index, (local, validation) in enumerate(zip(train_parts, valid_parts, strict=True))]
    global_weights, history = simulate(clients, initial, settings.rounds)
    models = {"fedavg": fresh_model(), "central": fresh_model()}
    set_parameters(models["fedavg"], global_weights)
    epochs = settings.rounds * settings.local_epochs
    for index, client in enumerate(clients):
        model = fresh_model()
        fit(model, *client.train, epochs, settings.seed + index,
            settings.batch_size, settings.learning_rate)
        models[f"local_{index}"] = model

    # The pooled baseline gets public/synthetic training rows after Flower returns.
    fit(models["central"], *arrays(train), epochs, settings.seed + 500,
        settings.batch_size, settings.learning_rate)

    assigned = np.empty(len(test), dtype=int)
    for index, idx in enumerate(e_idx):
        assigned[idx] = index
    x, y = arrays(test)
    metrics = {"data_mode": mode, "evaluation": {scope: {} for scope in ("All gateways", *names)},
               "split_totals": {k: counts(v) for k, v in (("train", train), ("validation", valid), ("test", test))},
               "gateways": {name: {"train": counts(train_parts[i]), "validation": counts(valid_parts[i]),
                                    "test": counts(test.iloc[e_idx[i]])} for i, name in enumerate(names)}}
    for approach in APPROACHES:
        score = predict(approach, models, x, assigned)
        metrics["evaluation"]["All gateways"][approach] = classification(y, score)
        for name, indices in zip(names, e_idx, strict=True):
            metrics["evaluation"][name][approach] = classification(y[indices], score[indices])

    replay_idx = np.concatenate([idx[:MAX_REPLAY // settings.clients] for idx in e_idx])
    replay_idx = np.random.default_rng(settings.seed + 104).permutation(replay_idx)
    replay = test.iloc[replay_idx].loc[:, columns].assign(gateway=assigned[replay_idx], label=y[replay_idx])
    digest = hashlib.sha256(fingerprint(test, spec).astype("<u8").tobytes())
    digest.update(y.astype("<i8").tobytes())
    digest.update(assigned.astype("<i8").tobytes())
    with new_run(mode, settings.partition, root) as (directory, run_id):
        config = {**asdict(settings), "run_id": run_id, "format_version": 1, "data_mode": mode, "mode": mode,
                  "gateways": list(names), "threshold": THRESHOLD, "per_class_limit": limit,
                  "held_out_sha256": digest.hexdigest(), "data_audit": dataset.audit,
                  "baseline_epochs": epochs, "architecture": [len(columns), 64, 32, 1],
                  "device": "cpu", "python": platform.python_version(),
                  "versions": {pkg: version(pkg) for pkg in ("numpy", "pandas", "scikit-learn", "torch",
                                                               "flwr", "streamlit", "safetensors", "pytest",
                                                               "cryptography", "pillow", "websockets")}}
        persist(directory, config, spec, metrics, history, replay, models)
    return run_id


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    arguments(parser)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--per-class-limit", type=int, default=6000)
    options = vars(parser.parse_args())
    data_dir = options.pop("data_dir")
    limit = options.pop("per_class_limit")
    settings = Settings(**options)
    try:
        settings.validate()
        dataset = benchmark(data_dir, settings.seed, limit, settings.clients)
        run_id = run(dataset, settings, "ciciomt2024", limit)
    except (ValueError, OSError) as exc:
        parser.exit(2, f"Benchmark input error: {exc}\n")
    print(f"Completed CICIoMT2024 feature CSV run: runs/{run_id}")


if __name__ == "__main__":
    main()
