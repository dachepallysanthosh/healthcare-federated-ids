"""Bounded, schema-checked reads and atomic publication of completed runs."""

import csv
import json
import re
import tempfile
from contextlib import contextmanager
from datetime import datetime, timezone
from math import isfinite
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
from safetensors.torch import load_file, save_file

from app.data import Preprocessing, csv_rows, gateway_names
from app.evaluation import APPROACHES, THRESHOLD, predict, summary
from app.model import FlowMLP

ROOT = Path(__file__).resolve().parents[1] / "runs"
RUN_ID = re.compile(r"(?:demo|ciciomt2024)-(?:iid|non-iid)-\d{8}T\d{12}Z-[a-f0-9]{8}")
MAX_REPLAY = 120


def checked_root(root):
    if root.resolve() != root or (root.exists() and not root.is_dir()):
        raise ValueError("The application run directory must be a regular local directory.")
    return root


def checked_file(directory, filename, maximum):
    path = directory / filename
    if path.is_symlink() or path.resolve() != path or not path.is_file():
        raise ValueError(f"Missing or invalid run artifact {filename}.")
    if not 0 < path.stat().st_size <= maximum:
        raise ValueError(f"Run artifact {filename} exceeds its size limit or is empty.")
    return path


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


@contextmanager
def new_run(mode, partition, root=None):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_id = f"{mode}-{partition}-{stamp}-{uuid4().hex[:8]}"
    if not RUN_ID.fullmatch(run_id):
        raise ValueError("Unknown experiment mode or partition.")
    root = checked_root(root or ROOT)
    root.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root, prefix=".writing-") as directory:
        staging = Path(directory) / "artifacts"
        staging.mkdir()
        yield staging, run_id
        staging.rename(root / run_id)


def list_runs(root=None):
    root = checked_root(root or ROOT)
    if not root.exists():
        return []
    return sorted((entry.name for entry in root.iterdir()
                   if RUN_ID.fullmatch(entry.name) and entry.is_dir() and not entry.is_symlink()),
                  key=lambda name: name.split("-")[-2], reverse=True)


def read_json(directory, filename):
    path = checked_file(directory, filename, 2_000_000)
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, RecursionError) as exc:
        raise ValueError(f"Run artifact {filename} contains invalid JSON.") from exc


def paths(run_id, root):
    if not isinstance(run_id, str) or not RUN_ID.fullmatch(run_id):
        raise ValueError("Invalid run identifier.")
    directory = checked_root(root or ROOT) / run_id
    if directory.resolve() != directory or not directory.is_dir():
        raise ValueError("Run directory is missing or invalid.")
    return directory


def read_run(run_id, root=None):
    directory = paths(run_id, root)
    config = read_json(directory, "config.json")
    if (not isinstance(config, dict) or config.get("format_version") != 1
            or config.get("run_id") != run_id or config.get("threshold") != THRESHOLD
            or config.get("mode") not in ("demo", "ciciomt2024")
            or not run_id.startswith(f'{config.get("mode")}-{config.get("partition")}-')
            or type(config.get("seed")) is not int or not 0 <= config["seed"] < 2**32
            or type(config.get("rounds")) is not int
            or not 1 <= config["rounds"] <= 100
            or config.get("gateways") != list(gateway_names(config.get("clients")))):
        raise ValueError("Run configuration is invalid. Regenerate the run.")
    spec = Preprocessing.read(read_json(directory, "schema.json"), config["mode"])
    metrics = read_json(directory, "metrics.json")
    history = read_json(directory, "history.json")
    check_metrics(metrics, config["gateways"])
    check_history(history, config)
    return directory, config, spec, metrics, history


def check_summary(record):
    matrix = record.get("confusion_matrix") if isinstance(record, dict) else None
    if not isinstance(matrix, list) or len(matrix) != 2 or any(
        not isinstance(row, list) or len(row) != 2
        or any(type(count) is not int or count < 0 for count in row) for row in matrix
    ):
        raise ValueError("Run metrics contain an invalid confusion matrix.")
    expected = summary(*(matrix[0] + matrix[1]))
    if any(key not in record or record[key] != value for key, value in expected.items()):
        raise ValueError("Run metrics disagree with the confusion matrix.")


def check_metrics(metrics, gateways):
    evaluation = metrics.get("evaluation") if isinstance(metrics, dict) else None
    if (not isinstance(evaluation, dict) or "All gateways" not in evaluation
            or evaluation.keys() - {"All gateways", *gateways}):
        raise ValueError("Run metrics contain invalid evaluation scopes.")
    for results in evaluation.values():
        if not isinstance(results, dict) or results.keys() != APPROACHES.keys():
            raise ValueError("Run metrics are missing one or more model comparisons.")
        for record in results.values():
            check_summary(record)
        class_counts = {(record["benign"], record["attack"]) for record in results.values()}
        if len(class_counts) != 1:
            raise ValueError("Model comparisons must have the same held-out class counts.")


def check_history(history, config):
    if not isinstance(history, list) or len(history) != config["rounds"]:
        raise ValueError("Run history does not match the configured round count.")
    client_ids = {str(i) for i in range(config["clients"])}
    audit_presence = set()
    for number, record in enumerate(history, start=1):
        check_summary(record)
        loss = record.get("validation_loss")
        if (record.get("round") != number or type(loss) not in {int, float} or loss < 0
                or (type(loss) is float and not isfinite(loss))):
            raise ValueError("Run history contains an invalid round or validation loss.")
        has_audit = "client_fit_tensor_bytes" in record
        audit_presence.add(has_audit)
        if has_audit:
            counts = record.get("fit_examples_by_client")
            size = record["client_fit_tensor_bytes"]
            if (type(size) is not int or size <= 0 or not isinstance(counts, dict)
                    or counts.keys() != client_ids
                    or any(type(count) is not int or count <= 0 for count in counts.values())):
                raise ValueError("Run history contains an invalid federation audit.")
    if len(audit_presence) > 1:
        raise ValueError("Run history contains an incomplete federation audit.")


def persist(directory, config, spec, metrics, history, replay, models):
    for name, value in (("config", config), ("schema", spec.manifest()),
                        ("metrics", metrics), ("history", history)):
        write_json(directory / f"{name}.json", value)
    replay.to_csv(directory / "replay.csv", index=False)
    for name, model in models.items():
        save_file(model.state_dict(), str(directory / f"{name}.safetensors"))


def replay_predictions(run, approach, scope, batch=12):
    directory, config, spec, _, _ = run
    if approach not in APPROACHES:
        raise ValueError("Unknown approach.")
    if scope not in ("All gateways", *config["gateways"]):
        raise ValueError("Unknown replay scope.")
    if type(batch) is not int or batch <= 0:
        raise ValueError("Replay batch size must be a positive integer.")
    path = checked_file(directory, "replay.csv", 256_000)
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle, strict=True)
        try:
            header = next(reader, [])
            if tuple(header) != (*spec.features, "gateway", "label"):
                raise ValueError("Replay schema or feature order is invalid.")
            if sum(1 for _ in csv_rows(reader, len(header))) > MAX_REPLAY:
                raise ValueError("Replay exceeds the saved row limit.")
        except csv.Error as exc:
            raise ValueError("Replay CSV is malformed.") from exc
        handle.seek(0)
        replay = pd.read_csv(handle, float_precision="round_trip")
    if (not replay.gateway.isin(range(config["clients"])).all()
            or not replay.label.isin([0, 1]).all()):
        raise ValueError("Replay gateway or label values are invalid.")
    if scope != "All gateways":
        replay = replay.loc[replay.gateway == config["gateways"].index(scope)]
    replay = replay.head(batch)
    if replay.empty:
        return pd.DataFrame()
    x = spec.transform(replay.iloc[:, :-2])
    assigned = replay.gateway.to_numpy(dtype=int)
    names = [f"local_{i}" for i in np.unique(assigned)] if approach == "local" else [approach]
    models = {}
    for name in names:
        model = FlowMLP(len(spec.features))
        state = load_file(str(checked_file(directory, f"{name}.safetensors", 64_000)), device="cpu")
        expected = model.state_dict()
        if state.keys() != expected.keys() or any(
            state[k].shape != expected[k].shape or state[k].dtype != expected[k].dtype for k in expected
        ):
            raise ValueError("Saved model weights do not match the run schema.")
        if any(not value.isfinite().all() for value in state.values()):
            raise ValueError("Saved model contains nonfinite weights.")
        model.load_state_dict(state)
        models[name] = model
    probabilities = predict(approach, models, x, assigned)
    return pd.DataFrame({"Simulated gateway": replay.gateway.map(dict(enumerate(config["gateways"]))),
                         "Predicted label": np.where(probabilities >= THRESHOLD, "Attack", "Benign"),
                         "Attack score": probabilities,
                         "Known label": replay.label.map({0: "Benign", 1: "Attack"})})
