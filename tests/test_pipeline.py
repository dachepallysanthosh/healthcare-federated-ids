import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from flwr.client import NumPyClient
from flwr.common import ndarrays_to_parameters
from streamlit.testing.v1 import AppTest

from app import artifacts, train
from app.data import CIC, synthetic
from app.evaluation import APPROACHES, classification
from app.federation import simulate
from app.train import Settings, run

DASHBOARD = Path(__file__).resolve().parents[1] / "dashboard.py"


def test_binary_metrics_and_undefined_values():
    result = classification(np.array([0, 0, 0, 1, 1]),
                            np.array([.1, .9, .3, .8, .2]))
    assert result["confusion_matrix"] == [[2, 1], [1, 1]]
    assert result["attack_precision"] == result["attack_recall"] == .5
    assert result["false_positive_rate"] == pytest.approx(1 / 3)
    assert result["macro_f1"] == pytest.approx((2 / 3 + 1 / 2) / 2)
    undefined = classification(np.array([0, 0]), np.array([.1, .2]))
    assert undefined["macro_f1"] is None
    assert undefined["attack_recall"] is None
    assert undefined["attack_precision"] is None
    assert undefined["false_positive_rate"] == 0
    with pytest.raises(ValueError, match="binary label"):
        classification([0, 2], [.1, .2])
    with pytest.raises(ValueError, match="finite"):
        classification([0, 1], [.1, np.nan])


class FixedClient(NumPyClient):
    def __init__(self, weight, n):
        self.weight = weight
        self.n = n

    def fit(self, parameters, config):
        return [np.array([self.weight], dtype=np.float32)], self.n, {}

    def evaluate(self, parameters, config):
        return 0.0, 2, {"tn": 1, "fp": 0, "fn": 0, "tp": 1}


def test_flower_server_weights_updates_by_actual_sample_count():
    clients = [FixedClient(1, 2), FixedClient(5, 6), FixedClient(9, 12)]
    weights, history = simulate(clients, [np.array([0], dtype=np.float32)], 1)
    assert weights[0].item() == pytest.approx(7)
    assert history[0]["fit_examples_by_client"] == {"0": 2, "1": 6, "2": 12}
    assert history[0]["samples"] == 6
    expected_bytes = 3 * len(ndarrays_to_parameters([np.zeros(1, dtype=np.float32)]).tensors[0])
    assert history[0]["client_fit_tensor_bytes"] == expected_bytes


@pytest.mark.parametrize("stage", ["fit", "evaluate"])
def test_federation_rejects_unexpected_metadata(stage):
    class ClientWithExtraMetadata(FixedClient):
        def fit(self, parameters, config):
            weights, count, metrics = super().fit(parameters, config)
            if stage == "fit":
                metrics["extra"] = "synthetic-row-marker"
            return weights, count, metrics

        def evaluate(self, parameters, config):
            loss, count, metrics = super().evaluate(parameters, config)
            if stage == "evaluate":
                metrics["extra"] = "synthetic-row-marker"
            return loss, count, metrics

    with pytest.raises(ValueError, match="Expected"):
        simulate([ClientWithExtraMetadata(1, 2)], [np.zeros(1, dtype=np.float32)], 1)


@pytest.fixture(scope="module")
def synthetic_runs(tmp_path_factory):
    root = tmp_path_factory.mktemp("runs")
    dataset = synthetic(42)
    skewed = run(dataset, Settings(), "demo", root=root)
    balanced = run(dataset, Settings(partition="iid"), "demo", root=root)
    return root, skewed, balanced


def test_end_to_end_cpu_and_fixed_test(synthetic_runs):
    root, skewed, balanced = synthetic_runs
    assert set(artifacts.list_runs(root)) == {skewed, balanced}
    result = artifacts.read_run(skewed, root)
    _, config, _, report, history = result
    iid = artifacts.read_run(balanced, root)
    assert config["held_out_sha256"] == iid[1]["held_out_sha256"]
    assert [x["round"] for x in history] == [1, 2, 3, 4, 5]
    assert sum(history[0]["fit_examples_by_client"].values()) == 1800
    assert all(x["samples"] == 360 for x in history)
    assert all(x["client_fit_tensor_bytes"] > 0 for x in history)
    assert set(report["evaluation"]) == {"All gateways", *config["gateways"]}
    assert report["gateways"]["Patient Ward"]["train"]["attack"] == 36
    assert iid[3]["gateways"]["Patient Ward"]["train"]["attack"] == 300
    for approach in APPROACHES:
        assert report["evaluation"]["All gateways"][approach]["samples"] == 450
        assert report["evaluation"]["Patient Ward"][approach]["samples"] == 150
        per_gateway = [report["evaluation"][name][approach] for name in config["gateways"]]
        totals = np.sum([scope["confusion_matrix"] for scope in per_gateway], axis=0)
        np.testing.assert_array_equal(totals, report["evaluation"]["All gateways"][approach]["confusion_matrix"])
        table = artifacts.replay_predictions(result, approach, "Patient Ward")
        assert len(table) == 12
        assert table["Simulated gateway"].eq("Patient Ward").all()
        assert table["Attack score"].between(0, 1).all()
        assert set(table["Known label"]) <= {"Attack", "Benign"}


def test_benchmark_cli_replays_release_named_csvs(tmp_path, monkeypatch, capsys):
    csv_root = tmp_path / "data/CICIoMT2024/WiFI_and_MQTT/attacks/csv"
    rng = np.random.default_rng(20)
    for split in ("train", "test"):
        folder = csv_root / split
        folder.mkdir(parents=True)
        for capture in ("Benign", "TCP_IP-DDoS-ICMP1", "TCP_IP-DDoS-ICMP2", "MQTT-Malformed_Data"):
            flows = rng.lognormal(4, .6, (24, len(CIC)))
            pd.DataFrame(flows, columns=CIC).to_csv(folder / f"{capture}_{split}.pcap.csv", index=False)

    root = tmp_path / "runs"
    monkeypatch.setattr(artifacts, "ROOT", root)
    monkeypatch.setattr(sys, "argv", ["app.train", "--data-dir", str(tmp_path / "data"),
                                    "--per-class-limit", "24", "--rounds", "1", "--clients", "12"])
    train.main()

    run_id, = artifacts.list_runs()
    assert run_id in capsys.readouterr().out
    saved = artifacts.read_run(run_id)
    _, config, spec, metrics, history = saved
    assert config["mode"] == "ciciomt2024"
    assert spec.features == CIC
    assert len(config["gateways"]) == 12
    assert metrics["split_totals"]["test"]["samples"] == 48
    assert history[0]["samples"] >= 12
    for approach in APPROACHES:
        replay = artifacts.replay_predictions(saved, approach, "Gateway 12")
        assert len(replay) == 4
        assert replay["Attack score"].between(0, 1).all()


def test_dashboard_smoke_and_replay(synthetic_runs, monkeypatch):
    root, _, _ = synthetic_runs
    monkeypatch.setattr(artifacts, "ROOT", root)
    dashboard = AppTest.from_file(DASHBOARD, default_timeout=20).run()
    assert not dashboard.exception and not dashboard.error
    assert any("synthetic" in element.value.lower() for element in dashboard.info)
    dashboard.radio[0].set_value("ICU").run()
    dashboard.button[0].click().run()
    assert not dashboard.exception and not dashboard.error
    frames = [element.value for element in dashboard.dataframe]
    replay = next(frame for frame in frames if "Attack score" in frame)
    assert replay["Simulated gateway"].eq("ICU").all()
    assert len(replay) == 12
    assert any("Client fit tensor bytes" in frame for frame in frames)


def test_dashboard_empty_state_and_invalid_run(tmp_path, monkeypatch):
    monkeypatch.setattr(artifacts, "ROOT", tmp_path)
    dashboard = AppTest.from_file(DASHBOARD).run()
    assert "No completed runs" in dashboard.info[0].value
    assert dashboard.code[0].value == "python -m app.demo"
    with pytest.raises(ValueError, match="identifier"):
        artifacts.read_run("../elsewhere", tmp_path)


def test_artifact_feature_order_and_symlink(synthetic_runs, tmp_path):
    root, skewed, _ = synthetic_runs
    result = artifacts.read_run(skewed, root)
    replay_path = result[0] / "replay.csv"
    original = replay_path.read_bytes()
    try:
        frame = pd.read_csv(replay_path)
        frame.iloc[:, [1, 0, *range(2, len(frame.columns))]].to_csv(replay_path, index=False)
        with pytest.raises(ValueError, match="feature order"):
            artifacts.replay_predictions(result, "central", "All gateways")
        header, row, *remaining = original.splitlines(keepends=True)
        replay_path.write_bytes(b"".join([header, b"99," + row, *remaining]))
        with pytest.raises(ValueError, match="CSV line 2"):
            artifacts.replay_predictions(result, "central", "All gateways")
        replay_path.unlink()
        other = tmp_path / "replay.csv"
        other.write_bytes(original)
        try:
            replay_path.symlink_to(other)
        except OSError:
            pytest.skip("The OS does not allow creating test symlinks.")
        with pytest.raises(ValueError, match="invalid run artifact"):
            artifacts.replay_predictions(result, "central", "All gateways")
    finally:
        replay_path.unlink(missing_ok=True)
        replay_path.write_bytes(original)


def test_inconsistent_metrics_and_legacy_history(synthetic_runs):
    root, skewed, _ = synthetic_runs
    directory, _, _, report, history = artifacts.read_run(skewed, root)
    report_path, history_path = directory / "metrics.json", directory / "history.json"
    original_report, original_history = report_path.read_bytes(), history_path.read_bytes()
    try:
        for round_metrics in history:
            del round_metrics["client_fit_tensor_bytes"], round_metrics["fit_examples_by_client"]
        report["evaluation"] = {"All gateways": report["evaluation"]["All gateways"]}
        artifacts.write_json(history_path, history)
        artifacts.write_json(report_path, report)
        artifacts.read_run(skewed, root)

        report["evaluation"]["All gateways"]["local"]["samples"] += 1
        artifacts.write_json(report_path, report)
        with pytest.raises(ValueError, match="confusion matrix"):
            artifacts.read_run(skewed, root)
    finally:
        report_path.write_bytes(original_report)
        history_path.write_bytes(original_history)


def test_dashboard_keeps_results_when_replay_fails(synthetic_runs, monkeypatch):
    root, _, _ = synthetic_runs
    monkeypatch.setattr(artifacts, "ROOT", root)

    def broken_replay(*args):
        raise ValueError("Replay file is damaged.")

    monkeypatch.setattr(artifacts, "replay_predictions", broken_replay)
    dashboard = AppTest.from_file(DASHBOARD).run()
    dashboard.button[0].click().run()
    assert not dashboard.exception
    assert "Replay file is damaged" in dashboard.error[0].value
    assert any("Client fit tensor bytes" in element.value for element in dashboard.dataframe)
