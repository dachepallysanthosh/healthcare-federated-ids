from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.data import (CIC, DEMO, GROUP, Preprocessing, benchmark, fingerprint, label,
                      partition, source_label, synthetic, verify_disjoint)


def fixture_csvs(root):
    csv_root = root / "WiFi_and_MQTT/attacks/csv"
    for split_index, split in enumerate(("train", "test")):
        folder = csv_root / split
        folder.mkdir(parents=True)
        for i in range(4):
            name = f"mixed-capture-{i}"
            rng = np.random.default_rng(110 + split_index * 10 + i)
            frame = pd.DataFrame(rng.lognormal(3, .8, (48, len(CIC))), columns=CIC)
            frame = frame.rename(columns={"Header Length": "Header_Length"})
            frame["label"] = ["Benign", "MQTT-DoS-Publish_Flood"] * 24
            frame["capture_id"] = f"{split}-{i}"
            frame["row_id"] = np.arange(len(frame))
            frame["filename"] = "ignored_leakage_field"
            frame.to_csv(folder / f"{name}.csv", index=False)
    return csv_root


@pytest.mark.parametrize("name, expected", [("Benign", 0), ("TCP_IP-DDoS-SYN", 1),
                                           ("MQTT-Malformed_Data", 1), ("1", 1),
                                           ("0", 0), ("Recon-os_Scan", 1)])
def test_label_mapping(name, expected):
    assert label(name) == expected


def test_unknown_and_filename_labels():
    with pytest.raises(ValueError, match="Unknown label"):
        label("future-unknown-class")
    assert source_label(Path("Benign_train_12.csv"), "train") == 0
    assert source_label(Path("Benign_test.pcap.csv"), "test") == 0
    assert source_label(Path("TCP_IP-DDoS-ICMP4_train.pcap.csv"), "train") == 1
    assert source_label(Path("MQTT-DDoS-Connect_Flood_test_chunk_2.csv"), "test") == 1
    assert source_label(Path("TCP_IP-DDoS-UNKNOWN_test.csv"), "test") is None
    with pytest.raises(ValueError, match="contradicts"):
        source_label(Path("Benign_train.csv"), "test")


def test_numeric_schema_feature_order_and_imputation():
    spec = Preprocessing(DEMO)
    frame = pd.DataFrame([[3.0, np.inf, -4.0, np.nan, 3.0, -np.inf]], columns=DEMO)
    expected = [np.log1p(3), 0, -np.log1p(4), 0, np.log1p(3), 0]
    assert spec.transform(frame).dtype == np.float32
    np.testing.assert_allclose(spec.transform(frame)[0], expected)
    with pytest.raises(ValueError, match="order"):
        spec.transform(frame.iloc[:, ::-1])
    frame["duration_ms"] = "invalid"
    with pytest.raises(ValueError, match="nonnumeric"):
        spec.transform(frame)


def test_partition_reproducible_and_disjoint():
    data = synthetic(42)
    for frame in (data.train, data.validation, data.test):
        assert tuple(frame.columns) == (*DEMO, "label")
    y = data.train.label.to_numpy()
    iid = partition(y, 3, 100, "iid")
    skewed = partition(y, 3, 100, "non-iid")
    repeated = partition(y, 3, 100, "non-iid")
    assert all(np.array_equal(a, b) for a, b in zip(skewed, repeated, strict=True))
    assert all(y[rows].sum() == 300 for rows in iid)
    assert y[skewed[1]].sum() == 36
    np.testing.assert_array_equal(np.sort(np.concatenate(skewed)), np.arange(len(y)))
    verify_disjoint((data.train, data.validation, data.test), data.spec)
    with pytest.raises(ValueError, match="overlap"):
        verify_disjoint((data.train, data.train.iloc[:1]), data.spec)


@pytest.mark.parametrize("strategy", ["iid", "non-iid"])
def test_small_splits_fill_every_gateway(strategy):
    labels = np.repeat([0, 1], 6)
    blocks = partition(labels, 12, 42, strategy)
    assert all(len(rows) == 1 for rows in blocks)
    np.testing.assert_array_equal(np.sort(np.concatenate(blocks)), np.arange(len(labels)))


def test_benchmark_fixture_grouped_sample_and_schema(tmp_path):
    root = fixture_csvs(tmp_path)
    data = benchmark(tmp_path, seed=42, limit=50)
    repeat = benchmark(root, seed=42, limit=50)
    assert data.audit["scanned_counts_benign_attack"] == {"train": [96, 96], "test": [96, 96]}
    assert data.test.label.value_counts().to_dict() == {0: 50, 1: 50}
    assert set(data.test[GROUP]) == {f"capture:test-{i}" for i in range(4)}
    assert set(data.train[GROUP]).isdisjoint(data.validation[GROUP])
    for split in ("train", "validation", "test"):
        actual = getattr(data, split)
        assert tuple(actual.columns) == (*CIC, "label", GROUP)
        pd.testing.assert_frame_equal(actual, getattr(repeat, split))
    verify_disjoint((data.train, data.validation, data.test), data.spec)


def test_filename_only_files(tmp_path):
    for index, split in enumerate(("train", "test")):
        folder = tmp_path / split
        folder.mkdir()
        for capture in ("Benign", "TCP_IP-DoS-ICMP", "MQTT-Malformed_Data"):
            block = np.random.default_rng(index + 74 + len(capture)).lognormal(4, .6, (24, len(CIC)))
            pd.DataFrame(block, columns=CIC).to_csv(folder / f"{capture}_{split}.csv", index=False)
    assert len(benchmark(tmp_path, seed=42, limit=24).test) == 48


@pytest.mark.parametrize("case, expected", [("schema", "missing required"), ("value", "nonnumeric"),
                                           ("label", "Unknown label"), ("group", "IDs overlap"),
                                           ("conflict", "labels disagree")])
def test_invalid_csvs(tmp_path, case, expected):
    root = fixture_csvs(tmp_path)
    path = root / "test/mixed-capture-0.csv"
    frame = pd.read_csv(path)
    if case == "schema":
        frame = frame.drop(columns="Rate")
    elif case == "value":
        frame["Rate"] = "bad"
    elif case == "label":
        frame["label"] = "unknown"
    elif case == "group":
        frame["capture_id"] = "train-0"
    else:
        path.unlink()
        path = path.with_name("Benign_test.csv")
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match=expected):
        benchmark(root, seed=42, limit=96)


def test_benchmark_deduplicates_training_overlap(tmp_path):
    root = fixture_csvs(tmp_path)
    path = root / "train/mixed-capture-0.csv"
    frame = pd.read_csv(path)
    duplicate = pd.read_csv(root / "test/mixed-capture-0.csv").iloc[[0]].assign(capture_id="train-0")
    pd.concat([frame, duplicate], ignore_index=True).to_csv(path, index=False)
    data = benchmark(root, seed=42, limit=100)
    assert len(data.test) == 192
    assert data.audit["train_rows_removed_for_sampled_test_overlap"] == 1
    assert len(data.train) + len(data.validation) == 192
    assert len(fingerprint(data.test, data.spec)) == 192


@pytest.mark.parametrize("extra_fields", [False, True])
def test_benchmark_rejects_malformed_row_width(tmp_path, extra_fields):
    root = fixture_csvs(tmp_path)
    path = root / "train/mixed-capture-0.csv"
    header, row, *remaining = path.read_text().splitlines()
    row = f"99,{row}" if extra_fields else row.rsplit(",", 1)[0]
    path.write_text("\n".join([header, row, *remaining]) + "\n")
    with pytest.raises(ValueError, match=r"mixed-capture-0\.csv: CSV line 2"):
        benchmark(root, seed=42, limit=50)


def test_benchmark_removes_ambiguous_training_vectors(tmp_path):
    root = fixture_csvs(tmp_path)
    path = root / "train/mixed-capture-0.csv"
    frame = pd.read_csv(path)
    ambiguous = frame.iloc[[0]].assign(label="Attack")
    pd.concat([frame, ambiguous], ignore_index=True).to_csv(path, index=False)
    data = benchmark(root, seed=42, limit=100)
    assert data.audit["train_rows_removed_for_conflicting_labels"] == 2
    assert len(data.train) + len(data.validation) == 191
