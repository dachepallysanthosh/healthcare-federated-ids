"""Deterministic data preparation for synthetic flows and public feature CSVs."""

import csv
import re
from dataclasses import dataclass
from itertools import islice
from pathlib import Path

import numpy as np
import pandas as pd

DEMO = ("packet_count", "avg_packet_size", "duration_ms", "mean_iat_ms",
        "std_packet_size", "packets_per_second")
CIC = ("Header Length", "Rate", "Srate", "Drate", "Min", "Max", "AVG", "Std",
       "Tot size", "IAT", "Number", "Variance", "Weight")
GATEWAYS = ("ICU", "Patient Ward", "Remote Monitoring")
GROUP = "_source_group"
MAX_LIMIT = 50_000
PART_SUFFIX = r"[_ .-]+(?:(?:part|chunk)[_ .-]*)?\d+"
SPLIT_SUFFIX = r"[_ .-]+(?:train|test)"
MISSING_VALUES = {"", "na", "n/a", "nan", "null", "none", "<na>", "#n/a", "#na",
                  "#n/a n/a", "-nan", "-1.#ind", "1.#ind", "-1.#qnan", "1.#qnan"}


def key(value):
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


ATTACKS = {key(name) for name in (
    "ARP Spoofing", "Recon Ping Sweep", "Recon VulScan", "Recon OS Scan",
    "Recon Port Scan", "MQTT Malformed Data", "MQTT DoS Connect Flood",
    "MQTT DDoS Connect Flood", "MQTT DoS Publish Flood", "MQTT DDoS Publish Flood",
)}
ATTACKS.update(key(f"TCP_IP-{family}-{protocol}") for family in ("DoS", "DDoS")
               for protocol in ("TCP", "UDP", "SYN", "ICMP"))


def label(value):
    literal = str(value).strip()
    if key(value) in {"benign", "normal"} or literal in {"0", "0.0"}:
        return 0
    if key(value) in ATTACKS | {"attack"} or literal in {"1", "1.0"}:
        return 1
    raise ValueError("Unknown label. Expected benign/attack, 0/1, or a published CICIoMT2024 class.")


def capture_stem(path):
    stem = re.sub(r"\.pcap$", "", path.stem, flags=re.I)
    return re.sub(f"(?:{PART_SUFFIX}|{SPLIT_SUFFIX})+$", "", stem, flags=re.I)


def source_label(path, split):
    if set(re.split(r"[_\- .]+", path.stem.lower())) & ({"train", "test"} - {split}):
        raise ValueError(f"{path.name}: filename contradicts its {split}/ directory.")
    name = key(capture_stem(path))
    if name == "benign":
        return 0
    # The release numbers some TCP/IP captures directly after the protocol name.
    attack_name = re.sub(r"\d+$", "", name) if name.startswith("tcpip") else name
    return 1 if attack_name in ATTACKS else None


def numeric(frame):
    result = pd.DataFrame(index=frame.index)
    for name in frame:
        values = pd.to_numeric(frame[name], errors="coerce")
        if pd.api.types.is_bool_dtype(values) or (values.isna() & frame[name].notna()).any():
            raise ValueError(f"Feature {name!r} contains nonnumeric data.")
        result[name] = values.astype("float64").replace([np.inf, -np.inf], np.nan)
    return result


@dataclass(frozen=True)
class Preprocessing:
    features: tuple[str, ...]

    def manifest(self):
        return {"features": list(self.features), "dtype": "float32", "missing_and_infinite": 0,
                "transform": "signed_log1p", "clip": 30.0}

    @classmethod
    def read(cls, manifest, mode):
        features = {"demo": DEMO, "ciciomt2024": CIC}[mode]
        spec = cls(features)
        if manifest != spec.manifest():
            raise ValueError("Incompatible feature schema or preprocessing configuration.")
        return spec

    def transform(self, frame):
        if tuple(frame.columns) != self.features:
            raise ValueError("Feature names or order differ from the model schema.")
        values = numeric(frame).fillna(0).to_numpy()
        return np.clip(np.sign(values) * np.log1p(np.abs(values)), -30, 30).astype("float32")


@dataclass
class Dataset:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame
    spec: Preprocessing
    audit: dict


def synthetic(seed):
    rng = np.random.default_rng(seed)
    splits = []
    for size in (1800, 360, 450):
        y = rng.permutation(np.resize([0, 1], size))
        intensity = rng.normal(.8 * y, 1)
        packets = np.maximum(1, np.rint(np.exp(3 + intensity + rng.normal(0, .45, size))))
        duration = np.exp(5.3 - .35 * intensity + rng.normal(0, .65, size))
        splits.append(pd.DataFrame(dict(zip(DEMO, (
            packets, np.exp(5.5 - .45 * y + rng.normal(0, .55, size)), duration,
            duration / packets * rng.lognormal(0, .25, size),
            np.exp(4 + .45 * y + rng.normal(0, .6, size)), 1000 * packets / duration,
        )))).assign(label=y))
    spec = Preprocessing(DEMO)
    verify_disjoint(splits, spec)
    return Dataset(*splits, spec, {"sampled_feature_overlap": 0})


def locate_csv_root(root):
    for candidate in (root, root / "csv", root / "attacks/csv"):
        if all((candidate / split).is_dir() for split in ("train", "test")):
            return candidate
    for parent in (root, root / "CICIoMT2024"):
        if parent.is_dir():
            for entry in sorted(parent.iterdir()):
                candidate = entry / "attacks/csv"
                if entry.name.casefold() == "wifi_and_mqtt" and all(
                    (candidate / split).is_dir() for split in ("train", "test")
                ):
                    return candidate
    raise ValueError("Expected official train/ and test/ under WiFi_and_MQTT/attacks/csv. See README.md.")


def csv_files(root):
    result = {}
    total_files = total_bytes = 0
    for split in ("train", "test"):
        paths = []
        directory = root / split
        if directory.resolve() != directory:
            raise ValueError("Official split directories must be inside the local input tree.")
        for path in directory.rglob("*"):
            if path.suffix.lower() != ".csv":
                continue
            if path.resolve() != path or not path.is_file():
                raise ValueError("Dataset CSVs must be regular local files inside the input tree.")
            paths.append(path)
            total_files += 1
            total_bytes += path.stat().st_size
            if total_files > 300 or total_bytes > 12 * 1024**3:
                raise ValueError("CSV input exceeds 300 files or 12 GiB. Stage a smaller official subset.")
        if not paths:
            raise ValueError(f"No feature CSVs found in {split}/.")
        result[split] = sorted(paths)
    return result


def csv_rows(reader, width):
    for row in reader:
        if not row or (len(row) == 1 and not row[0].strip()):
            continue
        if len(row) != width:
            raise ValueError(f"CSV line {reader.line_num} has {len(row)} fields. Expected {width}.")
        yield row


def read_chunks(path, split, split_root):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle, strict=True)
        header = next(reader, [])
        yield from read_csv_frames(reader, header, path, split, split_root)


def read_csv_frames(reader, header, path, split, split_root):
    aliases = {key(name): name for name in header}
    if len(aliases) != len(header):
        raise ValueError(f"{path.name}: duplicate or ambiguous columns.")
    missing = [name for name in CIC if key(name) not in aliases]
    if missing:
        raise ValueError(f"{path.name}: missing required columns {', '.join(missing)}.")
    mapping = {aliases[key(name)]: name for name in CIC}
    label_cols = [aliases[k] for k in ("label", "label1", "class", "attacktype") if k in aliases]
    group_col = next((aliases[k] for k in ("captureid", "sessionid", "sourcefile") if k in aliases), None)
    derived = source_label(path, split)
    if not label_cols and derived is None:
        raise ValueError(f"{path.name}: unknown filename label and no recognized metadata label.")
    columns = [*mapping, *label_cols] + ([group_col] if group_col else [])
    indices = [header.index(name) for name in columns]
    source = (path.relative_to(split_root).parent / capture_stem(path)).as_posix()
    rows = ([row[i] for i in indices] for row in csv_rows(reader, len(header)))
    while block := list(islice(rows, 25_000)):
        chunk = pd.DataFrame(block, columns=columns)
        features = chunk.loc[:, list(mapping)].rename(columns=mapping)
        for name in features:
            values = features[name].str.strip()
            features[name] = values.mask(values.str.casefold().isin(MISSING_VALUES))
        frame = numeric(features)
        if label_cols:
            encoded = chunk[label_cols[0]].map(label)
            if any(not encoded.equals(chunk[col].map(label)) for col in label_cols[1:]):
                raise ValueError(f"{path.name}: conflicting label columns.")
            if derived is not None and (encoded != derived).any():
                raise ValueError(f"{path.name}: metadata and filename labels disagree.")
            frame["label"] = encoded
        else:
            frame["label"] = derived
        if group_col:
            values = chunk[group_col].str.strip()
            if values.str.casefold().isin(MISSING_VALUES).any():
                raise ValueError(f"{path.name}: missing source group identifiers.")
            frame[GROUP] = "capture:" + values
        else:
            frame[GROUP] = f"file:{split}:{source.lower()}"
        yield frame, set(frame[GROUP]) if group_col else set()


def sample_split(paths, split, root, seed, limit):
    rng = np.random.default_rng(seed)
    samples = [pd.DataFrame(), pd.DataFrame()]
    groups = set()
    observed = [0, 0]
    for path in paths:
        try:
            for chunk, explicit in read_chunks(path, split, root / split):
                groups.update(explicit)
                if len(groups) > 100_000:
                    raise ValueError("Too many explicit source groups for the scan budget.")
                chunk["_priority"] = rng.random(len(chunk))
                for y in (0, 1):
                    rows = chunk.loc[chunk.label == y]
                    observed[y] += len(rows)
                    samples[y] = pd.concat([samples[y], rows], ignore_index=True).nsmallest(limit, "_priority")
        except (ValueError, csv.Error) as exc:
            raise ValueError(f"{split}/{path.name}: {exc}") from exc
    if min(observed) == 0:
        raise ValueError(f"{split}/ must contain both benign and attack records.")
    sampled = pd.concat(samples, ignore_index=True).sort_values("_priority")
    return sampled.drop(columns="_priority").reset_index(drop=True), groups, observed


def fingerprint(frame, spec):
    # Hash actual model inputs, including imputation, rounding and clipping.
    values = spec.transform(frame.loc[:, list(spec.features)])
    values[values == 0] = 0
    return pd.util.hash_pandas_object(pd.DataFrame(values), index=False).to_numpy()


def verify_disjoint(splits, spec):
    rows, groups = set(), set()
    for frame in splits:
        current_rows = set(fingerprint(frame, spec))
        current_groups = set(frame[GROUP]) if GROUP in frame else set()
        if rows & current_rows or groups & current_groups:
            raise ValueError("Source group or model-input overlap across splits.")
        rows.update(current_rows)
        groups.update(current_groups)


def grouped_validation(train, seed, clients):
    table = pd.crosstab(train[GROUP], train.label).reindex(columns=[0, 1], fill_value=0)
    sizes = table.to_numpy()
    totals = sizes.sum(axis=0)
    if len(table) < 2 or min(totals) < 3:
        raise ValueError("Need more independent official training sources and both classes after overlap checks.")
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(128):
        order = rng.permutation(len(table))
        held = sizes[order].cumsum(axis=0)[:-1]
        loss = np.abs(held / totals - .2).sum(axis=1) + (held == 0).sum(axis=1)
        remaining = totals - held
        loss[(remaining < 3).any(axis=1) | (remaining.sum(axis=1) < clients)
             | (held.sum(axis=1) < clients)] = np.inf
        position = int(loss.argmin())
        if np.isfinite(loss[position]) and (best is None or loss[position] < best[0]):
            best = (loss[position], order[:position + 1])
    if best is None:
        raise ValueError("Source groups cannot provide enough training and validation rows for each gateway. "
                         "Supply more captures, raise the sample cap, or choose fewer gateways.")
    mask = train[GROUP].isin(table.index[best[1]])
    return train.loc[~mask].reset_index(drop=True), train.loc[mask].reset_index(drop=True)


def benchmark(root: Path, seed, limit, clients=3):
    gateway_names(clients)
    if not 10 <= limit <= MAX_LIMIT:
        raise ValueError(f"Per-class limit must be 10–{MAX_LIMIT}.")
    root = locate_csv_root(root.resolve())
    files = csv_files(root)
    train, train_groups, train_counts = sample_split(files["train"], "train", root, seed + 11, limit)
    test, test_groups, test_counts = sample_split(files["test"], "test", root, seed + 12, limit)
    if train_groups & test_groups:
        raise ValueError("Explicit capture/session IDs overlap across official train and test.")
    spec = Preprocessing(CIC)
    # Retain the official test sample. Remove matching vectors from the training pool
    # before splitting and never use test outcomes to fit models or choose thresholds.
    train_hashes = pd.Series(fingerprint(train, spec))
    shared = train_hashes.isin(fingerprint(test, spec))
    conflicting = train.label.groupby(train_hashes).transform("nunique").gt(1) & ~shared
    duplicate = train_hashes.duplicated() & ~(shared | conflicting)
    train, validation = grouped_validation(train.loc[~(shared | conflicting | duplicate)], seed + 13, clients)
    verify_disjoint((train, validation, test), spec)
    return Dataset(train, validation, test, spec, {
        "scanned_counts_benign_attack": {"train": train_counts, "test": test_counts},
        "csv_counts": {split: len(paths) for split, paths in files.items()},
        "explicit_capture_groups": {"train": len(train_groups), "test": len(test_groups)},
        "train_rows_removed_for_sampled_test_overlap": int(shared.sum()),
        "train_rows_removed_for_conflicting_labels": int(conflicting.sum()),
        "duplicate_train_rows_removed": int(duplicate.sum()),
        "validation_source_groups": int(validation[GROUP].nunique()),
        "sampled_feature_overlap": 0,
    })


def gateway_names(count):
    if type(count) is not int or not 3 <= count <= 12:
        raise ValueError("Choose 3–12 gateways.")
    return GATEWAYS + tuple(f"Gateway {i}" for i in range(4, count + 1))


def partition(labels, clients, seed, strategy):
    if strategy not in {"iid", "non-iid"}:
        raise ValueError("Unknown partition strategy.")
    labels = np.asarray(labels)
    if labels.ndim != 1 or not np.isin(labels, [0, 1]).all():
        raise ValueError("Gateway partitions require binary labels.")
    rng = np.random.default_rng(seed)
    bins = [[] for _ in range(clients)]
    offset = 0
    for y in (0, 1):
        rows = rng.permutation(np.flatnonzero(labels == y))
        if strategy == "iid":
            blocks = np.array_split(rows, clients)
        else:
            weights = np.ones(clients)
            weights[:3] = [0.9, 1.6, 0.5] if y == 0 else [1.7, 0.12, 1.18]
            exact = len(rows) * weights / weights.sum()
            sizes = np.floor(exact).astype(int)
            order = np.argsort(-(exact - sizes), kind="stable")
            sizes[order[:len(rows) - sizes.sum()]] += 1
            blocks = np.split(rows, np.cumsum(sizes)[:-1])
        for index, block in enumerate(blocks):
            bins[(index + offset) % clients].extend(block.tolist())
        if strategy == "iid":
            offset = len(rows) % clients
    # Keep the weighted allocation unless a small split would omit a gateway.
    if strategy == "non-iid" and len(labels) >= clients:
        for bucket in bins:
            if not bucket:
                donor = max(bins, key=len)
                bucket.append(donor.pop(rng.integers(len(donor))))
    return [rng.permutation(rows).astype(np.int64) for rows in bins]


def counts(frame):
    return {"samples": len(frame), "benign": int(frame.label.eq(0).sum()),
            "attack": int(frame.label.eq(1).sum())}
