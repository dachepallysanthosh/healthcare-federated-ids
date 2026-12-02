# Federated Learning–Based Network Intrusion Detection for Healthcare Cyber-Physical Systems

A local B.Tech research prototype that classifies prerecorded network-flow features as benign or attack. It models three simulated gateways named ICU, Patient Ward, and Remote Monitoring. The dashboard compares three gateway-specific local models, one Flower FedAvg model, and one centralized baseline.


## GitHub reference and federation audit

See [Repository Comparison](Repository_Comparison.md) for the current GitHub branch, its earlier intrusion notebook, and the changes made here. New runs show an evaluation scope for every configured gateway. Open **Federation round audit** to see per-round training counts and the total serialized model tensor bytes received during fit. This byte count excludes transport overhead. The comparison explains the validation payload and limits of the audit. Older runs remain readable with their saved scopes.

## Start here

Download and extract the companion project ZIP. Open the extracted `healthcare-federated-ids` folder in VS Code and choose **Terminal → New Terminal**. The terminal should be in the same folder as `dashboard.py` and `requirements.txt`. Follow the setup commands for your operating system, then generate both demo runs and open the dashboard.

For a build from an empty folder, create the folders in the tree below and copy each numbered code block from [Complete source code](#complete-source-code) into the named file. Keep the filenames, capitalization, leading dots, and Python indentation. Install the dependencies after `requirements.txt` is in place. Running the training commands creates `runs/` for you. The ZIP already contains the files and two completed synthetic runs, so you can also start the dashboard immediately after installing the dependencies.

## What the project does

Imagine three simulated hospital network gateways. The **ICU** and **Remote Monitoring** see many labeled attack examples, while **Patient Ward** sees very few in one of our experiments. We ask whether the ward can benefit from a model trained with contributions from all three gateways.

A **network flow** is a summary of a group of related packets. One row might describe how many packets were observed and how long the communication lasted. This prototype reads those numeric summaries, then predicts either **benign (0)** or **attack (1)**. Start with the generated data. The dashboard displays saved predictions and metrics for a local research experiment.

| Approach | How it learns | How it predicts a Patient Ward row |
| --- | --- | --- |
| Local only | Each gateway fits its own model using its own rows | Use the Patient Ward model |
| Flower FedAvg | Clients fit copies of a shared model and the server combines their weights | Use the federated global model |
| Centralized | One model fits the pooled experiment training rows | Use the pooled baseline model |

The **IID** experiment gives the gateways similar class proportions. The **non-IID** experiment gives them uneven proportions and sizes. The two synthetic runs use the same seed, validation rows and held-out test rows. Use both runs to see how the results change when the training allocation changes.

## Project folders and build order

```text
healthcare-federated-ids/
├── README.md
├── requirements.txt
├── .gitignore
├── .streamlit/
│   └── config.toml
├── app/
│   ├── __init__.py
│   ├── data.py
│   ├── model.py
│   ├── evaluation.py
│   ├── federation.py
│   ├── artifacts.py
│   ├── train.py
│   └── demo.py
├── dashboard.py
├── tests/
│   ├── test_data.py
│   └── test_pipeline.py
├── data/                          # Optional benchmark input
└── runs/                          # Created by training
```

| Build step | File | What to understand before moving on |
| --- | --- | --- |
| 1. Set up the package | `requirements.txt`, `.gitignore`, `app/__init__.py` | Install the pinned packages and keep generated files out of Git. The package disables Flower telemetry. |
| 2. Prepare the data | `app/data.py` | Generate synthetic examples or validate benchmark CSVs. Preserve feature order, split the data, and assign rows to gateways. |
| 3. Train a binary classifier | `app/model.py` | Build a CPU neural network. Use a loss function to measure training error and obtain an attack score from a logit. |
| 4. Define evaluation | `app/evaluation.py` | Route local predictions to the proper gateway and turn scores into test statistics. |
| 5. Connect the gateways | `app/federation.py` | Fit client models, combine their weights by training row count, and log validation metrics after each round. |
| 6. Save and read completed runs | `app/artifacts.py` | Write configuration, metrics, schema, weights, and replay rows. Publish the run after its files are ready. |
| 7. Wire up training | `app/train.py`, `app/demo.py` | Run all three approaches from one starting point. The demo generates data and calls the same experiment function as benchmark mode. |
| 8. Build the dashboard | `dashboard.py`, `.streamlit/config.toml` | Read the completed runs, compare the models, and replay up to 12 saved test rows on loopback. |
| 9. Test the project | `tests/test_data.py`, `tests/test_pipeline.py` | Verify data parsing, deterministic splits, weighted averaging, test fairness, artifact checks, and dashboard replay. |

[Setup](#setup) · [Launch the demo](#launch-the-synthetic-demo) · [Worked examples](#worked-examples) · [Benchmark mode](#run-with-ciciomt2024) · [Troubleshooting](#verification-and-troubleshooting) · [Complete source](#complete-source-code)


## Setup

Install **Python 3.12** and run the commands from the project root. The current revision was verified on Apple Silicon with Python 3.12.16. Linux x86-64 was used for the earlier verification. The PyTorch commands target macOS 14 or newer on Apple Silicon, Linux x86-64, and 64-bit Windows.

### Linux

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip==26.3 setuptools==84.2.1
python -m pip install -r requirements.txt
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.15.0+cpu'
python -m pip check
```

### macOS

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip==26.3 setuptools==84.2.1
python -m pip install -r requirements.txt
python -m pip install torch==2.15.0
python -m pip check
```

### Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip==26.3 setuptools==84.2.1
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.15.0+cpu"
.\.venv\Scripts\python.exe -m pip check
```

On Windows, use `.\.venv\Scripts\python.exe` in place of `python` in the commands below. This avoids changing PowerShell execution policy.

## Launch the synthetic demo

```bash
python -m app.demo
python -m streamlit run dashboard.py --server.address 127.0.0.1
```

Visit [http://127.0.0.1:8501](http://127.0.0.1:8501). Select the completed run, choose **All gateways** or a gateway such as **Patient Ward**, then pick a model and click **Replay up to 12 test rows**. The predicted label and sigmoid attack score appear alongside the simulated gateway and recorded label. Expanding **Sample counts by gateway** shows training, validation, and test counts. If replay files are damaged, the comparison and audit remain available.

The project archive includes both completed synthetic runs. With those runs present, you can start the dashboard directly after installing dependencies. To regenerate the comparable IID experiment, run `python -m app.demo --partition iid`.

### Common training flags

| Flag | Default | Role |
| --- | --- | --- |
| `--partition` | `non-iid` | Use similar class proportions (`iid`) or make attack labels scarce at Patient Ward (`non-iid`) |
| `--clients` | 3 | Simulate 3–12 gateways |
| `--rounds` | 5 | Number of Flower rounds |
| `--local-epochs` | 1 | Client epochs per federated round |
| `--seed` | 42 | Data generation or sampling, routing, initialization, and batch order |
| `--batch-size` | 64 | Training mini-batch size |
| `--learning-rate` | 0.003 | Adam learning rate |

## How one record moves through the project

1. **Read the row.** A synthetic row contains six numeric features and a known label. The gateway identifier routes the row to a local model or selects a dashboard view.
2. **Transform its features.** `Preprocessing.transform()` checks that the expected columns are present in order. It replaces missing and infinite values with zero and calculates `sign(x) × ln(1 + |x|)` for the remaining numbers, then clips them to ±30 and converts them to `float32`.
3. **Use the right split.** The default demo generates 1,800 training, 360 validation, and 450 test rows. Models learn from training rows. Validation rows track how FedAvg performs after each round. Held-out test rows supply the final comparison.
4. **Predict from the trained model.** The network takes six synthetic or 13 benchmark features. Its hidden layers have 64 and 32 nodes. Its final layer outputs one number called a *logit*. The sigmoid converts that logit to a score between 0 and 1.
5. **Apply the threshold.** A score of 0.50 or more becomes **Attack**. A lower score becomes **Benign**. The recorded label is used to check the prediction.
6. **Save and review.** The program scores all three approaches on the same held-out rows. It publishes the metrics and a short replay sample for the dashboard.

```mermaid
flowchart TD
    A["Synthetic flows or benchmark CSVs"] --> B["Prepare train, validation and test splits"]
    B --> C["Assign rows to gateways"]
    C --> D["Train local, FedAvg and centralized models"]
    D --> E["Evaluate on the same held-out test rows"]
    E --> F["Publish run files"]
    F --> G["Compare models and replay rows in Streamlit"]
```

## Worked examples

### Follow one input row

This simplified input row uses the same six columns as demo mode.

| Field | Example value | Meaning |
| --- | ---: | --- |
| `packet_count` | 12 | Number of packets in the flow |
| `avg_packet_size` | 200 | Average packet size |
| `duration_ms` | 500 | Duration in milliseconds |
| `mean_iat_ms` | 42 | Average gap between packets in milliseconds |
| `std_packet_size` | 35 | How much packet sizes vary |
| `packets_per_second` | 24 | Packet rate. In this example, 12 packets in half a second |
| `gateway` | 1 | Patient Ward in the default gateway ordering |
| `label` | 0 | Recorded class for this teaching example |

For example, the transform sends `packet_count=12` to `ln(13) ≈ 2.565`. The model receives the six transformed features. If it returns a score of **0.72**, the dashboard shows **Attack**. With a known label of 0, that result counts as a *false positive*. Here 0.72 is an illustrative score.

### Work through FedAvg by hand

Think of each client's model as a long list of weights. For this example, look at just one weight. Suppose the three gateways return values of 0.20, 0.40, and 0.80 and trained on 20, 30, and 50 rows respectively:

```text
Weighted value = (20 × 0.20 + 30 × 0.40 + 50 × 0.80) / (20 + 30 + 50)
               = (4 + 12 + 40) / 100
               = 0.56
```

Flower makes this calculation for each parameter. A gateway that trained on more rows has more weight in the average. In the saved non-IID training run, the actual sample counts were **780** for ICU, **516** for Patient Ward, and **504** for Remote Monitoring. All three gateways participate in every default round. They send fitted weights and counts to the server. The server sends the aggregated model back to each client for validation and subsequent training.

### Read an actual confusion matrix

For **FedAvg → Patient Ward** in the saved non-IID synthetic run:

| Recorded label | Predicted benign | Predicted attack | Total |
| --- | ---: | ---: | ---: |
| Benign | 58 true negatives | 17 false positives | 75 |
| Attack | 29 false negatives | 46 true positives | 75 |

- **Attack precision** is `46 / (46 + 17) ≈ 73.0%`. This answers how many alerts were correct.
- **Attack recall** is `46 / 75 ≈ 61.3%`. This answers how many attacks the model detected.
- **False-positive rate** is `17 / 75 ≈ 22.7%`. This answers how often normal traffic was flagged.
- **Macro F1** is `(92 / 138 + 116 / 162) / 2 ≈ 0.691`. It gives equal weight to each class's F1 score.

In the same run, the ward's local model flagged zero attacks. Its recall was zero and precision was undefined because the precision denominator was zero.

### Replay three real saved examples in Python

After setup and at least one non-IID demo run, enter `python` in the terminal and paste:

```python
from app.artifacts import list_runs, read_run, replay_predictions

run_id = next(run for run in list_runs() if run.startswith("demo-non-iid-"))
run = read_run(run_id)
predictions = replay_predictions(run, "fedavg", "Patient Ward", batch=3)
print(predictions.to_string(index=False))
```

For the bundled seed-42 run, the first three scores round to **0.2531**, **0.5236**, and **0.3289**. The recorded classes are **Attack**, **Benign**, and **Attack**, so these examples show two missed attacks and one false alert. The replay batch is a small fixed sample. Use the full held-out metrics to compare the models. Type `exit()` to return to the terminal.

### Compare the runs in the dashboard

1. Choose a completed **non-IID** synthetic run.
2. Select **Patient Ward**. Expand **Sample counts by gateway** and locate its training row.
3. Choose **Local only**, then **Flower FedAvg**, then **Centralized**. Read the confusion matrix after each change.
4. Click **Replay up to 12 test rows** to see individual scores from the selected model.
5. Switch the completed run selector to the **IID** run. Compare the ward's attack training count (**300 IID**, **36 non-IID**) and its test results.
6. Review **Federated validation by round** and explain how it differs from the final held-out comparison.

## Run with CICIoMT2024

Use the Canadian Institute for Cybersecurity download page. Follow its **Download the dataset** link and extract the original Wi-Fi/MQTT attack and benign **feature CSVs**. Keep the original split folders and CSV filenames. Place the extracted files as below or pass the path directly to the `csv` directory containing `train` and `test`. [Official CICIoMT2024 dataset](https://www.unb.ca/cic/datasets/iomt-dataset-2024.html)

```text
data/
  CICIoMT2024/
    WiFi_and_MQTT/
      attacks/
        csv/
          train/
            Benign_train.pcap.csv
            ... other official training CSVs
          test/
            Benign_test.pcap.csv
            ... other official test CSVs
```

The loader accepts `.pcap.csv` and `.csv` feature filenames and recognizes numbered TCP/IP captures such as `TCP_IP-DDoS-ICMP1_train.pcap.csv`. It also accepts capitalization variants of `WiFi_and_MQTT`. Preserve any capture and chunk suffixes supplied with the release. Keep Bluetooth, profiling, and packet capture files outside these CSV folders.

```bash
python -m app.train --data-dir "data/CICIoMT2024" --partition non-iid
python -m app.train --data-dir "data/CICIoMT2024" --partition iid
```

- The loader scans 25,000 rows at a time, with a cap of 300 CSVs totaling 12 GiB. A seeded priority sample retains at most 6,000 records per binary class **per official split** by default. Use `--per-class-limit 12000` to raise the cap. A larger cap retains additional sampled rows and changes the held-out records.
- Labels come from `label`, `label1`, `class`, or `attack_type` metadata, or from a recognized source filename. Metadata must agree when multiple labels or a recognized filename are available. Valid values include benign/normal, attack, binary 0/1, and the published Wi-Fi/MQTT names. Unknown values are rejected.
- A 13-column allowlist includes packet-size and timing statistics such as `Header Length`, `Rate`, and `IAT`. Column matching tolerates case changes and separators in the source CSV. Each record must have the same field count as its header. The model receives only the names in `schema.json`, in that exact order. Labels, filenames, capture identifiers, and row IDs stay outside model inputs.
- Validation holds out whole capture/session groups from the sampled official training pool. Without capture metadata, recognized chunks of a source file stay together and numbered TCP/IP captures remain separate. The validation share targets 20% per class while reserving enough rows for the requested gateways. A single-class validation set can occur when one capture contains most or all rows of a class.
- The loader checks explicit capture IDs across the scanned official splits and verifies model-input hashes across the sampled splits. It preserves all selected test rows and removes matching vectors from the training pool. It also removes training vectors with conflicting labels and collapses same-label duplicates before creating the validation holdout. The row overlap audit covers the selected evaluation sample.
- The sample cap changes class prevalence, so precision and aggregate scores describe the sampled experiment. Predictive performance on hospital traffic is unevaluated.

The benchmark CLI, training, and replay were verified using generated feature CSVs with release-style filenames. The official download endpoint returned a server error during verification. Evaluation on the official data remains pending.

## Experimental method

All models use the same CPU PyTorch MLP with layer widths **64 → 32 → 1**, ReLU hidden activations, one output logit, and `BCEWithLogitsLoss`. Preprocessing fills missing and infinite values with zero, applies signed `log1p`, clips at ±30, and converts to float32. It uses fixed rules with no fitted statistics. A sigmoid score of at least 0.5 predicts attack. The threshold is fixed in advance and remains the same across models and partitions.

The three approaches start from identical initial weights. Each local-only model trains on its gateway’s partition. Flower 1.45.0 runs its actual `Server`, `NumPyClient`, and `FedAvg` APIs in one process through client proxies. Each client returns weights and its actual local sample count. Each round’s validation combines gateway confusion counts and weights client losses by validation sample count. The centralized baseline trains on the pooled public or synthetic training data in a separate step. Local-only and centralized models train for `rounds × local_epochs` epochs. FedAvg initializes a fresh Adam optimizer at each client each round. The resulting optimization schedules differ.

Gateway assignments for training are reproducible and stratified by class before applying the chosen proportions. On small splits, allocation fills every gateway when enough records are available. Source grouping governs the benchmark’s train/validation/test boundaries. Within each resulting split, individual records are assigned to simulated gateways. For matched seed, client count, and dataset/sample settings, only training gateway assignments change under IID vs non-IID. The held-out digest in `config.json` covers ordered transformed test rows, labels, and gateway assignments. The local-only test comparison routes each row to the assigned gateway model. Both global models evaluate those same rows, including the fixed Patient Ward subset.

### Metrics

| Metric | Definition |
| --- | --- |
| Attack precision | True attacks divided by all attack predictions |
| Attack recall | Detected attacks divided by all known attacks |
| Macro F1 | Arithmetic mean of benign and attack F1. Each class F1 is `2TP / (2TP + FP + FN)` for that class |
| False-positive rate | Benign rows predicted as attack divided by all known benign rows |
| Confusion matrix | Rows are actual benign/attack. Columns are predicted benign/attack |
| Sample counts | All records plus known benign and attack counts in each scope |

A zero denominator produces `null` in JSON and **Undefined** in the dashboard. Macro F1 is undefined when either class F1 is undefined. Attack scores are sigmoid outputs without probability calibration.

### Observed synthetic results

Both partition experiments used the same 450 test rows, including 150 Patient Ward rows. These are seed-42 synthetic macro F1 scores.

| Partition and test scope | Local only | Flower FedAvg | Centralized |
| --- | ---: | ---: | ---: |
| Non-IID · All gateways | 0.582 | 0.684 | 0.753 |
| Non-IID · Patient Ward | 0.333 | 0.691 | 0.760 |
| IID · All gateways | 0.719 | 0.720 | 0.753 |
| IID · Patient Ward | 0.726 | 0.733 | 0.760 |

Patient Ward had 36 attack training examples in the non-IID experiment and 300 in the IID experiment. In the non-IID experiment, its local model detected 0 of 75 known attacks, FedAvg detected 46, and the centralized model detected 59. The experiment simultaneously changes attack and benign counts, client sizes, and class proportions. These results describe this configuration and do not isolate the effect of any one factor.

## Artifacts and privacy

Every completed run appears under `runs/<run-id>/` after atomic publication. Files include `config.json` with package versions, `schema.json`, `metrics.json`, `history.json`, five default safetensors weight files, and a short `replay.csv` from held-out public or synthetic rows. The dashboard checks model metrics against their confusion matrices, verifies the replay schema and weight files, and rejects symlinked artifact paths. Logs use run IDs, counts, and diagnostics. Raw flow rows are absent from logs.

The simulated federated server receives weights, counts, and validation summaries. Raw training rows stay in their gateway partitions during federation. The harness and clients share one process on one laptop, so the partitions do not provide OS-level isolation. Model updates can reveal training information. The centralized baseline explicitly pools benchmark or synthetic training data. The prototype uses a loopback dashboard, has no external accounts or database services, and makes read-only, advisory predictions. Its input is limited to public benchmark features or synthetic rows. Deployment would require a separate security, privacy, and operational review. Differential privacy, secure aggregation, remote client authentication, malicious-client resilience, live capture, scanning, and automatic blocking are outside this prototype’s scope.

## Verification and troubleshooting

```bash
python -m pytest
python -m pip check
python -m pip install pip-audit==2.10.1
python -m pip_audit --progress-spinner off
```

- **Missing data.** Point `--data-dir` at a folder containing the official CSV `train/` and `test/` directories, or a release root that contains `WiFi_and_MQTT/attacks/csv/`. Schema errors identify the file and missing fields. If a staged subset leaves too few groups or rows, include additional official captures.
- **Missing artifacts.** Run `python -m app.demo` from the project root and refresh the dashboard. If a saved run is corrupt or incompatible, generate a new run and select it.
- **Dependency conflicts.** Check `python --version`. Create a fresh Python 3.12 virtual environment, reinstall the exact versions shown above, then run `python -m pip check`. Keep the pinned Flower version with this revision of the in-process simulation.
- **Port in use.** Add `--server.port 8502` to the dashboard command and browse to [http://127.0.0.1:8502](http://127.0.0.1:8502).
- **Dependency audit.** The verification audit queries published advisories. PyPI auditing skips the local `+cpu` Torch build identifier, so the base `torch==2.15.0` release was checked separately. A clean result is limited to packages and advisories the database covers.

| File | Purpose |
| --- | --- |
| `app/data.py` | Synthetic generator, CSV validation and sampling, leakage checks, and gateway partitioning |
| `app/model.py` | CPU neural network, parameter conversion, training, and inference |
| `app/federation.py` | Flower clients, local proxies, server, and validation aggregation |
| `app/evaluation.py` | Test routing, confusion matrices, and metrics |
| `app/artifacts.py` | Safe model files, run publication, schema validation, and replay |
| `app/demo.py`, `app/train.py` | CLI entry points |
| `dashboard.py` | Streamlit dashboard |
| `tests/` | Parser, partition, FedAvg, artifact, CPU smoke, and dashboard tests |

The current macOS verification passed 33 pytest checks, `pip check`, and a live loopback Streamlit HTTP and WebSocket smoke test. It exercised both synthetic partitions on the same held-out records, replay of bundled and newly generated results, and the benchmark CLI on release-style CSV fixtures with 12 gateways. An earlier Linux dependency audit reported zero known vulnerabilities for 101 resolved packages and for the base PyTorch release. Its PyPI check excluded the `+cpu` wheel.

## From run files to the dashboard

| Generated file | When you use it |
| --- | --- |
| `config.json` | Check the data mode, seed, partitions, model settings, packages, and held-out fingerprint. |
| `schema.json` | Check the exact feature names and order plus the input transformation. |
| `history.json` | Inspect the per-round FedAvg validation loss, confusion counts, and client training counts. |
| `metrics.json` | Read final test comparisons and gateway sample counts. |
| `local_0.safetensors`, `local_1.safetensors`, `local_2.safetensors` | Load default gateway models for ICU, Patient Ward, and Remote Monitoring respectively. |
| `fedavg.safetensors` and `central.safetensors` | Load the two shared models for replay. |
| `replay.csv` | Supply a bounded set of saved test examples. Its label and gateway columns are kept out of the model features. |

During training each run is written to a staging directory. It becomes visible in the dashboard after the final directory rename succeeds. You can compare `held_out_sha256` in two `config.json` files to check that the ordered transformed test rows, labels and gateway assignments match.

## Finish and demonstrate the project

Run the tests and both training conditions from the project root:

```bash
python -m pip check
python -m pytest
python -m app.demo --partition non-iid
python -m app.demo --partition iid
python -m streamlit run dashboard.py --server.address 127.0.0.1
```

A successful training command prints the path to a completed run. In the demo, verify the **Synthetic demo** banner and the **All gateways** and the individual gateway scopes. Compare the three models and replay a few rows. To stop the dashboard, press **Ctrl+C** in its terminal.

If `python -m app.demo` says it cannot find `app`, use `pwd` on macOS/Linux or `Get-Location` on PowerShell and go back to the extracted project root. In VS Code, choose the same Python environment you used to install dependencies. On Windows, you can run the environment's executable directly, as shown in Setup.

For a short demo explanation, say: “The clients in our simulation learn from separate groups of records. Our federated model combines their weights, and we test every model on matching held-out flows. In the non-IID run, FedAvg detects 46 of the ward's 75 synthetic attacks. We also count false alerts to understand the trade-off.” Use the synthetic results for the demo and mark official dataset evaluation as pending.

## Complete source code

Copy each block into the exact path in its heading if you are building from an empty folder. The listing includes every project-authored Python program, the dependency and dashboard configuration files, and the full tests. The commands above generate data, fitted weights, and run reports after setup. Keep the project's folder structure when copying these blocks.


### 01 `requirements.txt`

```text
# Install CPU PyTorch 2.15.0 separately. See README.
numpy==2.3.5
pandas==2.2.3
scikit-learn==1.8.0
flwr==1.45.0
streamlit==1.67.0
safetensors==0.7.0
pytest==9.2.0
# Security-sensitive transitive versions used for verification.
cryptography==50.0.0
pillow==13.0.0
websockets==16.1.1
```

### 02 `.gitignore`

```text
/.venv*/
__pycache__/
.pytest_cache/
*.py[cod]
.DS_Store
/data/
/datasets/
/runs/
*.csv
*.pcap*
*.safetensors
/outputs/
```

### 03 `app/__init__.py`

```python
"""Local healthcare flow classification research prototype."""

import os

# The in-process simulation has no external telemetry destination.
os.environ["FLWR_TELEMETRY_ENABLED"] = "0"
```

### 04 `app/data.py`

```python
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
```

### 05 `app/model.py`

```python
"""Shared CPU classifier and training code."""

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


class FlowMLP(nn.Sequential):
    def __init__(self, inputs):
        super().__init__(nn.Linear(inputs, 64), nn.ReLU(), nn.Linear(64, 32),
                         nn.ReLU(), nn.Linear(32, 1))


def parameters(model):
    return [value.detach().numpy().copy() for value in model.state_dict().values()]


def set_parameters(model, arrays):
    state = model.state_dict()
    model.load_state_dict({name: torch.from_numpy(array.copy())
                           for name, array in zip(state, arrays, strict=True)})


def fit(model, x, y, epochs, seed, batch_size, learning_rate):
    tensors = TensorDataset(torch.from_numpy(x), torch.as_tensor(y, dtype=torch.float32))
    loader = DataLoader(tensors, batch_size=batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    objective = nn.BCEWithLogitsLoss()
    model.train()
    for _ in range(epochs):
        for batch, labels in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = objective(model(batch).squeeze(-1), labels)
            loss.backward()
            optimizer.step()


@torch.inference_mode()
def scores(model, x):
    model.eval()
    probabilities = [model(batch).squeeze(-1).sigmoid().numpy()
                     for batch in torch.from_numpy(x).split(4096)]
    result = np.concatenate(probabilities)
    if not np.isfinite(result).all():
        raise ValueError("Model produced a nonfinite prediction.")
    return result


@torch.inference_mode()
def loss_on(model, x, y):
    model.eval()
    logits = model(torch.from_numpy(x)).squeeze(-1)
    return float(nn.functional.binary_cross_entropy_with_logits(
        logits, torch.as_tensor(y, dtype=torch.float32)))
```

### 06 `app/evaluation.py`

```python
"""Metrics and gateway-aware inference for all three approaches."""

import numpy as np
from sklearn.metrics import confusion_matrix

from app.model import scores

THRESHOLD = 0.5
APPROACHES = {"local": "Local only", "fedavg": "Flower FedAvg", "central": "Centralized"}


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def summary(tn, fp, fn, tp):
    tn, fp, fn, tp = map(int, (tn, fp, fn, tp))
    attack_f1 = ratio(2 * tp, 2 * tp + fp + fn)
    benign_f1 = ratio(2 * tn, 2 * tn + fp + fn)
    return {
        "samples": tn + fp + fn + tp, "benign": tn + fp, "attack": tp + fn,
        "attack_precision": ratio(tp, tp + fp), "attack_recall": ratio(tp, tp + fn),
        "macro_f1": (attack_f1 + benign_f1) / 2 if None not in (attack_f1, benign_f1) else None,
        "false_positive_rate": ratio(fp, fp + tn),
        "confusion_matrix": [[tn, fp], [fn, tp]],
    }


def classification(y, probabilities):
    y, probabilities = np.asarray(y), np.asarray(probabilities)
    if y.ndim != 1 or probabilities.shape != y.shape or not np.isin(y, [0, 1]).all():
        raise ValueError("Classification requires a score for each binary label.")
    if not ((probabilities >= 0) & (probabilities <= 1)).all():
        raise ValueError("Classification scores must be finite and between 0 and 1.")
    return summary(*confusion_matrix(y, probabilities >= THRESHOLD, labels=[0, 1]).ravel())


def predict(approach, models, x, assigned):
    if approach not in APPROACHES:
        raise ValueError("Unknown approach.")
    if approach != "local":
        return scores(models[approach], x)
    result = np.empty(len(x), dtype=np.float32)
    for index in np.unique(assigned):
        mask = assigned == index
        result[mask] = scores(models[f"local_{index}"], x[mask])
    return result
```

### 07 `app/federation.py`

```python
"""Actual Flower Server and FedAvg connected by in-process client proxies."""

from math import isfinite

from flwr.client import NumPyClient
from flwr.common import DisconnectRes, ndarrays_to_parameters, parameters_to_ndarrays
from flwr.server import Server, SimpleClientManager
from flwr.server.client_proxy import ClientProxy
from flwr.server.strategy import FedAvg

from app.evaluation import classification, summary
from app.model import FlowMLP, fit, loss_on, parameters, scores, set_parameters

CELLS = ("tn", "fp", "fn", "tp")


def aggregate_confusion_counts(results):
    return {cell: sum(metrics[cell] for _, metrics in results) for cell in CELLS}


class GatewayClient(NumPyClient):
    def __init__(self, train, validation, settings, index):
        self.train = train
        self.validation = validation
        self.settings = settings
        self.index = index
        self.model = FlowMLP(train[0].shape[1])

    def get_parameters(self, config):
        return parameters(self.model)

    def fit(self, arrays, config):
        set_parameters(self.model, arrays)
        x, y = self.train
        seed = self.settings.seed + 1000 * config["round"] + self.index
        fit(self.model, x, y, self.settings.local_epochs, seed,
            self.settings.batch_size, self.settings.learning_rate)
        return parameters(self.model), len(y), {}

    def evaluate(self, arrays, config):
        set_parameters(self.model, arrays)
        x, y = self.validation
        result = classification(y, scores(self.model, x))["confusion_matrix"]
        return loss_on(self.model, x, y), len(y), dict(zip(CELLS, result[0] + result[1]))


class InProcessProxy(ClientProxy):
    def __init__(self, cid, client):
        super().__init__(cid)
        self.node_id = int(cid)
        self.client = client.to_client()

    def get_properties(self, ins, timeout, group_id):
        return self.client.get_properties(ins)

    def get_parameters(self, ins, timeout, group_id):
        return self.client.get_parameters(ins)

    def fit(self, ins, timeout, group_id):
        return self.client.fit(ins)

    def evaluate(self, ins, timeout, group_id):
        return self.client.evaluate(ins)

    def reconnect(self, ins, timeout, group_id):
        return DisconnectRes(reason="in-process simulation complete")


class RecordingFedAvg(FedAvg):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.rounds = {}
        self.history = []

    def aggregate_fit(self, server_round, results, failures):
        if failures or len(results) != self.min_fit_clients:
            raise RuntimeError(f"Flower fit round {server_round} lost a gateway.") from (
                failures[0] if failures and isinstance(failures[0], BaseException) else None)
        ordered = sorted(results, key=lambda pair: int(pair[0].cid))
        for _, update in ordered:
            if (update.metrics or type(update.num_examples) is not int
                    or update.num_examples <= 0
                    or update.parameters.tensor_type != "numpy.ndarray"
                    or not update.parameters.tensors):
                raise ValueError("Expected Flower weight tensors and a positive training count with no fit metrics.")
        aggregate, metrics = super().aggregate_fit(server_round, ordered, failures)
        self.rounds[server_round] = {
            "fit_examples_by_client": {proxy.cid: update.num_examples for proxy, update in ordered},
            "client_fit_tensor_bytes": sum(
                len(tensor) for _, update in ordered for tensor in update.parameters.tensors),
        }
        return aggregate, metrics

    def aggregate_evaluate(self, server_round, results, failures):
        if failures or len(results) != self.min_evaluate_clients:
            raise RuntimeError(f"Flower validation round {server_round} lost a gateway.") from (
                failures[0] if failures and isinstance(failures[0], BaseException) else None)
        ordered = sorted(results, key=lambda pair: int(pair[0].cid))
        for _, res in ordered:
            if (set(res.metrics) != set(CELLS)
                    or any(type(value) is not int or value < 0 for value in res.metrics.values())
                    or type(res.num_examples) is not int or res.num_examples <= 0
                    or sum(res.metrics.values()) != res.num_examples
                    or not isfinite(res.loss) or res.loss < 0):
                raise ValueError("Expected validation loss, a positive count and four matching confusion counts.")
        loss, counts = super().aggregate_evaluate(server_round, ordered, failures)
        result = summary(*(counts[cell] for cell in CELLS))
        self.history.append({"round": server_round, "validation_loss": loss,
                             **self.rounds[server_round], **result})
        return loss, {name: result[name] for name in ("macro_f1", "attack_recall")
                      if result[name] is not None}


def simulate(clients, initial, rounds):
    manager = SimpleClientManager()
    for index, client in enumerate(clients):
        manager.register(InProcessProxy(str(index), client))
    count = len(clients)
    strategy = RecordingFedAvg(
        min_fit_clients=count, min_evaluate_clients=count, min_available_clients=count,
        initial_parameters=ndarrays_to_parameters(initial), accept_failures=False,
        on_fit_config_fn=lambda n: {"round": n}, inplace=False,
        fit_metrics_aggregation_fn=lambda _: {},
        evaluate_metrics_aggregation_fn=aggregate_confusion_counts,
    )
    server = Server(client_manager=manager, strategy=strategy)
    server.set_max_workers(1)
    server.fit(num_rounds=rounds, timeout=None)
    return parameters_to_ndarrays(server.parameters), strategy.history
```

### 08 `app/artifacts.py`

```python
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
```

### 09 `app/train.py`

```python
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
```

### 10 `app/demo.py`

```python
"""Train all three approaches on deterministic synthetic network flows."""

import argparse

from app.data import synthetic
from app.train import Settings, arguments, run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    arguments(parser)
    settings = Settings(**vars(parser.parse_args()))
    try:
        settings.validate()
        run_id = run(synthetic(settings.seed), settings, "demo")
    except (ValueError, OSError) as exc:
        parser.exit(2, f"Synthetic demo error: {exc}\n")
    print(f"Completed synthetic demo: runs/{run_id}")


if __name__ == "__main__":
    main()
```

### 11 `dashboard.py`

```python
"""Read-only local Streamlit interface for completed experiments."""

import pandas as pd
import streamlit as st
from safetensors import SafetensorError

from app.artifacts import list_runs, read_run, replay_predictions
from app.evaluation import APPROACHES

METRICS = {"samples": "Samples", "benign": "Benign", "attack": "Attack",
           "attack_precision": "Attack precision", "attack_recall": "Attack recall",
           "macro_f1": "Macro F1", "false_positive_rate": "False-positive rate"}
DISPLAY_ERRORS = (OSError, ValueError, KeyError, TypeError, IndexError, RuntimeError, SafetensorError)


def setup_commands():
    st.code("python -m app.demo", language="bash")
    st.code('python -m app.train --data-dir "data/CICIoMT2024" --partition non-iid', language="bash")
    st.caption("Set the benchmark path to your extracted CICIoMT2024 feature CSV directory.")


def display(config, metrics, history, run):
    mode = "Synthetic demo" if config["mode"] == "demo" else "CICIoMT2024 · Wi-Fi/MQTT"
    st.subheader(mode)
    st.caption(f'{config["partition"]} partition · Seed {config["seed"]} · '
               f'{config["clients"]} gateways · Decision threshold {config["threshold"]:.2f}')
    if config["mode"] == "demo":
        st.info("All rows and metrics in this run come from synthetic data.")
    else:
        st.caption("Evaluation uses a bounded sample from the supplied official test split.")

    scopes = ("All gateways", *(name for name in config["gateways"] if name in metrics["evaluation"]))
    scope = st.radio("Test scope", scopes, horizontal=True)
    st.subheader("Held-out model comparison")
    selected = metrics["evaluation"][scope]
    compare = pd.DataFrame.from_dict(
        {name: {label: selected[approach][field] for field, label in METRICS.items()}
         for approach, name in APPROACHES.items()}, orient="index")
    for metric in list(METRICS.values())[3:]:
        compare[metric] = compare[metric].map(lambda value: f"{value:.3f}" if pd.notna(value) else "Undefined")
    st.dataframe(compare, width="stretch")
    st.caption("All approaches are evaluated on the same records for the selected scope.")
    if scope != "All gateways":
        training = metrics["gateways"][scope]["train"]
        st.info(f'{scope} trained on {training["attack"]} labeled attack and {training["benign"]} benign rows. '
                'Use the gateway counts and the IID run to put the comparison in context.')

    approach = st.selectbox("Model for confusion matrix and replay", tuple(APPROACHES),
                            index=1, format_func=APPROACHES.__getitem__)
    matrix, replay = st.columns([1, 2])
    with matrix:
        st.subheader("Confusion matrix")
        st.caption("Rows are actual labels. Columns are predictions.")
        st.dataframe(pd.DataFrame(selected[approach]["confusion_matrix"],
                                 index=["Actual benign", "Actual attack"],
                                 columns=["Predicted benign", "Predicted attack"]), width="stretch")
    with replay:
        st.subheader("Replay held-out rows")
        key = (config["run_id"], scope, approach)
        if st.button("Replay up to 12 test rows", type="primary"):
            st.session_state["active_replay"] = key
        if st.session_state.get("active_replay") == key:
            try:
                predictions = replay_predictions(run, approach, scope)
            except DISPLAY_ERRORS as exc:
                st.error(f"Could not replay test rows. {exc}")
            else:
                if predictions.empty:
                    st.info("This run has no prerecorded rows for the selected scope.")
                else:
                    st.dataframe(predictions, hide_index=True, width="stretch",
                                 column_config={"Attack score": st.column_config.NumberColumn(format="%.4f")})
        else:
            st.caption("Replay runs inference on a fixed batch of saved test records.")

    st.subheader("Federated validation by round")
    rounds = pd.DataFrame(history).set_index("round")
    chart = rounds[["macro_f1", "attack_recall", "false_positive_rate"]].rename(columns=METRICS)
    st.line_chart(chart.astype(float), x_label="Federated round", y_label="Validation metric")
    with st.expander("Federation round audit"):
        st.caption("Each gateway sends model weights and its training row count. "
                   "Clients report aggregate validation loss and confusion counts. "
                   "The audit displays counts and sizes only. Weight sharing can still reveal information.")
        if "client_fit_tensor_bytes" in rounds:
            audit = pd.DataFrame(rounds["fit_examples_by_client"].tolist(), index=rounds.index)
            audit = audit.rename(columns={str(i): name for i, name in enumerate(config["gateways"])})
            audit["Client fit tensor bytes"] = rounds["client_fit_tensor_bytes"]
            st.dataframe(audit, width="stretch")
            st.caption("Gateway columns show local training row counts. Bytes cover serialized model tensors "
                       "sent by clients during fit. The simulation uses in-process calls.")
        else:
            st.info("This run predates tensor size logging. Train a new run to see the audit.")
    with st.expander("Sample counts by gateway"):
        samples = [{"Gateway": gateway, "Split": split.title(), **{METRICS[k]: v for k, v in count.items()}}
                   for gateway, parts in metrics["gateways"].items() for split, count in parts.items()]
        st.dataframe(pd.DataFrame(samples), hide_index=True, width="stretch")


def main():
    st.set_page_config(page_title="Healthcare flow detection", layout="wide")
    st.title("Healthcare flow detection")
    st.caption("Compare local, federated, and centralized models across simulated hospital gateways.")
    try:
        runs = list_runs()
        if not runs:
            st.info("No completed runs available. Generate results in a terminal, then refresh this page.")
            setup_commands()
            return
        run_id = st.selectbox("Completed run", runs)
        loaded = read_run(run_id)
        _, config, _, metrics, history = loaded
        display(config, metrics, history, loaded)
    except DISPLAY_ERRORS as exc:
        st.error(f"Could not display this run. {exc}")
        setup_commands()


if __name__ == "__main__":
    main()
```

### 12 `.streamlit/config.toml`

```toml
[server]
address = "127.0.0.1"
headless = true
enableCORS = true
enableXsrfProtection = true

[browser]
gatherUsageStats = false

[theme]
base = "light"
primaryColor = "#087e83"
backgroundColor = "#ffffff"
secondaryBackgroundColor = "#edf5f6"
textColor = "#142c38"
```

### 13 `tests/test_data.py`

```python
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
```

### 14 `tests/test_pipeline.py`

```python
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
```
