# GitHub reference and project alignment

Use the repository as a **related federated-learning implementation reference**. The earlier intrusion notebook is the closest comparison for the detection task. The current branch is a reference for making the federated message boundary visible.

## Evidence reviewed

- [Current main snapshot at 1d98ea2](https://github.com/sathvikmaahi/Distributed-Threat-Detection-Ensuring-Privacy-in-Cyber-Security-Using-Federated-Learning/tree/1d98ea2c2fe49ecb7314c5243b1065c5bb62e076). Reviewed the README, architecture notes, averaging function, training pipeline, and boundary tests.
- [Earlier intrusion notebook at a60230c](https://github.com/sathvikmaahi/Distributed-Threat-Detection-Ensuring-Privacy-in-Cyber-Security-Using-Federated-Learning/blob/a60230cde54de37907ac8d45f0548d5c1dad42ed/FL_(CNN).ipynb). Reviewed the data preparation, three-client split, training, averaging, and evaluation cells.
- [Change that replaced the intrusion notebook](https://github.com/sathvikmaahi/Distributed-Threat-Detection-Ensuring-Privacy-in-Cyber-Security-Using-Federated-Learning/commit/6ca264f62a24a3123f1fd49e1258a650b2db3aa4). The branch name and GitHub repository title can be misleading because the title still reflects earlier work.

## How closely they match

| Aspect | Earlier notebook | Current GitHub branch | Our healthcare IDS |
| --- | --- | --- | --- |
| Task | Network intrusion classification | Generate an after-visit summary | Classify network flows as benign or attack |
| Inputs | CSV named `KDDTrain+.csv` | Synthetic clinical notes | Synthetic network-flow features and optional CICIoMT2024 feature CSVs |
| Model | PyTorch CNN | Small PyTorch causal language model | PyTorch multilayer perceptron |
| Clients | Three sequential slices of a table | Three simulated hospitals | ICU, Patient Ward and Remote Monitoring by default |
| Weight aggregation | Arithmetic mean across the local models | Mean weighted by local training counts | Flower FedAvg weighted by local training counts |
| Review | Round accuracy and client evaluation in a notebook | Round log with update metadata | Matching held-out evaluation, browser-based replay and federation round audit |

The older notebook is **closely related in task and training workflow**. The current branch is **closely related in architecture and differs in task, inputs, and model output**. A percentage would imply a measurement of similarity, so the comparison uses concrete overlaps. Their results cannot serve as a numerical baseline for ours because the data, splits and learning objectives differ.

The earlier notebook fits scaling before creating the client and test slices. Its shown test slice takes the division remainder after three equally sized client slices, so this split can yield only zero to two rows. Our project creates distinct training, validation and test sets and compares three approaches on the same 450 synthetic held-out records. Both GitHub snapshots were inspected as source. Their code and model files were not executed or loaded.

## Improvements applied to our code

1. **Visible federation round audit.** Each recorded round gives the actual local training-row count for each client and the sum of the serialized tensors returned during fitting. No raw records or tensor values appear in the audit. The displayed byte count excludes protocol overhead and is calculated in an in-process simulation.
2. **Fit and validation data checks.** The aggregation strategy accepts model tensors and positive counts during fitting, with an empty fit metrics map. During evaluation it accepts finite, nonnegative validation loss and four nonnegative integer confusion counts that add up to the validation count. Regression tests confirm that extra metadata is rejected in both phases.
3. **Gateway-level results and replay.** New runs publish the same three model comparisons for each gateway. The scope selector filters the confusion matrix and replay rows to the selected gateway. Existing runs remain readable and show the scopes they contain.
4. **Reproducible results.** The project keeps the same training task and uses the final FedAvg round for the reported metrics. The IID and non-IID synthetic runs were regenerated using the same seed.

The audit documents which data the simulation passes between clients and the coordinator. It does not provide differential privacy, secure aggregation, or isolation equivalent to different hospital machines. The centralized baseline pools public or synthetic training records separately from the federated process.

## Verified non-IID synthetic results

Macro F1 on the shared held-out evaluation set.

| Scope | Local only | Flower FedAvg | Centralized |
| --- | ---: | ---: | ---: |
| All gateways | 0.582 | 0.684 | 0.753 |
| ICU | 0.637 | 0.671 | 0.747 |
| Patient Ward | 0.333 | 0.691 | 0.760 |
| Remote Monitoring | 0.553 | 0.689 | 0.753 |

Each of the five default non-IID rounds records ICU **780**, Patient Ward **516**, and Remote Monitoring **504** training rows. In each round their serialized fitting tensors total **33,036 bytes**. Both synthetic training modes ran successfully, and 33 tests passed on Apple Silicon, including the round audit, gateway evaluation, dashboard replay, and the benchmark CLI with generated release-style inputs. Evaluation on the official CICIoMT2024 data remains pending.

## Run the update

Install the dependencies using the README, then run:

```bash
python -m app.demo --partition non-iid
python -m app.demo --partition iid
python -m streamlit run dashboard.py --server.address 127.0.0.1
```

In Streamlit, choose a newly completed run, select a **Test scope**, and expand **Federation round audit**.

For a report or viva, describe the link this way: “Our work applies the earlier repository’s federated intrusion-detection idea to simulated healthcare network gateways. We also adapt the current clinical demo’s audit idea so reviewers can see what clients contribute during each Flower round.”
