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
