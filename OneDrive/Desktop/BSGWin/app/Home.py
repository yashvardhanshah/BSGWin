# app/Home.py
# Home page: the business summary of Day 1, the agent activity and the top findings.
# Run the UI from the project root with:  streamlit run app/Home.py

import pandas as pd
import streamlit as st

from utils import load_json

st.set_page_config(page_title="LogPulse Day 1", layout="wide")
st.title("LogPulse: Day 1, Build the System's Eyes")
st.caption("Predictive incident intelligence on the BGL supercomputer logs. "
           "Use the pages on the left to explore the logs and the anomalies.")

eda = load_json("eda_summary")
findings = load_json("findings")
run = load_json("run_summary")
val = load_json("validation")

# ---------------- Headline numbers (the business story) ----------------
st.subheader("What this means for an engineering team")
confirmed = findings["pipeline"]["confirmed"]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Raw log lines", f"{eda['total_lines']:,}")
c2.metric("Confirmed anomalies", f"{confirmed:,}")
c3.metric("Lines per confirmed anomaly", f"{val['lines_per_confirmed_anomaly']:,}")
c4.metric("False alarms removed by the Skeptic", f"{val['false_alarm_reduction']:.0%}")
st.write("An engineer would never read the raw lines. They get a short list of anomalies, "
         "each with a reason and proof.")

# ---------------- Step 1: dataset overview ----------------
st.subheader("Dataset overview")
d1, d2, d3, d4 = st.columns(4)
d1.metric("Time range (days)", eda["days"])
d2.metric("Nodes", f"{eda['n_nodes']:,}")
d3.metric("Templates found", f"{eda['n_templates']:,}")
d4.metric("Events after meaning merge", f"{eda['n_events']:,}")
st.caption(f"From {eda['first_timestamp']} to {eda['last_timestamp']}")

# ---------------- Agent activity ----------------
st.subheader("Agent activity")
rows = []
for s in run["steps"]:
    produced = ", ".join(f"{k}={v}" for k, v in s["result"].items())
    rows.append({"Agent / step": s["label"], "Seconds": s["seconds"], "What it produced": produced})
st.dataframe(pd.DataFrame(rows), hide_index=True)

# ---------------- Validation ----------------
st.subheader("Doctor vs Skeptic, scored against the BGL labels")
st.caption("The labels were never used to train anything. They only grade the result.")
table = pd.DataFrame(val["rows"]).rename(columns={
    "name": "Stage", "episodes": "Anomalies", "false_episodes": "False alarms",
    "episode_precision": "Precision (per anomaly)", "window_precision": "Precision (per window)",
    "window_recall": "Recall (per window)", "incident_recall": "Real incidents caught"})
st.dataframe(table, hide_index=True)

# ---------------- Step 5: top findings ----------------
st.subheader("Top confirmed anomalies")
top = pd.DataFrame([{
    "Worst window": f["peak_window"], "Where": f["scope"], "Score": f["score"],
    "Detectors": " + ".join(f["detectors"]), "Main reason": f["reasons"][0],
} for f in findings["top_findings"]])
st.dataframe(top, hide_index=True)

left, right = st.columns(2)
with left:
    st.markdown("**Most affected parts of the system**")
    st.dataframe(pd.DataFrame(findings["affected_scopes"]), hide_index=True)
with right:
    st.markdown("**Early warning signals that fired most**")
    st.dataframe(pd.DataFrame(list(findings["early_signals"].items()),
                              columns=["Signal", "Times it fired"]),
                 hide_index=True)

# ---------------- Handoff ----------------
st.subheader("What Day 2 will use")
handoff = findings["day2_handoff"]
st.write(f"{len(handoff['confirmed_windows'])} confirmed anomaly windows and these saved files: "
         + ", ".join(handoff["files"]) + ". Day 2 correlates these events across nodes and time, "
         "predicts incidents, and recommends actions.")
