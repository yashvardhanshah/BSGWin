# src/day1/doctor_agent.py
# Agent 2: the DOCTOR (pathologist).
# Looks at the 5 minute feature windows and flags the abnormal ones using two detectors:
#   1) Rolling robust z score: is this window far above what the PAST 24 hours looked like?
#      (uses only past data, so it could run live)
#   2) Isolation Forest: is the COMBINATION of features unusual?
#      (fit on the whole history, so it is a retrospective detector; the Day 2
#       forecaster uses a strict time split)
# Neighbouring flagged windows are merged into one anomaly episode.
# The Doctor never sees BGL labels. Labels are only used later to score it.

import json
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from src.common.config import load_config
from src.common.logger import get_logger
from src.common.schemas import Finding
from src.day1.features import FEATURE_COLS

log = get_logger("doctor")

BASELINE_HOURS = 24   # "normal" means the previous 24 hours

# Features checked by the z score, with a minimum scale (floor).
# The floor stops a flat, near zero baseline from turning tiny changes into huge z scores.
ZSCORE_FEATURES = {
    "n_lines": 1.0,
    "n_severe": 1.0,
    "severe_rate": 0.05,
    "n_new_events": 1.0,
    "event_entropy": 0.2,
}


def rolling_zscores(feat: pd.DataFrame, base_n: int):
    """Robust z score of each feature against its own previous base_n windows."""
    z = pd.DataFrame(index=feat.index)
    med = pd.DataFrame(index=feat.index)
    for col, floor in ZSCORE_FEATURES.items():
        past = feat[col].shift(1)                      # shift so the current window is NOT in its own baseline
        roll = past.rolling(base_n, min_periods=base_n // 4)
        median = roll.median()
        mad = roll.apply(lambda x: np.median(np.abs(x - np.median(x))), raw=True)  # median absolute deviation
        scale = np.maximum(1.4826 * mad, floor)        # 1.4826 makes MAD comparable to a standard deviation
        z[col] = (feat[col] - median) / scale
        med[col] = median
    return z, med


def run_doctor(cfg=None) -> dict:
    cfg = cfg or load_config()
    dcfg = cfg["doctor"]
    start = time.time()
    minutes = cfg["features"]["window_minutes"]
    base_n = int(BASELINE_HOURS * 60 / minutes)        # how many windows make 24 hours

    feat = pd.read_parquet(cfg["paths"]["features"]).set_index("window")

    # ---- Detector 1: rolling robust z score ----
    z, med = rolling_zscores(feat, base_n)
    z_max = z.max(axis=1).fillna(0)                    # worst feature in each window
    flag_z = z_max > dcfg["z_threshold"]

    # ---- Detector 2: Isolation Forest ----
    X = np.log1p(feat[FEATURE_COLS])                   # log tames the huge spikes
    forest = IsolationForest(n_estimators=dcfg["n_estimators"],
                             contamination=dcfg["contamination"],
                             random_state=dcfg["random_seed"])
    flag_if = pd.Series(forest.fit_predict(X) == -1, index=feat.index)
    iso_score = pd.Series(-forest.score_samples(X), index=feat.index)  # higher = stranger

    # ---- Combine ----
    flagged = flag_z | flag_if
    flagged.iloc[:base_n] = False                      # first 24h has no baseline yet, ignore it
    # Fill a single window gap, so one quiet window does not split an episode in two.
    member = flagged | (flagged.shift(1, fill_value=False) & flagged.shift(-1, fill_value=False))
    # One score per window: average rank of the two detectors (0 to 1).
    score = 0.5 * z_max.rank(pct=True) + 0.5 * iso_score.rank(pct=True)

    # ---- Group consecutive flagged windows into episodes ----
    run_id = (member != member.shift()).cumsum()
    findings = []
    for _, windows in run_id[member].groupby(run_id[member]):
        idx = windows.index
        peak = score.loc[idx].idxmax()                 # the worst window of the episode

        detectors = []
        if flag_z.loc[idx].any():
            detectors.append("zscore")
        if flag_if.loc[idx].any():
            detectors.append("iforest")

        # Plain words reasons, taken from the peak window.
        reasons = []
        for col, val in z.loc[peak].sort_values(ascending=False).head(3).items():
            if val > dcfg["z_threshold"]:
                reasons.append(f"{col} = {feat.loc[peak, col]:g} vs normal {med.loc[peak, col]:g} "
                               f"(robust z {val:.1f})")
        if flag_if.loc[peak]:
            reasons.append("unusual combination of features (isolation forest)")
        if not reasons:
            reasons.append("flagged next to the peak window of this episode")

        # Where: one midplane if it dominates the peak window, otherwise system wide.
        mp, share = feat.loc[peak, "top_midplane"], feat.loc[peak, "top_midplane_share"]
        scope = mp if (share >= 0.5 and mp != "none") else "system-wide"

        findings.append(Finding(
            window_start=str(idx[0]),
            window_end=str(idx[-1] + pd.Timedelta(minutes=minutes)),
            scope=scope,
            score=round(float(score.loc[idx].max()), 4),
            detectors=detectors,
            reasons=reasons,
            peak_window=str(peak),
        ))

    findings.sort(key=lambda f: -f.score)
    with open(cfg["paths"]["candidates"], "w", encoding="utf-8") as f:
        json.dump([x.to_dict() for x in findings], f, indent=2)

    summary = {"agent": "doctor", "windows": int(len(feat)),
               "windows_flagged": int(member.sum()), "candidates": len(findings),
               "seconds": round(time.time() - start, 1)}
    log.info(f"Done: {summary}")
    return summary


if __name__ == "__main__":
    run_doctor()
