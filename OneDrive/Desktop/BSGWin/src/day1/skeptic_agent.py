# src/day1/skeptic_agent.py
# Agent 3: the SKEPTIC ("are you sure?").
# Takes every anomaly the Doctor flagged and tries to knock it down with 4 checks:
#   1) Persistence : did it last long enough, or was it a one window blip?
#   2) Agreement   : did BOTH detectors (z score and isolation forest) flag it?
#   3) Daily rhythm: is it really above normal for THIS time of day?
#   4) Noise       : is it just a routine, low severity message flooding in?
# Verdict: confirmed (3 of the 3 scoring checks pass), downgraded (2 pass), rejected (0 or 1 pass,
# or the noise check fails). Every verdict comes with its reasons.

import json
import time
from collections import Counter

import pandas as pd

from src.common.config import load_config
from src.common.logger import get_logger
from src.common.schemas import Finding, CONFIRMED, DOWNGRADED, REJECTED

log = get_logger("skeptic")

DAILY_RHYTHM_PERCENTILE = 0.95   # must beat 95% of windows at the same hour of day
ROUTINE_EVENT_SEVERE_SHARE = 0.10  # an event with under 10% severe lines counts as routine
ROUTINE_WINDOW_SEVERE_RATE = 0.05  # and the window itself must have under 5% severe lines


def tag(ok: bool) -> str:
    return "PASS" if ok else "FAIL"


def run_skeptic(cfg=None) -> dict:
    cfg = cfg or load_config()
    scfg = cfg["skeptic"]
    minutes = cfg["features"]["window_minutes"]
    started = time.time()

    # Load what the Doctor flagged, the window features, and the event catalog.
    with open(cfg["paths"]["candidates"], "r", encoding="utf-8") as f:
        candidates = [Finding(**c) for c in json.load(f)]
    feat = pd.read_parquet(cfg["paths"]["features"]).set_index("window")
    feat["hour"] = feat.index.hour                     # hour of day, for the daily rhythm check
    with open(cfg["paths"]["templates"], "r", encoding="utf-8") as f:
        catalog = json.load(f)
    severe_share = {e["event_id"]: e["severe_share"] for e in catalog["events"]}

    for c in candidates:
        start, end = pd.Timestamp(c.window_start), pd.Timestamp(c.window_end)
        peak = pd.Timestamp(c.peak_window)
        episode = feat.loc[start: end - pd.Timedelta(minutes=minutes)]
        row = feat.loc[peak]
        notes = []

        # Check 1: persistence
        n_win = len(episode)
        persistent = n_win >= scfg["persistence_windows"]
        notes.append(f"{tag(persistent)} persistence: lasted {n_win} window(s) "
                     f"({n_win * minutes} min), needs {scfg['persistence_windows']}")

        # Check 2: both detectors agree
        agree = len(set(c.detectors)) == 2
        notes.append(f"{tag(agree)} agreement: flagged by {' + '.join(c.detectors)}")

        # Check 3: above normal for this time of day (compare with the same hour on every day)
        same_hour = feat[feat["hour"] == peak.hour]
        pct = max((same_hour[col] < row[col]).mean() for col in ("n_lines", "n_severe"))
        beyond_rhythm = pct >= DAILY_RHYTHM_PERCENTILE
        notes.append(f"{tag(beyond_rhythm)} daily rhythm: bigger than {pct:.0%} of windows "
                     f"at {peak.hour:02d}:00, needs {DAILY_RHYTHM_PERCENTILE:.0%}")

        # Check 4: noise. One routine event flooding the window with almost no severe lines.
        top_share = float(row["top_event_share"])
        top_sev = severe_share.get(int(row["top_event"]), 1.0)
        noisy = (top_share >= scfg["noisy_template_share"]
                 and top_sev < ROUTINE_EVENT_SEVERE_SHARE
                 and row["severe_rate"] < ROUTINE_WINDOW_SEVERE_RATE)
        notes.append(f"{tag(not noisy)} noise: top event is {top_share:.0%} of the window, "
                     f"and only {top_sev:.0%} of that event is severe")

        # Extra context (not scored)
        notes.append(f"INFO severe lines in the whole episode: {int(episode['n_severe'].sum())}; "
                     f"scope: {c.scope}")

        # Verdict
        passes = int(persistent) + int(agree) + int(beyond_rhythm)
        if noisy:
            c.verdict = REJECTED
        elif passes == 3:
            c.verdict = CONFIRMED
        elif passes == 2:
            c.verdict = DOWNGRADED
        else:
            c.verdict = REJECTED
        c.skeptic_notes = notes

    counts = Counter(c.verdict for c in candidates)
    summary = {"candidates": len(candidates),
               "confirmed": counts[CONFIRMED],
               "downgraded": counts[DOWNGRADED],
               "rejected": counts[REJECTED]}
    with open(cfg["paths"]["verified"], "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "findings": [c.to_dict() for c in candidates]}, f, indent=2)

    result = {"agent": "skeptic", **summary, "seconds": round(time.time() - started, 1)}
    log.info(f"{summary['candidates']} candidates -> {summary['confirmed']} confirmed, "
             f"{summary['downgraded']} downgraded, {summary['rejected']} rejected")
    return result


if __name__ == "__main__":
    run_skeptic()
