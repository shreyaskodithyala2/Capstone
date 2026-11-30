"""Tables across arms, satellites and fleets.

  python summarize.py results/fleet_1 results/fleet_2 ...   -> results/summary.md (+ printout)
"""
import json
import os
import sys

import numpy as np

ARMS = [("solo", "Solo"), ("solo_ft", "Solo + fine-tune"), ("fed", "Plain FL"), ("pers", "FL + personalization"),
        ("central", "Centralised (pooled data)")]
SELS = [("federated", "fleet settings"), ("local", "own settings")]
BASE = [("out_of_limit", "Limit check"), ("GlobalSTD3", "GlobalSTD (3 sd)"), ("GlobalSTD5", "GlobalSTD (5 sd)"), ("iForest", "iForest")]


def g(d, *ks, default=np.nan):
    for k in ks:
        if not isinstance(d, dict) or k not in d or d[k] is None:
            return default
        d = d[k]
    return d


def fleet_rows(path):
    rows = {}
    for arm, _ in ARMS:
        p = f"{path}/results_{arm}.json"
        if not os.path.exists(p):
            continue
        R = json.load(open(p))
        sats = [s for s in R if s.startswith("SAT_")]
        for sel, _ in SELS:
            per = {}
            for s in sats:
                r = R[s][sel]
                per[s] = dict(f_anom=g(r, "anomalies", "global_EW_F_0.50"), f_all=g(r, "all", "global_EW_F_0.50"),
                              p_anom=g(r, "anomalies", "global_EW_precision"), r_anom=g(r, "anomalies", "global_EW_recall"),
                              caught=g(r, "n_detected", default=0), n=g(r, "n_anomalies", default=0),
                              fa=g(r, "n_false_alarm_events", default=0), unseen=g(r, "recall_unseen_families"),
                              chan=g(r, "anomalies", "chan_EW_F_0.50") if "chan_EW_F_0.50" in r.get("anomalies", {}) else np.nan)
            rows[(arm, sel)] = per
    base = {}
    pb = f"{path}/baselines.json"
    if os.path.exists(pb):
        B = json.load(open(pb))
        for k, _ in BASE:
            base[k] = {s: dict(f_anom=g(B[s], k, "anomalies", "global_EW_F_0.50"), f_all=g(B[s], k, "all", "global_EW_F_0.50"))
                       for s in B}
    return rows, base


def main(paths):
    F = {os.path.basename(p.rstrip("/")): fleet_rows(p) for p in paths}
    out = ["# Results: Basilisk fleet, 3 satellites", "",
           f"Fleets: {', '.join(F)}. Test half (days 182-364) scored once with ESA-ADB's metrics. "
           "Headline (declared before training): FL + personalization vs Solo, fleet settings, anomalies-only event-wise F0.5.", ""]
    out += ["## Fleet means (mean over satellites; across fleets: mean [min-max])", "",
            "| Model | Settings | F0.5 anomalies | F0.5 all events | Caught | False alarms | Unseen-family recall |",
            "|---|---|---|---|---|---|---|"]

    def agg(vals):
        v = [x for x in vals if not np.isnan(x)]
        if not v:
            return "-"
        return f"{np.mean(v):.3f}" if len(v) == 1 else f"{np.mean(v):.3f} [{min(v):.3f}-{max(v):.3f}]"
    for arm, an in ARMS:
        for sel, sn in SELS:
            fa, fl, ca, nn, fal, un = [], [], [], [], [], []
            for k, (rows, _) in F.items():
                if (arm, sel) not in rows:
                    continue
                per = rows[(arm, sel)]
                fa.append(np.nanmean([x["f_anom"] for x in per.values()]))
                fl.append(np.nanmean([x["f_all"] for x in per.values()]))
                ca.append(sum(x["caught"] for x in per.values())); nn.append(sum(x["n"] for x in per.values()))
                fal.append(sum(x["fa"] for x in per.values()))
                un.append(np.nanmean([x["unseen"] for x in per.values()]))
            if fa:
                out.append(f"| {an} | {sn} | {agg(fa)} | {agg(fl)} | {sum(ca)}/{sum(nn)} | {sum(fal)} | {agg(un)} |")
    out += ["", "## Baselines (no forecaster)", "", "| Method | F0.5 anomalies | F0.5 all events |", "|---|---|---|"]
    for k, bn in BASE:
        fa = [np.nanmean([x["f_anom"] for x in base[k].values()]) for _, (_, base) in F.items() if k in base]
        fl = [np.nanmean([x["f_all"] for x in base[k].values()]) for _, (_, base) in F.items() if k in base]
        if fa:
            out.append(f"| {bn} | {agg(fa)} | {agg(fl)} |")
    out += ["", "## Telemanom-ESA (ESA-ADB's forecasting benchmark, PyTorch port, official thresholding code)", "",
            "| Variant | F0.5 anomalies | F0.5 all events | Caught | False alarms | Unseen-family recall |", "|---|---|---|---|---|---|"]
    for sub, name in (("telemanom", "Telemanom-ESA, inputs = target channels"),
                      ("telemanom_full", "Telemanom-ESA, inputs = all channels + telecommands")):
        fa, fl, ca, nn, fal, un = [], [], [], [], [], []
        for p in paths:
            f = f"{p}/results_{sub}.json"
            if not os.path.exists(f):
                continue
            T = json.load(open(f))
            fa.append(np.mean([g(r, "anomalies", "global_EW_F_0.50") for r in T.values()]))
            fl.append(np.mean([g(r, "all", "global_EW_F_0.50") for r in T.values()]))
            ca.append(sum(r["n_detected"] for r in T.values())); nn.append(sum(r["n_anomalies"] for r in T.values()))
            fal.append(sum(r["n_false_alarm_events"] for r in T.values()))
            un.append(np.nanmean([np.nan if r["recall_unseen_families"] is None else r["recall_unseen_families"] for r in T.values()]))
        if fa:
            out.append(f"| {name} ({len(fa)} fleet{'s' if len(fa) > 1 else ''}) | {agg(fa)} | {agg(fl)} | {sum(ca)}/{sum(nn)} | {sum(fal)} | {agg(un)} |")
    out += ["", "## Per satellite (fleet settings): F0.5 anomalies / caught / false alarms", ""]
    for k, (rows, base) in F.items():
        sats = sorted({s for per in rows.values() for s in per})
        out += [f"### {k}", "", "| Model | " + " | ".join(sats) + " |", "|---" * (len(sats) + 1) + "|"]
        for arm, an in ARMS:
            if (arm, "federated") in rows:
                per = rows[(arm, "federated")]
                out.append(f"| {an} | " + " | ".join(f"{per[s]['f_anom']:.3f} / {per[s]['caught']}/{per[s]['n']} / {per[s]['fa']}" for s in sats) + " |")
        for b, bn in BASE:
            if b in base:
                out.append(f"| {bn} | " + " | ".join(f"{base[b][s]['f_anom']:.3f}" for s in sats) + " |")
        out.append("")
    txt = "\n".join(out)
    print(txt)
    open(os.path.join(os.path.dirname(paths[0].rstrip("/")), "summary.md"), "w").write(txt + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
