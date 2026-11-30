"""Count Telemanom-ESA's caught faults, false-alarm events and unseen-family recall with the exact
functions fedsim.py uses for our arms (event_table, false_alarms), so every column matches.

  FL_FLEET=../data/fleet_1 FED_OUT=../results/fleet_1_hist30d FED_FIT_DAYS=30 python tm_score.py telemanom
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sub = sys.argv[1]
sys.argv = sys.argv[:1]
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fedsim as F  # noqa: E402
from core.esa import build_labels_df  # noqa: E402

out = {}
for s in F.SATS:
    p = f"{F.OUT}/{sub}/{s}_alarms.npy"
    if not os.path.exists(p):
        continue
    d = F.inputs(s)
    P = np.load(p)
    order = sorted(d["tg"])                                   # telemanom_esa.py columns are sorted names
    A = P[:, [order.index(c) for c in d["tg"]]]
    ts = d["tser"].iloc[d["ntr"]:].reset_index(drop=True)
    assert len(ts) == len(A)
    lab = build_labels_df(d["raw"], ts)
    y = lab[lab["Channel"].isin(d["tg"])].reset_index(drop=True)
    tru = pd.read_csv(f"{d['raw']}/truth/events_truth.csv")
    tf = sorted(set(tru[(tru.Split == "train") & (tru.Category == "Anomaly")].FaultFamily))
    ev = F.event_table(d, A, ts)
    new = ev[~ev.family.isin(tf)]
    r = json.load(open(f"{F.OUT}/{sub}/{s}.json"))
    r.update(n_anomalies=int(len(ev)), n_detected=int(ev.detected.sum()),
             recall_unseen_families=float(new.detected.mean()) if len(new) else None,
             alarm_rows_frac=float(A.any(1).mean()), **F.false_alarms(ts, A, y))
    out[s] = r
    print(s, sub, "F0.5 anom", round(r["anomalies"].get("global_EW_F_0.50", 0), 3), "all", round(r["all"].get("global_EW_F_0.50", 0), 3),
          f"caught {r['n_detected']}/{r['n_anomalies']} FA {r['n_false_alarm_events']}", flush=True)
json.dump(out, open(f"{F.OUT}/results_{sub}.json", "w"), indent=1)
