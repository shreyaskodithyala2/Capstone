"""Export the operator-in-the-loop results for the operator console (dashboard/, localhost only).

  python export_dashboard.py            # every run under out_online/test/ (+ the frozen model)
  python -m http.server 8765 --bind 127.0.0.1 --directory dashboard     # then open the page

dashboard/data/
  meta.json               channels, deployment span, update periods, runs, reference scores
  telemetry/<YYYY-MM>.json  10-minute min / max per channel (raw values; null = no telemetry)
  commands.json           telecommand firings (priority >= 2: the ones the model reads)
  events.json             labelled events (ground truth; the console reveals them via verdicts)
  runs/<run>.json         alarms with operator verdicts and per-channel spans, per-period log,
                          every fine-tune, final scores
Display only: the 10-minute buckets are for drawing; detection used every row.
"""
import os

os.environ.setdefault("NR_SET", "light")
import argparse
import csv
import glob
import json

import numpy as np

from core import online as O
from core.data import command_times

HERE = os.path.dirname(os.path.abspath(__file__))
DASH = f"{HERE}/dashboard/data"
BUCKET = 20                                   # rows (30 s grid) -> 10 minutes


def ep(t):
    return int(np.datetime64(t, "s").astype(np.int64))


def clean(o):
    """JSON for the browser: NaN / inf -> null (browsers reject NaN)."""
    if isinstance(o, float):
        return o if np.isfinite(o) else None
    if isinstance(o, (np.floating, np.integer)):
        return clean(o.item())
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, str) and o.lower() in ("nan", "inf", "-inf"):
        return None
    return o


def r4(x):
    return None if not np.isfinite(x) else round(float(x), 4)


def telemetry(dep):
    os.makedirs(f"{DASH}/telemetry", exist_ok=True)
    a0, a1 = dep.d0, dep.d1
    ts = dep.ts
    months = sorted({str(t)[:7] for t in ts[a0:a1:2000]} | {str(ts[a1 - 1])[:7]})
    for m in months:
        f = f"{DASH}/telemetry/{m}.json"
        y, mo = map(int, m.split("-"))
        nxt = f"{y + (mo == 12)}-{(mo % 12) + 1:02d}-01"
        a = max(int(np.searchsorted(ts, np.datetime64(f"{m}-01"))), a0)
        b = min(int(np.searchsorted(ts, np.datetime64(nxt))), a1)
        n = (b - a) // BUCKET
        if n <= 0:
            continue
        v = dep.vals_t[a:a + n * BUCKET].reshape(n, BUCKET, -1)
        c = dep.count_t[a:a + n * BUCKET].reshape(n, BUCKET, -1) > 0
        lo = np.where(c, v, np.inf).min(1)
        hi = np.where(c, v, -np.inf).max(1)
        out = dict(t0=ep(ts[a]), step=BUCKET * dep.grid, n=n,
                   min=[[r4(x) for x in lo[:, k]] for k in range(lo.shape[1])],
                   max=[[r4(x) for x in hi[:, k]] for k in range(hi.shape[1])])
        json.dump(out, open(f, "w"), separators=(",", ":"))
    return months


def spans(dep, alarms, rec):
    """Per-channel alarm stretches inside one alarm event: [channel index, start, end]."""
    from core import detect as D
    a, b = rec["start"] - dep.d0, rec["end"] - dep.d0
    out = []
    for c in range(alarms.shape[1]):
        for s, e in D.runs_of(alarms[a:b, c]):
            out.append([c, ep(dep.ts[rec["start"] + s]), ep(dep.ts[min(rec["start"] + e, dep.d1 - 1)])])
    return out


def run_json(dep, name, d, frozen=False):
    if frozen:
        alarms = np.load(f"{O.OUTO}/base/test_frozen.npz")["alarms"]
        recs = json.load(open(f"{O.OUTO}/base/test_frozen_alarms.json"))
        res = json.load(open(f"{O.OUTO}/base/test_frozen.json"))
        periods, updates, progress = [], [], None
        cf = f"{O.OUTO}/base/test_frozen_curve.json"           # cumulative F0.5 at every month end
        if not os.path.exists(cf):
            curve = []
            for e in dep.periods(1)[1:]:
                r = O.score_global(dep, alarms, int(e))
                curve.append(dict(end=str(dep.ts[int(e) - 1])[:10], cum_events=r.get("n_events", 0),
                                  cum_F05_frozen=r.get("global_EW_F_0.50", float("nan")),
                                  cum_precision_frozen=r.get("global_EW_precision", float("nan")),
                                  cum_recall_frozen=r.get("global_EW_recall", float("nan"))))
            json.dump(curve, open(cf, "w"))
        periods = json.load(open(cf))
    else:
        z = f"{d}/alarms.npz" if os.path.exists(f"{d}/alarms.npz") else f"{d}/alarms_state.npz"
        alarms = np.load(z)["alarms"]
        recs = json.load(open(f"{d}/alarms.json"))
        res = json.load(open(f"{d}/result.json")) if os.path.exists(f"{d}/result.json") else None
        rd = lambda f: list(csv.DictReader(open(f"{d}/{f}"))) if os.path.exists(f"{d}/{f}") else []  # noqa: E731
        periods, updates = rd("periods.csv"), rd("updates.csv")
        progress = json.load(open(f"{d}/progress.json")) if os.path.exists(f"{d}/progress.json") else None
    al = []
    for r in recs:
        al.append(dict(t=ep(r["t_start"]), te=ep(r["t_end"]), min=r["minutes"], ch=r["channels"],
                       det=r["detectors"], cmd=r["commanded"], since_cmd=r["since_command_s"],
                       v=r["verdict"], ev=r["events"], spans=spans(dep, alarms, r)))
    return dict(name=name, frozen=frozen, alarms=al, periods=periods,
                updates=[{k: v for k, v in u.items() if k != "trace"} for u in updates],
                result=res, progress=progress)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-telemetry", action="store_true")
    a = ap.parse_args()
    dep = O.Deployment("test")
    os.makedirs(f"{DASH}/runs", exist_ok=True)
    months = sorted(os.path.basename(f)[:7] for f in glob.glob(f"{DASH}/telemetry/*.json"))
    if not a.no_telemetry or not months:
        months = telemetry(dep)
    cmds = [(n, p, t) for n, p, t in command_times("M1", 2)]
    t0, t1 = dep.ts[dep.d0], dep.ts[dep.d1 - 1]
    fires = sorted((ep(x), i, p) for i, (n, p, t) in enumerate(cmds) for x in t if t0 <= x <= t1)
    json.dump(dict(names=[n for n, _, _ in cmds], fires=fires), open(f"{DASH}/commands.json", "w"),
              separators=(",", ":"))
    evs = []
    for eid, e in dep.ev.items():
        if e["end"] < t0 or e["start"] > t1:
            continue
        evs.append(dict(id=eid, cat=e["cat"], t=ep(e["start"]), te=ep(e["end"]),
                        ch=sorted({dep.chs[c] for c, _, _ in e["rows"]})))
    json.dump(sorted(evs, key=lambda x: x["t"]), open(f"{DASH}/events.json", "w"), separators=(",", ":"))
    runs = [("frozen", None)] + [(os.path.basename(d), d) for d in sorted(glob.glob(f"{O.OUTO}/test/*"))
                                 if os.path.exists(f"{d}/alarms.json")]
    names = []
    for nm, d in runs:
        js = run_json(dep, nm, d, frozen=nm == "frozen")
        json.dump(clean(js), open(f"{DASH}/runs/{nm}.json", "w"), separators=(",", ":"), allow_nan=False)
        names.append(dict(name=nm, done=js["result"] is not None,
                          periods=len(js["periods"]), alarms=len(js["alarms"])))
    B = dep.periods(1)
    meta = dict(mission="M1", channels=[dep.chs[i] for i in dep.tix], grid_s=dep.grid,
                start=ep(t0), end=ep(t1), months=months, periods=[ep(dep.ts[min(b, dep.d1 - 1)]) for b in B],
                runs=names, detectors={"A": "Telemanom (sliding window)", "B": "Forecast-error z-score",
                                       "C": "Telemetry silence", "STD": "Range (STD-k)", "drift": "Slow drift"},
                reference={"esa_best_published": 0.786, "esa_best_name": "Telemanom-ESA (pruned)"})
    json.dump(meta, open(f"{DASH}/meta.json", "w"), indent=1)
    print(f"-> {DASH}: {len(months)} telemetry months, {len(fires)} commands, {len(evs)} events, runs {names}")


if __name__ == "__main__":
    main()
