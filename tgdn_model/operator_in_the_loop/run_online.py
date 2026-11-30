"""Operator-in-the-loop deployment experiment, lightweight M1 (see core/online.py).

  python run_online.py prepare                     # base error streams, frozen alarms + scores
  python run_online.py run --deploy test --variant alarm [--set lr=1e-4,steps=300] [--name N]
  python run_online.py run --deploy foldA|foldB ...  # rehearsal inside the training years
  python run_online.py report                      # tables over every finished run
  python run_online.py status

Laptop-safe (nice 10, 2 CPU threads, one GPU job), resumable after a crash (state saved after
every period), every period logged. Outputs: out_online/<deploy>/<name>/
  log.txt        one line per period: alarms + verdicts, events caught, cumulative F0.5 vs frozen
  periods.csv    the same as a table          updates.csv  every fine-tune (val before/after, kept?)
  alarms.json    every alarm: time, channels, detectors, commanded?, operator verdict, events
  result.json    final scores (all aspects), per year, vs the frozen model; events.csv per event
  alarms.npz     per-row alarms + detector bits (dashboard)      models/v<k>.pt  every kept model
"""
import os
import sys

os.environ.setdefault("NR_SET", "light")
import argparse
import csv
import json
import time

import numpy as np
import torch

from core import online as O
from core.train import pick_device, series_errors
from core.score import fmt

DEPLOYS = ("test", "foldA", "foldB")
HEAD = ["global_EW_F_0.50", "global_EW_precision", "global_EW_recall"]


def now():
    return time.strftime("%H:%M:%S")


def base_paths(name):
    d = f"{O.OUTO}/base"
    os.makedirs(d, exist_ok=True)
    return f"{d}/{name}_err.npy", f"{d}/{name}_frozen.npz", f"{d}/{name}_frozen.json"


def prepare(a):
    dev = pick_device()
    for name in a.deploys.split(","):
        t0 = time.time()
        dep = O.Deployment(name)
        fe, fa, fj = base_paths(name)
        if not os.path.exists(fe):
            np.save(fe, O.base_stream(dep, dev))
            print(f"[{now()}] {name}: base errors {dep.d1:,} rows ({time.time() - t0:.0f}s)", flush=True)
        err = np.load(fe)
        if not os.path.exists(fa):
            X, bits = O.detect(dep, err, dep.d0, dep.d1, workers=a.workers)
            recs = O.review(dep, X, bits, dep.d1, dep.d0, {})
            np.savez_compressed(fa, alarms=X, bits=bits)
            json.dump(list(recs.values()), open(fa.replace(".npz", "_alarms.json"), "w"), indent=0)
            print(f"[{now()}] {name}: frozen alarms ({time.time() - t0:.0f}s)", flush=True)
        if not os.path.exists(fj):
            X = np.load(fa)["alarms"]
            r = O.score_full(dep, X)
            json.dump(r, open(fj, "w"), indent=1, default=float)
        r = json.load(open(fj))
        print(f"[{now()}] {name} frozen: {fmt(r['headline'])}", flush=True)
        if name == "test":
            ref = json.load(open(f"{O.BASE}/{O.MK}/result.json"))["headline"]["global_EW_F_0.50"]
            print(f"   reference (cloud run, CUDA): EW F0.5 {ref:.4f}", flush=True)


def parse_set(s):
    ft = dict(O.FT)
    for kv in filter(None, (s or "").split(",")):
        k, v = kv.split("=")
        assert k in ft, f"unknown setting {k}; known: {list(ft)}"
        ft[k] = type(ft[k])(float(v)) if isinstance(ft[k], int) else type(ft[k])(v)
    return ft


def run_name(variant, ft):
    diff = [f"{k}={ft[k]:g}" for k in O.FT if ft[k] != O.FT[k]]
    return variant + ("__" + "__".join(diff) if diff else "")


def run(a):
    ft = parse_set(a.set)
    name = a.name or run_name(a.variant, ft)
    out = f"{O.OUTO}/{a.deploy}/{name}"
    os.makedirs(f"{out}/models", exist_ok=True)
    logf = open(f"{out}/log.txt", "a")

    def log(s):
        s = f"[{now()}] {s}"
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    dev = pick_device()
    t_load = time.time()
    dep = O.Deployment(a.deploy)
    fe, fa, _ = base_paths(a.deploy)
    assert os.path.exists(fa), "run `python run_online.py prepare` first"
    err = np.load(fe)                                  # full stream; deployment rows get replaced
    frozen = np.load(fa)["alarms"]
    B = dep.periods(ft["cadence"])
    K = len(B) - 1
    n = dep.d1 - dep.d0
    st_f = f"{out}/state.json"
    if os.path.exists(st_f):                           # resume
        st = json.load(open(st_f))
        assert st["variant"] == a.variant and st["ft"] == ft, "existing run has other settings"
        k0, ver = st["k"], st["version"]
        err[dep.d0:] = np.load(f"{out}/stream.npy")
        z = np.load(f"{out}/alarms_state.npz")
        alarms, bits = z["alarms"], z["bits"]
        recs = {int(r["start"]): r for r in json.load(open(f"{out}/alarms.json"))}
        model = dep.model(f"{out}/models/v{ver}.pt")
        log(f"resumed at period {k0 + 1}/{K} (model v{ver})")
    else:
        k0, ver = 0, 0
        alarms, bits = np.zeros((n, len(dep.tix)), np.uint8), np.zeros((n, len(dep.tix)), np.uint8)
        recs = {}
        model = dep.model()
        torch.save(model.state_dict(), f"{out}/models/v0.pt")
        for f in ("periods.csv", "updates.csv"):
            if os.path.exists(f"{out}/{f}"):
                os.remove(f"{out}/{f}")
        log(f"{a.deploy} | variant {a.variant} | {K} periods of {ft['cadence']} month(s) | "
            f"{dep.ts[dep.d0]} .. {dep.ts[dep.d1 - 1]} | settings {ft} | device {dev}")
    anchor = dep.model() if ft["sp"] > 0 else None
    model.to(dev)
    log(f"loaded in {time.time() - t_load:.0f}s")
    last = min(K, k0 + a.periods) if a.periods else K
    t_run = time.time()
    for k in range(k0, last):
        tk = time.time()
        s, e = int(B[k]), int(B[k + 1])
        e1 = min(e + O.LATENCY, dep.d1)
        if k > 0 or ver > 0:                           # this period's errors from the current model
            seg = series_errors(model, dep.X, dep.cmd, dev, s, e1)[:, dep.tix]
            err[s:e1] = O.f16(seg)
            del seg
            O.free_gpu(dev)
        t_err = time.time() - tk
        e0 = O.warm_start(dep, s, dep.rows(ft["warm_days"]))
        X, bb = O.detect(dep, err, e0, e1)
        alarms[s - dep.d0:e - dep.d0] = X[s - e0:e - e0]
        bits[s - dep.d0:e - dep.d0] = bb[s - e0:e - e0]
        O.review(dep, alarms, bits, e, s, recs)
        t_det = time.time() - tk - t_err
        new = [r for r in recs.values() if s <= r["start"] < e]
        vc = {v: sum(r["verdict"] == v for r in new) for v in ("anomaly", "rare_event", "false_alarm",
                                                                "commanded", "comm_gap")}
        evp_on, evp_fr = O.caught(dep, alarms, s, e), O.caught(dep, frozen, s, e)
        cum_on, cum_fr = O.score_global(dep, alarms, e), O.score_global(dep, frozen, e)
        row = dict(period=k + 1, start=str(dep.ts[s])[:10], end=str(dep.ts[e - 1])[:10], model=f"v{ver}",
                   alarms=len(new), **vc,
                   events=len(evp_on), caught=sum(v is not None for v in evp_on.values()),
                   caught_frozen=sum(v is not None for v in evp_fr.values()),
                   alarm_rows=int(alarms[s - dep.d0:e - dep.d0].max(1).sum()),
                   alarm_rows_frozen=int(frozen[s - dep.d0:e - dep.d0].max(1).sum()),
                   cum_events=cum_on.get("n_events", 0),
                   **{f"cum_{h.split('_')[-1] if 'F_' not in h else 'F05'}": cum_on.get(h, np.nan) for h in HEAD},
                   **{f"cum_{h.split('_')[-1] if 'F_' not in h else 'F05'}_frozen": cum_fr.get(h, np.nan) for h in HEAD})
        upd = None
        if k < K - 1:                                  # the end-of-period update
            W = O.loss_weights(dep, a.variant, recs, e, ft["fa_weight"])
            model, info = O.finetune(model, dep, W, e, ft, dev, seed=1000 + k, anchor=anchor)
            del W
            if info["accepted"]:
                ver += 1
                torch.save(model.state_dict(), f"{out}/models/v{ver}.pt")
            upd = dict(period=k + 1, at=str(dep.ts[e - 1])[:19], version=f"v{ver}",
                       **{kk: (round(v, 7) if isinstance(v, float) else v) for kk, v in info.items() if kk != "trace"},
                       trace=" ".join(f"{s_}:{r:.5f}/{o:.5f}" for s_, r, o in info["trace"]))
        # ---- save state (resumable) and log ----
        np.save(f"{out}/stream.npy", err[dep.d0:])
        np.savez(f"{out}/alarms_state.npz", alarms=alarms, bits=bits)
        json.dump(sorted(recs.values(), key=lambda r: r["start"]), open(f"{out}/alarms.json", "w"), indent=0)
        for fname, r in (("periods.csv", row), ("updates.csv", upd)):
            if r is None:
                continue
            new_f = not os.path.exists(f"{out}/{fname}")
            with open(f"{out}/{fname}", "a", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(r))
                if new_f:
                    w.writeheader()
                w.writerow(r)
        json.dump(dict(k=k + 1, version=ver, variant=a.variant, ft=ft), open(st_f + ".tmp", "w"))
        os.replace(st_f + ".tmp", st_f)
        dt = time.time() - tk
        done = k + 1 - k0
        eta = (time.time() - t_run) / done * (last - k - 1) / 3600
        json.dump(dict(deploy=a.deploy, name=name, period=k + 1, of=K, eta_h=eta, sec_per_period=dt,
                       t=time.time(), cum_F05=row["cum_F05"], cum_F05_frozen=row["cum_F05_frozen"]),
                  open(f"{out}/progress.json", "w"))
        u = "" if upd is None else (f" | update: {'KEPT -> ' + upd['version'] if upd['accepted'] else 'rejected'}"
                                    f" (held-out {upd['val_recent_before']:.5f}->{upd['val_recent_after']:.5f},"
                                    f" step {upd['kept_step']}, {upd['secs']:.0f}s)")
        log(f"P{k + 1:02d}/{K} {row['start']}..{row['end']} {row['model']}: alarms {len(new)} "
            f"(anom {vc['anomaly']} rare {vc['rare_event']} false {vc['false_alarm']} cmd {vc['commanded']} "
            f"gap {vc['comm_gap']}) | events {row['caught']}/{row['events']} (frozen {row['caught_frozen']}) | "
            f"cum F0.5 {row['cum_F05']:.3f} vs frozen {row['cum_F05_frozen']:.3f} "
            f"[{row['cum_events']} ev]{u} | {dt:.0f}s (err {t_err:.0f}, detect {t_det:.0f}) ETA {eta:.1f}h")
    if last < K:
        log(f"stopped after period {last}/{K} (--periods): scoring the months done so far")
        if last - k0 > 0 and last >= 6:
            finish(dep, out, alarms, bits, frozen, err, recs, log, a.workers, upto=int(B[last]))
        return
    finish(dep, out, alarms, bits, frozen, err, recs, log, a.workers)


def finish(dep, out, alarms, bits, frozen, err, recs, log, workers, upto=None):
    """Final scores over the deployment rows done: [d0, upto) (all of it unless stopped early)."""
    t0 = time.time()
    full = upto is None
    upto = dep.d1 if full else upto
    n = upto - dep.d0
    res = dict(deploy=dep.name, upto=str(dep.ts[upto - 1])[:10], complete=full,
               online=O.score_full(dep, alarms, dep.d0, upto), frozen=O.score_full(dep, frozen, dep.d0, upto))
    # one pass of the detector stack over the final stream must give the live alarms (causal)
    X1, _ = O.detect(dep, err, dep.d0, upto, workers=workers)
    res["live_vs_onepass_rows_differ"] = int((X1 != alarms[:n]).any(1).sum())
    years = sorted({str(t)[:4] for t in dep.ts[dep.d0:dep.d1:100_000]} | {str(dep.ts[dep.d1 - 1])[:4]})
    res["years"] = {}
    for y in years:
        a = int(np.searchsorted(dep.ts, np.datetime64(f"{y}-01-01")))
        b = int(np.searchsorted(dep.ts, np.datetime64(f"{int(y) + 1}-01-01")))
        a, b = max(a, dep.d0), min(b, upto)
        if b - a < 1000:
            continue
        res["years"][y] = {}
        for nm, M in (("online", alarms), ("frozen", frozen)):
            from core.score import Scorer, SEL
            S = Scorer(dep.mk, dep.ts[a:b])
            r = S.score(M[a - dep.d0:b - dep.d0], SEL, full=False) if S.n_events["sel"] else {}
            res["years"][y][nm] = dict(n_events=S.n_events["sel"], **{h: r.get(h, np.nan) for h in HEAD},
                                       alarm_rows=int(M[a - dep.d0:b - dep.d0].max(1).sum()))
    con, cfr = O.caught(dep, alarms, dep.d0, upto), O.caught(dep, frozen, dep.d0, upto)
    with open(f"{out}/events.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["event_id", "category", "start", "end", "caught_online", "delay_min_online",
                    "caught_frozen", "delay_min_frozen"])
        for eid in con:
            ev = dep.ev[eid]
            dl = lambda r: "" if r is None else round((dep.ts[r] - ev["start"]) / np.timedelta64(60, "s"), 1)  # noqa: E731
            w.writerow([eid, ev["cat"], str(ev["start"])[:19], str(ev["end"])[:19], con[eid] is not None,
                        dl(con[eid]), cfr[eid] is not None, dl(cfr[eid])])
    res["events"] = {c: dict(n=sum(dep.ev[i]["cat"] == c for i in con),
                             online=sum(dep.ev[i]["cat"] == c and con[i] is not None for i in con),
                             frozen=sum(dep.ev[i]["cat"] == c and cfr[i] is not None for i in con))
                     for c in ("Anomaly", "Rare Event")}
    vs = [r["verdict"] for r in recs.values()]
    res["verdicts"] = {v: vs.count(v) for v in sorted(set(vs))}
    json.dump(res, open(f"{out}/result.json", "w"), indent=1, default=float)
    np.savez_compressed(f"{out}/alarms.npz", alarms=alarms, bits=bits)
    if full and os.path.exists(f"{out}/alarms_state.npz"):      # kept after a partial run (resumable)
        os.remove(f"{out}/alarms_state.npz")
    log(f"FINAL online : {fmt(res['online']['headline'])}")
    log(f"FINAL frozen : {fmt(res['frozen']['headline'])}")
    log(f"anomaly-only online {res['online']['anom'].get('global_EW_F_0.50', np.nan):.4f} vs frozen "
        f"{res['frozen']['anom'].get('global_EW_F_0.50', np.nan):.4f} | events {res['events']} | "
        f"verdicts {res['verdicts']} | live vs one-pass: {res['live_vs_onepass_rows_differ']} rows differ "
        f"({time.time() - t0:.0f}s)")


def report(a):
    import glob
    rows = []
    for f in sorted(glob.glob(f"{O.OUTO}/*/*/result.json")):
        r = json.load(open(f))
        dep, name = f.split("/")[-3], f.split("/")[-2]
        for nm in ("online", "frozen"):
            h = r[nm]["headline"]
            rows.append((dep, name if nm == "online" else "(frozen)", h.get("global_EW_F_0.50"),
                         h.get("global_EW_precision"), h.get("global_EW_recall"), h.get("chan_channel_F0.50"),
                         h.get("global_alarming_precision"), h.get("adtqc_Total"), h.get("global_AFF_F_0.50"),
                         r[nm]["anom"].get("global_EW_F_0.50"), r[nm]["alarm_time"]))
    seen, md = set(), ["| deploy | run | EW F0.5 | P | R | chan F0.5 | alarm P | ADTQC | aff F0.5 | anom F0.5 | alarm time |",
                       "|" + "---|" * 11]
    for r in rows:
        if r[1] == "(frozen)" and (r[0], r[1]) in seen:
            continue
        seen.add((r[0], r[1]))
        md.append("| " + " | ".join(str(x) if not isinstance(x, float) else f"{x:.4f}" for x in r) + " |")
    # rehearsal: folds A + B pooled (the selection rule of the detector search)
    from core.score import Scorer, SEL
    names = {os.path.basename(os.path.dirname(f)) for f in glob.glob(f"{O.OUTO}/foldA/*/result.json")} & \
            {os.path.basename(os.path.dirname(f)) for f in glob.glob(f"{O.OUTO}/foldB/*/result.json")}
    if names:
        dA, dB = O.Deployment("foldA"), O.Deployment("foldB")
        assert dA.d1 == dB.d0
        S = Scorer(O.MK, dB.ts[dA.d0:dB.d1])
        md += ["", "Rehearsal (folds A + B pooled, training years only):", "",
               "| run | EW F0.5 | P | R |", "|---|---|---|---|"]
        fz = np.vstack([np.load(base_paths("foldA")[1])["alarms"], np.load(base_paths("foldB")[1])["alarms"]])
        r = S.score(fz, SEL, full=False)
        md.append(f"| (frozen) | " + " | ".join(f"{r[h]:.4f}" for h in HEAD) + " |")
        for nm in sorted(names):
            x = np.vstack([np.load(f"{O.OUTO}/foldA/{nm}/alarms.npz")["alarms"],
                           np.load(f"{O.OUTO}/foldB/{nm}/alarms.npz")["alarms"]])
            r = S.score(x, SEL, full=False)
            md.append(f"| {nm} | " + " | ".join(f"{r[h]:.4f}" for h in HEAD) + " |")
    open(f"{O.OUTO}/SUMMARY.md", "w").write("\n".join(md) + "\n")
    print("\n".join(md))


def best(a):
    """Choose the fine-tuning setting on the rehearsal (folds A + B pooled, training years only):
    highest pooled event-wise F0.5 among finished rehearsal runs of variant `alarm`; ties ->
    the default. Writes out_online/chosen.json with the --set string for the test runs."""
    import glob
    from core.score import Scorer, SEL
    folds = [f for f in ("foldA", "foldB") if glob.glob(f"{O.OUTO}/{f}/alarm*/alarms.npz")]
    deps = [O.Deployment(f) for f in folds]
    S = Scorer(O.MK, deps[-1].ts[deps[0].d0:deps[-1].d1])          # folds are contiguous (A ends where B starts)
    fz = np.vstack([np.load(base_paths(f)[1])["alarms"] for f in folds])
    res = {"(frozen)": S.score(fz, SEL, full=False)}
    print(f"rehearsal folds: {folds}")
    for d in sorted(glob.glob(f"{O.OUTO}/{folds[0]}/alarm*")):
        nm = os.path.basename(d)
        if all(os.path.exists(f"{O.OUTO}/{f}/{nm}/alarms.npz") for f in folds):
            x = np.vstack([np.load(f"{O.OUTO}/{f}/{nm}/alarms.npz")["alarms"] for f in folds])
            res[nm] = S.score(x, SEL, full=False)
    for nm, r in res.items():
        print(f"  {nm:40s} pooled EW F0.5 {r['global_EW_F_0.50']:.4f}  P {r['global_EW_precision']:.4f}  R {r['global_EW_recall']:.4f}")
    runs = {k: v for k, v in res.items() if k != "(frozen)"}
    pick = max(runs, key=lambda k: (round(runs[k]["global_EW_F_0.50"], 4), k == "alarm")) if runs else "alarm"
    st = pick.split("__", 1)[1].replace("__", ",") if "__" in pick else ""
    json.dump(dict(pick=pick, set=st, rehearsal=res), open(f"{O.OUTO}/chosen.json", "w"), indent=1, default=float)
    print(f"chosen: {pick}  (--set '{st}')")


def status(a):
    import glob
    for f in sorted(glob.glob(f"{O.OUTO}/*/*/progress.json")):
        p = json.load(open(f))
        age = (time.time() - p["t"]) / 60
        print(f"{p['deploy']:6s} {p['name']:40s} period {p['period']}/{p['of']}  cum F0.5 {p['cum_F05']:.3f} "
              f"(frozen {p['cum_F05_frozen']:.3f})  {p['sec_per_period']:.0f}s/period  ETA {p['eta_h']:.1f}h  "
              f"(updated {age:.0f} min ago)")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("prepare")
    p.add_argument("--deploys", default=",".join(DEPLOYS))
    p.add_argument("--workers", type=int, default=3)
    r = sp.add_parser("run")
    r.add_argument("--deploy", required=True, choices=DEPLOYS)
    r.add_argument("--variant", required=True, choices=("nofb", "alarm", "full"))
    r.add_argument("--set", default="")
    r.add_argument("--name", default="")
    r.add_argument("--periods", type=int, default=0, help="stop after this many periods (smoke test)")
    r.add_argument("--workers", type=int, default=3)
    sp.add_parser("report")
    sp.add_parser("status")
    sp.add_parser("best")
    for q in (p, r):
        q.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    if a.cmd in ("prepare", "run"):
        os.nice(10)
        torch.set_num_threads(a.threads)
    {"prepare": prepare, "run": run, "report": report, "status": status, "best": best}[a.cmd](a)


if __name__ == "__main__":
    main()
