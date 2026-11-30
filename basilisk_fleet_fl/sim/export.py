"""Basilisk records -> ESA-ADB-format CSV (channels, telecommands, labels, 30 s resampled train/test).

Channel values are Basilisk module outputs (unit conversion only). Telemetry packaging, as on board:
each channel is sampled at its native rate with a random phase, 0.2 % of samples dropped, and values
quantised to the telemetry resolution. Labels: a channel is anomalous where the faulty run differs
from the fault-free twin (same noise) by more than LABEL_K x the channel's noise; segments < 10 min
apart are merged. Rare events are labelled on the channels the operation drives.
"""
import json
import os

import numpy as np
import pandas as pd

import config as C
from bsk_sat import load_rec

RPM = 60 / (2 * np.pi)
CH = {c[0]: dict(desc=c[1], unit=c[2], subsystem=c[3], target=c[4], rate=c[5], q=c[6]) for c in C.CHANNELS}
TARGETS = [n for n in C.CH_NAMES if CH[n]["target"]]
AOCS_MOVE = ["rw1_speed", "rw1_current", "rw_power", "gyro_x", "att_err", "sa_power"]
RARE_MAP = {"gyro_calibration": AOCS_MOVE, "inertial_calibration": AOCS_MOVE, "safe_mode_drill": AOCS_MOVE,
            "nav_reset": ["att_err"]}
GAP = 600.0


def channels(r, tl):
    """Engineering values from the recorded Basilisk messages (10 s)."""
    s = np.linalg.norm(r["sigma_BR"].astype(np.float64), axis=1)
    out = dict(rw1_speed=r["Omega"][:, 0] * RPM,
               rw1_current=r["u"][:, 0] / C.SC["rw_kt"],
               rw_power=-r["rwp"].sum(1),
               gyro_x=np.degrees(r["gyro"][:, 0]),
               att_err=np.degrees(4 * np.arctan(s)),
               mag_x=r["tam"][:, 0] * 1e9,
               sa_power=r["sa"].sum(1),
               bat_charge=100.0 * r["bat"] / np.maximum(r["cap"], 1.0),
               load_power=-(r["sinks"].sum(1) + r["rwp"].sum(1)),
               elec_temp=r["temp"])
    tm = np.array([0.0] + [m[0] for m in tl.modes])
    cm = np.array([0.0] + [m[1] for m in tl.modes])
    out["aocs_mode"] = cm[np.clip(np.searchsorted(tm, r["t"], "right") - 1, 0, len(cm) - 1)]
    out = {k: np.asarray(v, np.float64) for k, v in out.items()}
    out["bat_charge"][0] = out["bat_charge"][1]                     # first record precedes the first power update
    return out


def sample_idx(n_rec, name, seed, t0_idx):
    """Native-rate sample indices into the 10 s records: random phase, 0.2 % dropped."""
    rng = np.random.default_rng(seed * 1000 + C.CH_NAMES.index(name))
    k = int(CH[name]["rate"] // C.DT_REC)
    idx = np.arange(t0_idx + int(rng.integers(k)), n_rec, k)
    return idx[rng.random(len(idx)) > 0.002]


def noise_sigma(x):
    d = np.diff(x)
    return 1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2)


def segments(t, mask):
    idx = np.flatnonzero(mask)
    if not len(idx):
        return []
    br = np.flatnonzero(np.diff(t[idx]) > GAP)
    return [(float(t[a]), float(t[b])) for a, b in zip(np.r_[idx[0], idx[br + 1]], np.r_[idx[br], idx[-1]])]


def iso(t):
    return np.datetime_as_string(np.datetime64(C.EPOCH) + (np.asarray(t) * 1000).astype("timedelta64[ms]"), unit="ms") + "Z"


def make(tl, phys_dir, twin_dir, out_root, log=print):
    r, rw = load_rec(phys_dir), load_rec(twin_dir)
    n = min(len(r["t"]), len(rw["t"]))
    r, rw = {k: v[:n] for k, v in r.items()}, {k: v[:n] for k, v in rw.items()}
    t = r["t"]
    X, Xw = channels(r, tl), channels(rw, tl)
    t0_idx = int(np.searchsorted(t, tl.t_start))
    samp = {c: sample_idx(n, c, tl.seed, t0_idx) for c in C.CH_NAMES}
    thr = {}
    for c in TARGETS:
        xw = Xw[c][samp[c]]
        thr[c] = max(C.LABEL_K * noise_sigma(xw), C.LABEL_FRAC * float(np.subtract(*np.percentile(xw, [99.5, 0.5]))), 1.5 * CH[c]["q"])
    events = []
    for f in tl.faults:
        a, b = f["start"], f["end"] + C.SETTLE_H * 3600
        segs = {}
        for c in TARGETS:
            i = samp[c]
            ti = t[i]
            m = (ti >= a) & (ti <= b) & (np.abs(X[c][i] - Xw[c][i]) > thr[c])
            s = segments(ti, m)
            if s:
                segs[c] = s
        events.append(dict(f, category="Anomaly", segs=segs))
    for rr in tl.rare:
        if rr["start"] < tl.t_start:
            continue
        segs = {}
        for c in RARE_MAP[rr["cls"]]:
            i = samp[c]
            j0, j1 = np.searchsorted(t[i], [rr["start"], rr["end"]])
            if j1 > j0:
                segs[c] = [(float(t[i][j0]), float(t[i][j1 - 1]))]
        events.append(dict(rr, category="Rare Event", family="R", code=rr["key"], segs=segs))
    events = sorted(events, key=lambda e: e["start"])
    for k, e in enumerate(events):
        e["id"] = f"id_{k + 1}"
    write(tl, t, X, samp, events, thr, out_root)
    log(f"{tl.name}: {sum(1 for e in events if e['category'] == 'Anomaly' and e['segs'])} visible anomalies, "
        f"{sum(1 for e in events if e['category'] == 'Rare Event')} rare events")
    return events


def write(tl, t, X, samp, events, thr, out_root):
    d = f"{out_root}/{tl.name}"
    for sub in ("channels", "telecommands", "truth"):
        os.makedirs(f"{d}/{sub}", exist_ok=True)
    pd.DataFrame([dict(Channel=C.CH_ID[c], Name=c, Description=CH[c]["desc"], Subsystem=C.SUBSYS_ID[CH[c]["subsystem"]],
                       SubsystemName=CH[c]["subsystem"], **{"Physical Unit": CH[c]["unit"]},
                       Target="YES" if CH[c]["target"] else "NO", NativeRate_s=CH[c]["rate"]) for c in C.CH_NAMES]
                 ).to_csv(f"{d}/channels.csv", index=False)
    pd.DataFrame([dict(Telecommand=C.TC_ID[nm], Name=nm, Description=desc, Priority=3) for nm, desc in C.TELECOMMANDS]
                 ).to_csv(f"{d}/telecommands.csv", index=False)
    rng = np.random.default_rng(tl.seed + 555)
    vals = {}
    for c in C.CH_NAMES:
        i = samp[c]
        q = CH[c]["q"]
        v = np.round(X[c][i] / q) * q
        ts = t[i] + rng.uniform(-0.3, 0.3, len(i))
        vals[c] = (ts, v)
        dec = max(0, int(np.ceil(-np.log10(q)))) if q < 1 else 0
        pd.DataFrame({"timestamp": iso(ts), "value": v}).to_csv(f"{d}/channels/{C.CH_ID[c]}.csv", index=False, float_format=f"%.{dec}f")
    for nm in C.TC_NAMES:
        tt = np.array(sorted(x for x, cname in tl.tcs if cname == nm and x >= tl.t_start))
        pd.DataFrame({"timestamp": iso(tt), "value": np.ones(len(tt), int)}).to_csv(f"{d}/telecommands/{C.TC_ID[nm]}.csv", index=False)
    lab, typ, tru = [], [], []
    labelled = {c: np.zeros(len(vals[c][0]), bool) for c in TARGETS}
    for e in events:
        for c, ss in e["segs"].items():
            for a, b in ss:
                labelled[c] |= (vals[c][0] >= a - 1) & (vals[c][0] <= b + 1)
    nom = {c: (vals[c][1][~labelled[c]].min(), vals[c][1][~labelled[c]].max()) for c in TARGETS}
    for e in events:
        segs = e["segs"]
        vis = bool(segs)
        if vis:
            glob = False
            for c, ss in segs.items():
                for a, b in ss:
                    lab.append(dict(ID=e["id"], Channel=C.CH_ID[c], StartTime=iso(a - 1), EndTime=iso(b + 1)))
                    m = (vals[c][0] >= a - 1) & (vals[c][0] <= b + 1)
                    v = vals[c][1][m]
                    if len(v) and (v.min() < nom[c][0] or v.max() > nom[c][1]):
                        glob = True
            typ.append(dict(ID=e["id"], Class=e["cls"], Subclass=e.get("code", ""), Category=e["category"],
                            Dimensionality="Univariate" if len(segs) == 1 else "Multivariate",
                            Locality="Global" if glob else "Local",
                            Length="Point" if all(b - a <= 90 for ss in segs.values() for a, b in ss) else "Subsequence"))
        first = min((a for ss in segs.values() for a, b in ss), default=np.nan)
        last = max((b for ss in segs.values() for a, b in ss), default=np.nan)
        tru.append(dict(ID=e["id"], Category=e["category"], Class=e["cls"], Code=e.get("code", ""),
                        FaultFamily=e.get("family", "R"), PhysicalStart=iso(e["start"]), PhysicalEnd=iso(e["end"]),
                        FirstVisible=iso(first) if vis else "", LastVisible=iso(last) if vis else "", Visible=vis,
                        NChannels=len(segs), Channels=" ".join(C.CH_ID[c] for c in segs),
                        Split="train" if e["start"] < C.SPLIT_DAY * 86400 else "test",
                        Params=json.dumps({k: e[k] for k in ("wheel", "mult", "frac", "axis", "amp", "max", "watts", "kind", "bias")
                                           if k in e})))
    pd.DataFrame(lab, columns=["ID", "Channel", "StartTime", "EndTime"]).to_csv(f"{d}/labels.csv", index=False)
    pd.DataFrame(typ, columns=["ID", "Class", "Subclass", "Category", "Dimensionality", "Locality", "Length"]).to_csv(
        f"{d}/anomaly_types.csv", index=False)
    pd.DataFrame(tru).to_csv(f"{d}/truth/events_truth.csv", index=False)
    pd.DataFrame([dict(timestamp=iso(a), mode=m) for a, m in tl.modes if a >= tl.t_start]).to_csv(f"{d}/truth/aocs_modes.csv", index=False)
    json.dump(dict(name=tl.name, seed=tl.seed, spec=tl.spec, label_thresholds=thr, start_day=tl.spec["start_day"],
                   split_day=C.SPLIT_DAY, val_days=C.VAL_DAYS), open(f"{d}/truth/satellite.json", "w"), indent=1)
    # 30 s grid, zero-order hold (ESA-ADB preprocessing), labels per channel
    g = np.arange(tl.t_start, tl.T, C.GRID)
    cols = {"timestamp": iso(g)}
    for c in C.CH_NAMES:
        ts, v = vals[c]
        cols[C.CH_ID[c]] = v[np.clip(np.searchsorted(ts, g, "right") - 1, 0, len(v) - 1)]
    for nm in C.TC_NAMES:
        tt = np.array(sorted(x for x, cname in tl.tcs if cname == nm and x >= tl.t_start))
        hit = np.zeros(len(g), np.int8)
        if len(tt):
            hit[np.clip(np.ceil((tt - tl.t_start) / C.GRID).astype(int), 0, len(g) - 1)] = 1
        cols[C.TC_ID[nm]] = hit
    for c in TARGETS:
        lg = np.zeros(len(g), np.int8)
        for e in events:
            for a, b in e["segs"].get(c, []):
                i0, i1 = np.searchsorted(g, [a - 1, b + 1 + C.GRID])
                lg[i0:i1] = 1 if e["category"] == "Anomaly" else np.where(lg[i0:i1] == 1, 1, 2)
        cols[f"is_anomaly_{C.CH_ID[c]}"] = lg
    df = pd.DataFrame(cols)
    s = int((C.SPLIT_DAY * 86400 - tl.t_start) / C.GRID)
    df.iloc[:s].to_csv(f"{d}/resampled_30s_train.csv", index=False, float_format="%.6g")
    df.iloc[s:].to_csv(f"{d}/resampled_30s_test.csv", index=False, float_format="%.6g")
