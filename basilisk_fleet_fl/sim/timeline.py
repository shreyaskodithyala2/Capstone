"""Operations timeline for one satellite: telecommands, the Basilisk actions they trigger, rare events
and faults. Everything is drawn from the satellite's seed (reproducible). Times: s from EPOCH.

Every telecommand acts on the Basilisk run (guidance change, power sink switch, magnetorquer dump,
wheel set-point, navigation outage). Faults are parameter changes of Basilisk modules.
"""
import numpy as np
import pandas as pd

import config as C
import envmodels as E

DAY = 86400.0


class Orbit(E.Orbit):
    """Planning geometry for Basilisk's point-mass orbit (no J2 node drift)."""

    def __init__(self, spec, t0):
        super().__init__(spec, t0)
        self.raan_rate = 0.0


class Timeline:
    def __init__(self, name, spec, seed):
        self.name, self.spec, self.seed = name, spec, seed
        self.days = C.DAYS
        self.T = self.days * DAY
        self.t_start = spec["start_day"] * DAY
        self.rng = np.random.default_rng(seed)
        self.t0u = pd.Timestamp(C.EPOCH, tz="UTC").timestamp()
        self.orbit = Orbit(spec["orbit"], self.t0u)
        self.tcs, self.ev, self.modes, self.rare, self.faults, self.busy, self.payload = [], [], [], [], [], [], []

    # ------------------------------------------------------------ helpers
    def free(self, t0, t1, pad=300.0):
        return all(t1 + pad <= a or t0 - pad >= b for a, b in self.busy)

    def tc(self, t, name):
        self.tcs.append((float(t), name))

    def act(self, t, kind, **d):
        self.ev.append((float(t), kind, d))

    def mode(self, t, kind, code, **kw):
        self.act(t, "mode", type=kind, **kw)
        self.modes.append((float(t), code))

    def slew(self, t, a0, a1, code):
        """Minimum-jerk profiled slew, guidance updated every 10 s (agile EO bus)."""
        a0, a1 = np.asarray(a0, float), np.asarray(a1, float)
        dA = a1 - a0
        T = float(np.clip(120.0 + 3.0 * np.abs(dA).max(), 120.0, 240.0))
        self.modes.append((float(t), code))
        for tau in np.arange(0.0, T, 10.0) / T:
            s = 10 * tau ** 3 - 15 * tau ** 4 + 6 * tau ** 5
            ds = (30 * tau ** 2 - 60 * tau ** 3 + 30 * tau ** 4) / T
            self.act(t + tau * T, "mode", type="slew_pt", angles=tuple(a0 + dA * s), rates=tuple(dA * ds))
        self.act(t + T, "mode", type="nadir" if code == 0 else "offset", angles=tuple(a1))
        return T

    def role_at(self, t):
        return self.spec["role"] if t < C.SPLIT_DAY * DAY else self.spec["role_test"]

    # ------------------------------------------------------------ geometry
    def geometry(self):
        g = np.arange(0.0, self.T, 30.0)
        tu = self.t0u + g
        r = self.orbit.r_P(tu)
        s, rau = self.orbit.sun_P(tu)
        self.sunlit = E.shadow(r, s, rau) > 0.5
        passes = []
        for st, (la, lo) in C.STATIONS.items():
            el = E.elevation(self.orbit, tu, r, E.station_ecef(la, lo))
            d = np.diff(np.r_[0, (el > C.EL_MASK).astype(int), 0])
            for a, b in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
                if (b - a) * 30 >= 240:
                    passes.append((g[a], g[b - 1]))
        self.passes = sorted(passes)

    def sunlit_at(self, t):
        return bool(self.sunlit[min(int(t // 30), len(self.sunlit) - 1)])

    # ------------------------------------------------------------ rare (labelled) operations
    def rare_ops(self):
        rng, P, R = self.rng, self.orbit.period, C.RARE_RATE
        d0 = self.spec["start_day"]
        span_days = self.days - d0

        def slots(n):
            n = max(int(round(n * span_days / 365.0)), 1)
            return [(d0 + k * span_days / n, span_days / n) for k in range(n)]

        def place(m0, span, dur, pad=1800):
            for _ in range(80):
                t = np.floor((m0 + rng.uniform(0.1, 0.9) * span) * DAY / 60) * 60
                if t + dur < self.T - DAY and self.free(t, t + dur, pad):
                    return t
            return None
        for m0, span in slots(R["safe_drills"]):
            t = place(m0, span, 2 * P + 1800)
            if t is None:
                continue
            t1 = t + 2 * P
            self.tc(t, "SAFE_ENTER"); self.mode(t, "sunsafe", 4)
            self.tc(t1, "SAFE_EXIT"); self.mode(t1, "nadir", 0)
            self.busy.append((t - 600, t1 + 1800))
            self.rare.append(dict(cls="safe_mode_drill", key="SAFE", start=t, end=t1 + 1200))
        for m0, span in slots(R["gyro_cal"]):
            t = place(m0, span, 1500)
            if t is None:
                continue
            self.tc(t, "GYRO_CAL")
            for i, ang in enumerate([(0, 0, 20), (0, 0, -20), (0, 20, 0), (0, -20, 0), (20, 0, 0), (-20, 0, 0)]):
                self.mode(t + i * 210, "offset", 2, angles=ang)
            self.mode(t + 6 * 210, "nadir", 0)
            self.busy.append((t, t + 6 * 210 + 600))
            self.rare.append(dict(cls="gyro_calibration", key="GYRO_CAL", start=t, end=t + 6 * 210 + 600))
        for m0, span in slots(R["inertial_cal"]):
            t = place(m0, span, 2100)
            if t is None:
                continue
            self.tc(t, "INERTIAL_CAL"); self.mode(t, "inertial_hold", 3)
            self.mode(t + 1200, "nadir", 0)
            self.busy.append((t, t + 2100))
            self.rare.append(dict(cls="inertial_calibration", key="INERTIAL_CAL", start=t, end=t + 2100))
        for _ in range(int(round(span_days / 30.4 * R["nav_reset_per_month"]))):
            for _ in range(80):
                t = np.floor(rng.uniform(d0 + 2, self.days - 2) * DAY / 30) * 30
                if self.free(t, t + 180, 600):
                    break
            self.tc(t, "NAV_RESET"); self.act(t, "nav_out", dur=180.0)
            self.busy.append((t, t + 180))
            self.rare.append(dict(cls="nav_reset", key="NAV_RESET", start=t, end=t + 180 + 600))

    # ------------------------------------------------------------ routine (unlabelled) operations
    def routine(self):
        rng = self.rng
        d0 = self.spec["start_day"]
        for d in range(1, self.days):           # commanded momentum dumps ~03:00 and ~15:00
            for h in (3.0, 15.0):
                t = np.floor((d * DAY + (h + rng.uniform(-0.5, 0.5)) * 3600) / 60) * 60
                for _ in range(6):
                    if self.free(t, t + 1800, 120):
                        break
                    t += 3600
                else:
                    continue
                self.tc(t, "MTQ_DUMP"); self.act(t, "dump", dur=1800.0)
                self.busy.append((t, t + 1800))
        nb = max(int(round(C.RARE_RATE["wheel_bias_set"] * (self.days - d0) / 365.0)), 1)
        for k in range(nb):                              # wheel set-point changes: nominal, unlabelled
            t = np.floor((d0 + (k + rng.uniform(0.2, 0.8)) * (self.days - d0) / nb) * DAY / 60) * 60
            self.tc(t, "WHEEL_BIAS_SET"); self.act(t, "bias", rpm=float(rng.choice([1000.0, 1100.0, 1200.0, 1300.0, 1400.0])))
        for d in range(1, self.days):
            imaging = self.role_at(d * DAY) == "imaging"
            n = max(3, rng.poisson(5)) if imaging else int(rng.integers(2, 4))
            n_slew = n if imaging else int(rng.random() < 0.5)
            for i in range(n):
                for _ in range(40):
                    t = np.floor((d * DAY + rng.uniform(0, DAY - 3600)) / 30) * 30
                    hold = rng.uniform(360, 720) if (imaging or i < n_slew) else rng.uniform(900, 1800)
                    if self.sunlit_at(t) and self.free(t - 180, t + hold + 420, 600):
                        break
                else:
                    continue
                self.tc(t - 120, "PAYLOAD_ON")
                self.payload.append(dict(on=t - 120, off=t + hold + 60, slew=i < n_slew))
                if i < n_slew:
                    ang = (0.0, rng.uniform(-15, 15), rng.choice([-1, 1]) * rng.uniform(8, 30))
                    self.tc(t, "SLEW_TARGET"); self.slew(t, (0.0, 0.0, 0.0), ang, 1)
                    self.tc(t + hold, "POINT_NADIR"); self.slew(t + hold, ang, (0.0, 0.0, 0.0), 0)
                self.tc(t + hold + 60, "PAYLOAD_OFF")
                self.busy.append((t - 180, t + hold + 420))
        for a, b in self.passes:
            if b - a >= 240:
                self.tc(a + 30, "TX_ON"); self.act(a + 30, "sink", unit="tx", on=True)
                self.tc(b - 30, "TX_OFF"); self.act(b - 30, "sink", unit="tx", on=False)

    # ------------------------------------------------------------ faults
    def faults_sched(self):
        rng = self.rng
        prof = C.PROFILE_FAULTS[self.name]
        split, v0 = C.SPLIT_DAY * DAY, (C.SPLIT_DAY - C.VAL_DAYS) * DAY
        lo_tr = self.t_start + 3 * DAY
        rare_blocks = [(r["start"] - 900, r["end"] + 900) for r in self.rare]
        slews = np.array(sorted(t for t, n in self.tcs if n == "SLEW_TARGET"))
        placed = []
        for code, (n_tr, n_te) in prof.items():
            f = C.FAULTS[code]
            for part, n in (("train", n_tr), ("test", n_te)):
                for kk in range(n):
                    if part == "train":
                        lo, hi = (v0 + DAY, split - DAY) if kk == 0 else (lo_tr, v0 - DAY)
                    else:
                        w = (self.T - 3 * DAY - split - DAY) / n
                        lo = split + DAY + kk * w
                        hi = lo + w
                    for _ in range(400):
                        if code == "C3":
                            cand = [p for p in self.payload if lo < p["on"] < hi]
                            p = cand[rng.integers(len(cand))]
                            t0, t1 = p["on"], p["off"]
                        else:
                            d0_, d1_ = f["dur"]
                            dur = np.exp(rng.uniform(np.log(d0_), np.log(d1_))) * 3600
                            if code in ("A2", "B2"):     # visible only during slews: start just before one
                                s = slews[(slews > lo + 3600) & (slews < hi - dur)]
                                if not len(s):
                                    continue
                                t0 = np.floor((s[rng.integers(len(s))] - rng.uniform(600, 3600)) / 30) * 30
                            else:
                                t0 = np.floor(rng.uniform(lo, hi - dur) / 30) * 30
                            t1 = t0 + dur
                        if all(t1 + 12 * 3600 < q["start"] or t0 > q["end"] + 12 * 3600 for q in placed) and \
                                all(t1 + 600 < a or t0 > b + 600 for a, b in rare_blocks):
                            break
                    else:
                        raise RuntimeError(f"{self.name}: cannot place {code} {part}")
                    flt = dict(code=code, cls=f["cls"], family=f["family"], mode=f["mode"], start=float(t0),
                               end=float(t1), split=part)
                    self._params(flt)
                    placed.append(flt)
        self.faults = sorted(placed, key=lambda x: x["start"])
        for fl in self.faults:
            self._fault_events(fl)

    def _params(self, f):
        rng, c = self.rng, f["code"]
        if c in ("A1", "A2"):
            f["wheel"] = int(rng.integers(4))
        if c == "A1":
            f["mult"] = float(rng.uniform(2.5, 6.0))
        if c == "A2":
            f["frac"] = float(rng.uniform(0.10, 0.20))
        if c == "A3":
            f["axis"] = int(rng.integers(3))
        if c == "B1":
            f["axis"] = int(rng.integers(3))
            f["amp"] = float(rng.uniform(2e-4, 6e-4) * rng.choice([-1, 1]))       # rad/s
        if c == "B2":
            f["max"] = float(np.radians(rng.uniform(0.09, 0.12)))                 # rad/s
        if c == "C1":
            f["mult"] = float(1 - rng.uniform(0.12, 0.25))
        if c == "C2":
            f["watts"] = float(rng.uniform(30, 70))
        if c == "C4":
            f["kind"] = str(rng.choice(["bias", "stuck"]))
            f["bias"] = float(rng.uniform(1.5, 4.0) * rng.choice([-1, 1]))

    def _fault_events(self, f):
        c, a, b = f["code"], f["start"], f["end"]
        if c == "A1":
            self.act(a, "fric", wheel=f["wheel"], mult=f["mult"]); self.act(b, "fric", wheel=f["wheel"], mult=1.0)
        elif c == "A2":
            self.act(a, "umax", wheel=f["wheel"], frac=f["frac"]); self.act(b, "umax", wheel=f["wheel"], frac=1.0)
        elif c == "A3":
            self.act(a, "mtq", axis=f["axis"], ok=0.0); self.act(b, "mtq", axis=f["axis"], ok=1.0)
        elif c == "B1":
            self.act(a, "gyro_bias", axis=f["axis"], amp=f["amp"], t0=a, t1=b)
        elif c == "B2":
            self.act(a, "gyro_max", val=f["max"]); self.act(b, "gyro_max", val=None)
        elif c == "B3":
            self.act(a, "nav_out", dur=b - a)
        elif c == "C1":
            self.act(a, "panel", mult=f["mult"]); self.act(b, "panel", mult=1.0)
        elif c == "C2":
            self.act(a, "latch", watts=f["watts"]); self.act(b, "latch", watts=0.0)
        elif c == "C3":
            f["suppress"] = a                            # payload sink events of this window are dropped
        elif c == "C4":
            self.act(a, "temp", fk=f["kind"], bias=f["bias"]); self.act(b, "temp", fk="nominal", bias=0.0)

    def payload_events(self):
        sup = {f["suppress"] for f in self.faults if f["code"] == "C3"}
        for p in self.payload:
            if p["on"] in sup:
                p["no_effect"] = True
                continue
            self.act(p["on"], "sink", unit="payload", on=True); self.act(p["off"], "sink", unit="payload", on=False)

    # ------------------------------------------------------------ build
    def build(self):
        self.geometry()
        self.rare_ops()
        self.routine()
        self.faults_sched()
        self.payload_events()
        self.tcs.sort(); self.modes.sort(); self.rare.sort(key=lambda r: r["start"])
        self.ev.sort(key=lambda e: e[0])
        return self

    def events(self, twin):
        """Basilisk actions for the faulty run, or for the fault-free twin (no fault actions, every
        payload window effective)."""
        if not twin:
            return self.ev
        fk = {"fric", "umax", "mtq", "gyro_bias", "gyro_max", "panel", "latch", "temp"}
        b3 = {f["start"] for f in self.faults if f["code"] == "B3"}
        ev = [e for e in self.ev if e[1] not in fk and not (e[1] == "nav_out" and e[0] in b3)]
        for p in self.payload:
            if p.get("no_effect"):
                ev += [(p["on"], "sink", dict(unit="payload", on=True)), (p["off"], "sink", dict(unit="payload", on=False))]
        return sorted(ev, key=lambda e: e[0])
