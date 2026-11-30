"""Replay the generated fleet dataset in Vizard.

Nothing is re-simulated: every frame uses the attitude (sigma_BN), body rates and reaction-wheel
speeds/torques that Basilisk recorded while generating the dataset (data/work/fleet_k/SAT_j/phys),
and the same orbit and Sun geometry the generator used. Telecommands, rare events and faults are
read from the exported dataset (telecommands/*.csv, truth/events_truth.csv) and shown as Vizard
event pop-ups at the moment they happen.

  # whole-year replay file for one fleet (open later in Vizard: File > Open, or -loadFile)
  python replay_viz.py --fleet 1 --start-day 0 --days 365 --step 60 --out viz_fleet1.bin
  # live clip with an instrument camera on SAT_1 that saves rendered images
  python replay_viz.py --fleet 1 --sats SAT_1 --start-day 200.4 --days 0.1 --step 10 --live \
      --cam SAT_1 --img-dir shots --img-every 60
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "sim"))
import config as C  # noqa: E402
import envmodels as E  # noqa: E402
from timeline import Orbit  # noqa: E402

from Basilisk.architecture import messaging  # noqa: E402
from Basilisk.simulation import vizInterface  # noqa: E402
from Basilisk.utilities import RigidBodyKinematics as rbk  # noqa: E402
from Basilisk.utilities import SimulationBaseClass, macros, vizSupport  # noqa: E402

DAY = 86400.0
T0U = pd.Timestamp(C.EPOCH, tz="UTC").timestamp()
COLORS = {"SAT_1": [255, 170, 40, 255], "SAT_2": [70, 200, 255, 255], "SAT_3": [140, 255, 120, 255]}


class Named(tuple):
    """(name, SCStatesMsg) pair that vizSupport accepts as a spacecraft entry."""
    @property
    def ModelTag(self):
        return self[0]


class RWSet:
    def __init__(self, n):
        self.rwOutMsgs = [messaging.RWConfigLogMsg() for _ in range(n)]


def load_window(d, t0, t1):
    """Recorded Basilisk states between t0 and t1 [s from EPOCH], from the rec_*.npz parts."""
    parts = sorted(f for f in os.listdir(d) if f.startswith("rec_"))
    keep = ("t", "sigma_BN", "omega", "Omega", "u")
    out = {k: [] for k in keep}
    for p in parts:
        z = np.load(f"{d}/{p}")
        t = z["t"]
        if t[-1] < t0 or t[0] > t1:
            continue
        m = (t >= t0 - 20) & (t <= t1 + 20)
        for k in keep:
            out[k].append(z[k][m])
    out = {k: np.concatenate(v) for k, v in out.items()}
    _, idx = np.unique(np.round(out["t"], 3), return_index=True)
    return {k: v[idx] for k, v in out.items()}


def events_for(fleet_dir, sat, t0, t1, show_tc):
    """(time [s from EPOCH], text) pop-ups: telecommands (optional), rare events and faults."""
    raw = f"{fleet_dir}/{sat}"
    ev = []
    if show_tc:
        names = pd.read_csv(f"{raw}/telecommands.csv").set_index("Telecommand")["Name"]
        for tcid, name in names.items():
            f = f"{raw}/telecommands/{tcid}.csv"
            if not os.path.exists(f):
                continue
            ts = pd.to_datetime(pd.read_csv(f)["timestamp"], utc=True).map(pd.Timestamp.timestamp) - T0U
            ev += [(t, f"{sat}  telecommand {name}") for t in ts if t0 <= t < t1]
    tru = pd.read_csv(f"{raw}/truth/events_truth.csv")
    for _, r in tru.iterrows():
        t = pd.Timestamp(r["PhysicalStart"]).timestamp() - T0U
        if t0 <= t < t1:
            kind = "FAULT" if r["Category"] == "Anomaly" else "rare event"
            ev.append((t, f"{sat}  {kind}: {r['Class']} ({r['Code']})"))
    return sorted(ev)


def rw_geometry():
    b, az = np.radians(C.SC["rw_beta_deg"]), np.radians(C.SC["rw_az_deg"])
    return [[np.cos(b) * np.cos(a), np.cos(b) * np.sin(a), np.sin(b)] for a in az]


def look_at_mrp(cam_pos_B):
    """MRP of a camera frame at cam_pos_B whose boresight (+z) looks at the body origin."""
    c3 = -np.asarray(cam_pos_B, float)
    c3 /= np.linalg.norm(c3)
    up = np.array([1.0, 0.0, 0.0]) if abs(c3[0]) < 0.9 else np.array([0.0, 0.0, 1.0])
    c1 = np.cross(up, c3)
    c1 /= np.linalg.norm(c1)
    c2 = np.cross(c3, c1)
    return list(rbk.C2MRP(np.array([c1, c2, c3])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fleet", type=int, default=1)
    ap.add_argument("--sats", default="SAT_1,SAT_2,SAT_3")
    ap.add_argument("--start-day", type=float, default=0.0)
    ap.add_argument("--days", type=float, default=1.0)
    ap.add_argument("--step", type=float, default=60.0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--tc", action="store_true", help="also pop up every telecommand")
    ap.add_argument("--cam", default=None)
    ap.add_argument("--cam-pos", default="9,-5,3")
    ap.add_argument("--fov", type=float, default=50.0)
    ap.add_argument("--img-dir", default=None)
    ap.add_argument("--img-every", type=float, default=60.0)
    ap.add_argument("--res", default="1600,1000")
    ap.add_argument("--target", default=None)
    ap.add_argument("--view", default="chase", choices=["chase", "fleet", "fixed"])
    ap.add_argument("--dist", type=float, default=10.0, help="chase: camera distance [m]; fleet: from Earth centre [km]")
    ap.add_argument("--sleep", type=float, default=0.0, help="live: wall-clock pause per frame [s]")
    ap.add_argument("--ambient", type=float, default=0.45)
    ap.add_argument("--rw-hud", action="store_true")
    ap.add_argument("--hud", action="store_true")
    a = ap.parse_args()

    sats = a.sats.split(",")
    fleet_dir = os.path.join(ROOT, "data", f"fleet_{a.fleet}")
    work = os.path.join(ROOT, "data", "work", f"fleet_{a.fleet}")
    t0, t1 = a.start_day * DAY, (a.start_day + a.days) * DAY
    recs = {s: load_window(f"{work}/{s}/phys", t0, t1) for s in sats}
    orbits = {s: Orbit(C.FLEET[s]["orbit"], T0U) for s in sats}
    evs = sorted(sum((events_for(fleet_dir, s, t0, t1, a.tc) for s in sats), []))
    print(f"{len(evs)} events in window", flush=True)

    sim = SimulationBaseClass.SimBaseClass()
    proc = sim.CreateNewProcess("p")
    proc.addTask(sim.CreateNewTask("viz", macros.sec2nano(a.step)))

    sc_msgs = {s: messaging.SCStatesMsg() for s in sats}
    rws = {s: RWSet(4) for s in sats}
    earth, sun = messaging.SpicePlanetStateMsg(), messaging.SpicePlanetStateMsg()
    viz = vizSupport.enableUnityVisualization(
        sim, "viz", [Named((s, sc_msgs[s])) for s in sats], rwEffectorList=[rws[s] for s in sats],
        saveFile=a.out, liveStream=a.live,
        trueOrbitColorList=[COLORS[s] for s in sats], oscOrbitColorList=[COLORS[s] for s in sats])
    infos = []
    for name, mu, rad in (("earth", E.MU, E.RE), ("sun", 1.32712440018e20, 6.957e8)):
        g = vizInterface.GravBodyInfo()
        g.bodyName, g.mu, g.radEquator, g.radiusRatio, g.modelDictionaryKey = name, mu, rad, 1.0, ""
        infos.append(g)
    viz.gravBodyInformation = vizInterface.GravBodyInfoVector(infos)
    viz.spiceInMsgs = messaging.SpicePlanetStateMsgInMsgsVector([earth.addSubscriber(), sun.addSubscriber()])
    ep = messaging.EpochMsgPayload()
    st = pd.Timestamp(C.EPOCH, tz="UTC") + pd.Timedelta(seconds=t0)
    ep.year, ep.month, ep.day, ep.hours, ep.minutes, ep.seconds = st.year, st.month, st.day, st.hour, st.minute, float(st.second)
    epoch_msg = messaging.EpochMsg().write(ep)
    viz.epochInMsg.subscribeTo(epoch_msg)

    s_ = viz.settings
    s_.orbitLinesOn = 1
    s_.trueTrajectoryLinesOn = 1
    s_.showSpacecraftLabels = 1
    s_.showLocationLabels = 1
    s_.showLocationCones = 1
    s_.showMissionTime = 1
    s_.spacecraftSizeMultiplier = 2.0
    s_.ambient = a.ambient
    s_.mainCameraTarget = a.target or ("earth" if len(sats) > 1 else sats[0])
    for st_name, (la, lo) in C.STATIONS.items():
        vizSupport.addLocation(viz, stationName=st_name, parentBodyName="earth",
                               r_GP_P=list(E.station_ecef(la, lo)), fieldOfView=np.radians(160.0),
                               color="yellow", range=2500e3)
    for s in sats:
        vizSupport.setActuatorGuiSetting(viz, spacecraftName=s, viewRWPanel=True, viewRWHUD=a.rw_hud)

    cam = None
    if a.cam:
        res = [int(x) for x in a.res.split(",")]
        pos = [float(x) for x in a.cam_pos.split(",")]
        cam = vizSupport.createCameraConfigMsg(viz, cameraID=0, fieldOfView=np.radians(a.fov), resolution=res,
                                               renderRate=a.img_every, cameraPos_B=pos, sigma_CB=look_at_mrp(pos),
                                               parentName=a.cam, showHUDElementsInImage=1 if a.hud else -1,
                                               updateCameraParameters=(a.view != "fixed"))

    gs = rw_geometry()
    sim.InitializeSimulation()
    if a.live:   # stream only once Vizard has opened its socket (it gives up if the first frame is late)
        import time
        logf = os.path.expanduser("~/Library/Logs/Vizard/Vizard/Player.log")
        t_start = time.time()
        print("waiting for Vizard to connect", flush=True)
        while True:
            if os.path.exists(logf) and os.path.getmtime(logf) > t_start and "Response socket connecting" in open(logf, errors="ignore").read():
                break
            time.sleep(0.2)
        time.sleep(0.5)
    n = int(round((t1 - t0) / a.step))
    ei = 0
    for k in range(n + 1):
        t = t0 + k * a.step
        tn = macros.sec2nano(k * a.step)
        tu = T0U + t
        g = float(E.gmst(tu))
        c, s = np.cos(g), np.sin(g)
        pe = messaging.SpicePlanetStateMsgPayload()
        pe.PlanetName, pe.computeOrient = "earth", 1
        pe.J20002Pfix = [[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]]
        earth.write(pe, tn)
        su, rau = E.sun_eci(tu)
        ps = messaging.SpicePlanetStateMsgPayload()
        ps.PlanetName = "sun"
        ps.PositionVector = list(su * rau * E.AU)
        sun.write(ps, tn)
        for sat in sats:
            R = recs[sat]
            i = min(np.searchsorted(R["t"], t), len(R["t"]) - 1)
            o = orbits[sat]
            r = o.r_P(tu)
            v = (o.r_P(tu + 0.5) - o.r_P(tu - 0.5))
            p = messaging.SCStatesMsgPayload()
            p.r_BN_N, p.r_CN_N, p.v_BN_N, p.v_CN_N = list(r), list(r), list(v), list(v)
            p.sigma_BN = [float(x) for x in R["sigma_BN"][i]]
            p.omega_BN_B = [float(x) for x in R["omega"][i]]
            sc_msgs[sat].write(p, tn)
            for j, m in enumerate(rws[sat].rwOutMsgs):
                q = messaging.RWConfigLogMsgPayload()
                q.gsHat_B, q.rWB_B = gs[j], [0.5 * gs[j][0], 0.5 * gs[j][1], 0.3]
                q.Omega, q.u_current = float(R["Omega"][i][j]), float(R["u"][i][j])
                q.u_max, q.Omega_max, q.Js = C.SC["rw_umax"], 6000 * 2 * np.pi / 60, 0.159
                m.write(q, tn)
        while ei < len(evs) and evs[ei][0] <= t:
            d = vizInterface.VizEventDialog()
            d.eventHandlerID = f"ev{ei}"
            d.displayString = evs[ei][1] + "   " + (pd.Timestamp(C.EPOCH, tz="UTC") + pd.Timedelta(seconds=evs[ei][0])).strftime("%Y-%m-%d %H:%M UTC")
            d.durationOfDisplay = 600.0
            d.useSimElapsedTimeForDuration = True
            d.hideOnSelection = True
            viz.vizEventDialogs.push_back(d)
            ei += 1
        if cam is not None and a.view != "fixed":
            R = recs[a.cam]
            i = min(np.searchsorted(R["t"], t), len(R["t"]) - 1)
            o = orbits[a.cam]
            r = o.r_P(tu)
            zen = r / np.linalg.norm(r)
            vel = o.r_P(tu + 0.5) - o.r_P(tu - 0.5)
            alg = vel / np.linalg.norm(vel)
            nrm = np.cross(zen, alg)
            if a.view == "chase":
                off_N = a.dist * (0.55 * zen - 0.70 * alg + 0.45 * nrm) / np.linalg.norm([0.55, 0.70, 0.45])
                up_N = zen
            else:  # fleet: far camera above the orbit planes, looking at the Earth centre
                view_dir = np.array([0.35, -0.55, 0.76])
                off_N = view_dir / np.linalg.norm(view_dir) * a.dist * 1e3 - r
                up_N = np.array([0.0, 0.0, 1.0])
            BN = rbk.MRP2C(np.asarray(R["sigma_BN"][i], float))
            pos_B = BN @ off_N
            look_B = BN @ ((-off_N) if a.view == "chase" else (-(off_N + r)))
            c3 = look_B / np.linalg.norm(look_B)
            upB = BN @ up_N
            c2 = -(upB - (upB @ c3) * c3)
            c2 /= np.linalg.norm(c2)
            c1 = np.cross(c2, c3)
            pl, msg = cam
            pl.cameraPos_B = list(pos_B)
            pl.sigma_CB = list(rbk.C2MRP(np.array([c1, c2, c3])))
            pl.updateCameraParameters = 1
            msg.write(pl, tn)
        sim.ConfigureStopTime(tn)
        sim.ExecuteSimulation()
        if a.live and a.sleep > 0:
            import time
            time.sleep(a.sleep)
        if k % 5000 == 0:
            print(f"frame {k}/{n}", flush=True)
    print("done", a.out or "", flush=True)


if __name__ == "__main__":
    main()
