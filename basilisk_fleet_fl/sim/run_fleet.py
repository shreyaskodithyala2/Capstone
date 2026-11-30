"""Generate one or more fleets: Basilisk faulty + twin run per satellite (parallel), then CSV export.

  conda activate bsk
  python run_fleet.py --fleets 1            # data/fleet_1
  python run_fleet.py --fleets 2,3 --workers 6

Freeze: the first call for a fleet draws fresh seeds and records them with the SHA-256 of every
sim/*.py in data/fleet_<k>/fleet.json; re-running with that file reproduces the fleet.
"""
import argparse
import glob
import hashlib
import json
import os
import secrets
import sys
import time
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import config as C  # noqa: E402


def code_hash():
    h = hashlib.sha256()
    for p in sorted(glob.glob(f"{HERE}/*.py")):
        h.update(open(p, "rb").read())
    return h.hexdigest()


def _init():
    os.environ["OMP_NUM_THREADS"] = "1"
    try:
        os.nice(10)
    except OSError:
        pass


def phys(args):
    _init()
    name, seed, twin, work = args
    from timeline import Timeline
    from bsk_sat import SatSim
    d = f"{work}/{name}/{'twin' if twin else 'phys'}"
    if os.path.exists(f"{d}/physlog.json"):
        return d
    tl = Timeline(name, C.FLEET[name], seed).build()
    lf = open(f"{work}/{name}_{'twin' if twin else 'phys'}.log", "a")
    meta = SatSim(tl, twin=twin).run(d, log=lambda s: (lf.write(time.strftime("%H:%M:%S ") + s + "\n"), lf.flush()))
    lf.write(f"done in {meta['wall_min']:.1f} min\n")
    return d


def product(args):
    _init()
    name, seed, work, out = args
    from timeline import Timeline
    import export
    tl = Timeline(name, C.FLEET[name], seed).build()
    ev = export.make(tl, f"{work}/{name}/phys", f"{work}/{name}/twin", out, log=lambda s: None)
    return name, sum(1 for e in ev if e["category"] == "Anomaly" and e["segs"]), sum(1 for e in ev if e["category"] == "Rare Event")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fleets", default="1")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    fleets = [int(x) for x in a.fleets.split(",")]
    jobs, plan = [], {}
    for k in fleets:
        out = f"{ROOT}/data/fleet_{k}"
        work = f"{ROOT}/data/work/fleet_{k}"
        os.makedirs(out, exist_ok=True)
        os.makedirs(work, exist_ok=True)
        fj = f"{out}/fleet.json"
        if os.path.exists(fj):
            seeds = json.load(open(fj))["seeds"]
        else:
            seeds = {s: secrets.randbelow(10 ** 8) for s in C.FLEET}
            json.dump(dict(created=time.strftime("%Y-%m-%d %H:%M:%S"), code_sha256=code_hash(), seeds=seeds,
                           satellites=C.FLEET, epoch=C.EPOCH, days=C.DAYS, split_day=C.SPLIT_DAY, val_days=C.VAL_DAYS,
                           dt_dyn=C.DT_DYN, grid_s=C.GRID), open(fj, "w"), indent=1)
        plan[k] = (seeds, work, out)
        for s, sd in seeds.items():
            for tw in (False, True):
                jobs.append((s, sd, tw, work))
    t0 = time.time()
    with ProcessPoolExecutor(a.workers, initializer=_init) as ex:
        for d in ex.map(phys, jobs):
            print(f"[{(time.time() - t0) / 60:5.1f} min] physics done: {d}", flush=True)
        pj = [(s, sd, work, out) for k, (seeds, work, out) in plan.items() for s, sd in seeds.items()]
        for name, na, nr in ex.map(product, pj):
            print(f"[{(time.time() - t0) / 60:5.1f} min] exported {name}: {na} visible anomalies, {nr} rare events", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
