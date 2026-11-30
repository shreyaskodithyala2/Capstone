"""Run the whole pipeline on whatever machine this is, using all of it.

  python run_all.py                      # both missions, seed 0
  python run_all.py --seeds 0,1,2        # 3 final seeds -> ensemble
  python run_all.py --smoke              # 2-minute-per-job plumbing test (laptop)
  python run_all.py --missions M2        # one mission

Job graph per mission (resumable: finished jobs are skipped on a re-run):

  prep (command-feature cache, CPU) --> train foldA  --\\
                                    --> train foldB  ----> select (CPU, all cores) --\\
                                    --> train final(s) ----------------------------> evaluate --> report

Scheduling: GPU jobs are spread over all GPUs (several per GPU: the model is small, so one
job cannot fill a modern GPU); fold models start first because selection waits on them;
selection / evaluation use every CPU core not reserved by a running training. Live progress
with ETAs every 30 s; per-job logs in out/logs/.
"""
import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from core.config import OUT, MISSIONS, TRAIN, SET, job_dir  # noqa: E402

PY = sys.executable
COST = {"M1": 1.0, "M2": 2.1}      # relative GPU time per training step (re-read from bench.json)
MEM = {   # host RAM (GB) per job, measured / estimated; the scheduler keeps the sum < 90 % of RAM
    "light": dict(train={"M1": 3, "M2": 4}, select={"M1": 12, "M2": 12}, evaluate={"M1": 12, "M2": 12}),
    "full": dict(train={"M1": 11, "M2": 8}, select={"M1": 70, "M2": 25}, evaluate={"M1": 30, "M2": 14}),
}


# ------------------------------------------------------------------ hardware
def cpu_count(override=0):
    """CPUs this container may use. Order: --cpus, NR_CPUS / RUNPOD_CPU_COUNT, cgroup quota,
    CPU affinity. (RunPod pods can report the host's CPUs to os.cpu_count.)"""
    if override:
        return override
    for v in ("NR_CPUS", "RUNPOD_CPU_COUNT"):
        if os.environ.get(v, "").isdigit():
            return int(os.environ[v])
    try:
        q, p = open("/sys/fs/cgroup/cpu.max").read().split()
        if q != "max":
            return max(int(int(q) / int(p)), 1)
    except Exception:
        pass
    try:
        q = int(open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read())
        p = int(open("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read())
        if q > 0:
            return max(q // p, 1)
    except Exception:
        pass
    try:
        return len(os.sched_getaffinity(0))
    except Exception:
        return os.cpu_count() or 4


def ram_gb(override=0):
    if override:
        return float(override)
    for v in ("NR_RAM_GB", "RUNPOD_MEM_GB"):
        try:
            return float(os.environ[v])
        except Exception:
            pass
    for f in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            v = open(f).read().strip()
            if v != "max" and int(v) < 2 ** 50:
                return int(v) / 2 ** 30
        except Exception:
            pass
    try:
        return int(open("/proc/meminfo").read().split()[1]) / 2 ** 20
    except Exception:
        pass
    try:
        return int(subprocess.check_output(["sysctl", "-n", "hw.memsize"])) / 2 ** 30
    except Exception:
        return 16.0


def gpus():
    """[(index, name, memory GB)] -- CUDA GPUs, or one pseudo-GPU for Apple MPS, or []."""
    code = ("import torch,json;"
            "print(json.dumps([(i,torch.cuda.get_device_name(i),torch.cuda.get_device_properties(i).total_memory/2**30)"
            " for i in range(torch.cuda.device_count())] if torch.cuda.is_available() else"
            " ([(0,'Apple MPS',0)] if torch.backends.mps.is_available() else [])))")
    try:
        return json.loads(subprocess.check_output([PY, "-c", code], text=True).strip().splitlines()[-1])
    except Exception:
        return []


def write_manifest(a, hw, extra=None):
    """out/manifest.json: what ran, where, with which code and software (for the write-up)."""
    import hashlib
    import platform
    f = f"{OUT}/manifest.json"
    m = json.load(open(f)) if os.path.exists(f) else {}
    if extra:
        m.update(extra)
        json.dump(m, open(f, "w"), indent=1)
        return
    code = {}
    for d, _, fs in os.walk(ROOT):
        if any(x in d for x in ("/data", "/out", "/vendor", "_other_session", "__pycache__")):
            continue
        for x in fs:
            if x.endswith((".py", ".sh")) and not x.startswith("._"):
                q = os.path.join(d, x)
                code[os.path.relpath(q, ROOT)] = hashlib.sha256(open(q, "rb").read()).hexdigest()[:16]
    vers = subprocess.run([PY, "-c", "import sys,torch,numpy,pandas,scipy,sklearn;print(sys.version.split()[0],"
                           "torch.__version__,torch.version.cuda,numpy.__version__,pandas.__version__,"
                           "scipy.__version__,sklearn.__version__)"], capture_output=True, text=True).stdout.split()
    smi = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.strip() \
        if shutil.which("nvidia-smi") else ""
    freeze = subprocess.run([PY, "-m", "pip", "freeze"], capture_output=True, text=True).stdout.splitlines()
    from core.config import MODEL
    m.update(started=time.strftime("%Y-%m-%d %H:%M:%S"), argv=sys.argv, hardware=hw, host=platform.node(),
             platform=platform.platform(), gpus=smi,
             versions=dict(zip(["python", "torch", "cuda", "numpy", "pandas", "scipy", "sklearn"], vers)),
             model=MODEL, train=TRAIN, missions={k: dict(chs=v["chs"], folds=v["folds"]) for k, v in MISSIONS.items()},
             code_sha256=code, pip_freeze=freeze)
    json.dump(m, open(f, "w"), indent=1)


def gpu_log():
    if not shutil.which("nvidia-smi"):
        return
    q = subprocess.run(["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used,memory.total,power.draw",
                        "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip()
    f = f"{OUT}/logs/gpu.csv"
    new = not os.path.exists(f)
    with open(f, "a") as fh:
        if new:
            fh.write("time,gpu,util_pct,mem_used_mib,mem_total_mib,power_w\n")
        for line in q.splitlines():
            fh.write(time.strftime("%H:%M:%S") + "," + line.replace(" ", "") + "\n")


# ------------------------------------------------------------------ jobs
class Job:
    def __init__(self, name, cmd, done, deps=(), gpu=False, cpu=1, mem=2.0, prio=0, env=None, cost=1.0):
        self.cost = cost
        self.name, self.cmd, self.done_file, self.deps = name, cmd, done, list(deps)
        self.gpu, self.cpu, self.mem, self.prio, self.env = gpu, cpu, mem, prio, env or {}
        self.proc = self.t0 = self.t1 = self.dev = None
        self.state = "done" if all(os.path.exists(p) for p in done) else "wait"

    @property
    def log(self):
        return f"{OUT}/logs/{self.name}.log"


def build_jobs(a, cache):
    jobs = []
    seeds = [int(s) for s in a.seeds.split(",")]
    sm = ["--smoke"] if a.smoke else []
    for mk in a.missions.split(","):
        pm = TRAIN["tc_min_priority"]
        prep, prep_test = [], []
        if cache:
            for sp in ("train", "test"):
                jobs.append(Job(f"{mk}.cache_{sp}", [PY, "-m", "core.features", "--mission", mk, "--split", sp,
                                                     "--workers", "{workers}"],
                                [f"{OUT}/cache/{mk}_{sp}_cmd_p{pm}.npy"], cpu=-1, mem=4, prio=-1))
            prep, prep_test = [f"{mk}.cache_train"], [f"{mk}.cache_test"]
        tr = []
        w = COST[mk]
        for i, (job, seed) in enumerate([("foldA", 0), ("foldB", 0)] + [("final", s) for s in seeds]):
            n = f"{mk}.{job}.s{seed}"
            # fold models gate selection, so they start first; heavier missions first
            jobs.append(Job(n, [PY, "-m", "core.train", "--mission", mk, "--job", job, "--seed", str(seed),
                                "--threads", str(a.train_threads)] + sm,
                            [f"{job_dir(mk, job, seed)}/meta.json"],
                            deps=prep + (prep_test if job == "final" else []), gpu=True,
                            cpu=a.train_threads, mem=MEM[SET]["train"][mk],
                            prio=(1 if job.startswith("fold") else 5) - w / 10, cost=w))
            tr.append(n)
        jobs.append(Job(f"{mk}.select", [PY, "-m", "core.select", "--mission", mk, "--workers", "{workers}"] + sm,
                        [f"{OUT}/{mk}/frozen.json"], deps=tr[:2], cpu=-1, mem=MEM[SET]["select"][mk], prio=10))
        jobs.append(Job(f"{mk}.evaluate", [PY, "-m", "core.evaluate", "--mission", mk, "--seeds", a.seeds,
                                           "--workers", "{workers}"],
                        [f"{OUT}/{mk}/result.json"], deps=[f"{mk}.select"] + tr[2:], cpu=-1,
                        mem=MEM[SET]["evaluate"][mk], prio=20))
    jobs.append(Job("report", [PY, "-m", "core.report"], [f"{OUT}/REPORT.md.done"],
                    deps=[j.name for j in jobs if j.name.endswith(".evaluate")], prio=30))
    return jobs


def progress_line(j):
    parts = j.name.split(".")
    if len(parts) == 3 and parts[1] in ("foldA", "foldB", "final"):
        mk, job, s = parts
        p = f"{job_dir(mk, job, s[1:])}/progress.json"
        try:
            g = json.load(open(p))
            if g["phase"] == "train":
                eta = (g["epochs"] - g["epoch"]) * g.get("sec_per_epoch", 0) / 60
                spe = g.get("sec_per_epoch", 0)
                return f"epoch {g['epoch']}/{g['epochs']} ({spe:.0f}s/ep, <= {eta:.0f} min left)"
            return g["phase"]
        except Exception:
            return "starting"
    try:
        lines = [x for x in open(j.log).read().splitlines() if x.strip()]
        return lines[-1].strip()[:90] if lines else "starting"
    except Exception:
        return "starting"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--missions", default="M1,M2")
    ap.add_argument("--seeds", default="0", help="final seeds; several -> ensemble")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--per-gpu", type=int, default=0, dest="per_gpu", help="0 = auto")
    ap.add_argument("--cpus", type=int, default=0, help="0 = auto (pass the pod's vCPU count)")
    ap.add_argument("--ram", type=float, default=0, help="GB, 0 = auto (pass the pod's RAM)")
    ap.add_argument("--train-threads", type=int, default=2, dest="train_threads")
    ap.add_argument("--cmd-cache", default="auto", choices=["auto", "yes", "no"], dest="cmd_cache")
    ap.add_argument("--fresh", action="store_true", help="delete out/ first")
    ap.add_argument("--dry-run", action="store_true", dest="dry_run", help="print the plan, run nothing")
    a = ap.parse_args()
    if a.fresh and os.path.exists(OUT):
        shutil.rmtree(OUT)
    os.makedirs(f"{OUT}/logs", exist_ok=True)
    if os.path.exists(f"{OUT}/REPORT.md.done"):            # the report is always re-rendered
        os.remove(f"{OUT}/REPORT.md.done")

    G, ncpu, ram = gpus(), cpu_count(a.cpus), ram_gb(a.ram)
    if (ncpu > 64 or ram > 400) and not (a.cpus and a.ram):
        print(f"WARNING: detected {ncpu} CPUs / {ram:.0f} GB -- probably the HOST machine, not this pod. "
              f"Re-run with the pod's numbers, e.g.  bash run.sh --cpus 32 --ram 188", flush=True)
    bench = json.load(open(f"{OUT}/bench.json")) if os.path.exists(f"{OUT}/bench.json") else {}
    if bench:
        base = min(b["step_ms"] for b in bench.values())
        COST.update({k: b["step_ms"] / base for k, b in bench.items()})
    free_disk = shutil.disk_usage(OUT).free / 2 ** 30
    cache = (a.cmd_cache == "yes") or (a.cmd_cache == "auto" and not a.smoke and ram >= 40 and free_disk >= 25)
    n_train = len(a.missions.split(",")) * (2 + len(a.seeds.split(",")))
    if a.per_gpu:
        per_gpu = a.per_gpu
    elif not G:
        per_gpu = 1
    elif G[0][1] == "Apple MPS":
        per_gpu = 2
    else:
        peak = max([b["peak_gb"] for b in bench.values()] or [4.0])      # measured by setup.sh
        per_gpu = max(1, min(math.ceil(n_train / len(G)), int(0.8 * min(g[2] for g in G) // (1.3 * peak)), 6))
    slots = {g[0]: per_gpu for g in G} or {None: 1}
    hw = (f"{len(G)} x {G[0][1]}" if G else "CPU only") + f", {ncpu} CPUs, {ram:.0f} GB RAM"
    print(f"channel set: {SET} | hardware: {hw} | {per_gpu} training job(s) per GPU | command-feature cache: "
          f"{'on' if cache else 'off'} | disk free {free_disk:.0f} GB", flush=True)

    jobs = build_jobs(a, cache)
    by = {j.name: j for j in jobs}
    if not a.dry_run:
        write_manifest(a, hw)
    if a.dry_run:
        for j in sorted(jobs, key=lambda j: (not j.gpu, j.prio)):
            print(f"  {j.name:<18} {'GPU' if j.gpu else 'CPU'} {j.state:<5} after {j.deps or '-'}")
        return
    T0, last = time.time(), 0
    timing = {}
    while True:
        # reap finished jobs
        for j in jobs:
            if j.state == "run" and j.proc.poll() is not None:
                j.t1 = time.time()
                rc = j.proc.returncode
                ok = rc == 0 and all(os.path.exists(p) for p in j.done_file)
                if j.name == "report" and rc == 0:
                    open(f"{OUT}/REPORT.md.done", "w").write("ok")
                    ok = True
                j.state = "done" if ok else "fail"
                timing[j.name] = (j.t1 - j.t0) / 60
                if j.gpu:
                    slots[j.dev] += 1
                tail = "" if ok else " | " + " | ".join(open(j.log).read().strip().splitlines()[-6:])
                print(f"[{(time.time() - T0) / 60:6.1f} min] {'DONE' if ok else 'FAILED'} {j.name} "
                      f"({timing[j.name]:.1f} min){tail}", flush=True)
        for j in jobs:                                      # failures cancel dependents
            if j.state == "wait" and any(by[d].state in ("fail", "skip") for d in j.deps):
                j.state = "skip"
                print(f"  skipped {j.name} (a dependency failed)", flush=True)
        running = [j for j in jobs if j.state == "run"]
        if not running and not any(j.state == "wait" for j in jobs):
            break
        # start ready jobs: GPU jobs first (critical path), then CPU jobs by priority
        cpu_used = sum(j.cpu for j in running)
        mem_used = sum(j.mem for j in running)
        ready = sorted([j for j in jobs if j.state == "wait" and all(by[d].state == "done" for d in j.deps)],
                       key=lambda j: (not j.gpu, j.prio))
        for j in ready:
            need_cpu = 2 if j.cpu == -1 else j.cpu
            if mem_used + j.mem > 0.9 * ram and running:
                continue
            if cpu_used + need_cpu > ncpu and running:
                continue
            env = dict(os.environ, PYTHONUNBUFFERED="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
            cmd = list(j.cmd)
            if j.gpu:
                free = [k for k in slots if slots[k] > 0]
                if not free:
                    continue
                dev = min(free, key=lambda k: sum(r.cost for r in running if r.gpu and r.dev == k))
                slots[dev] -= 1
                j.dev = dev
                if dev is not None and G and G[0][1] != "Apple MPS":
                    env["CUDA_VISIBLE_DEVICES"] = str(dev)
                env["OMP_NUM_THREADS"] = str(j.cpu)
            if j.cpu == -1:                                  # all free cores
                w = max(2, ncpu - cpu_used - 1)
                j.cpu = w
                cmd = [c.replace("{workers}", str(w)) for c in cmd]
            j.proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=open(j.log, "w"), stderr=subprocess.STDOUT)
            j.state, j.t0 = "run", time.time()
            running.append(j)
            cpu_used += j.cpu
            mem_used += j.mem
            print(f"[{(time.time() - T0) / 60:6.1f} min] start {j.name}"
                  + (f" on GPU {j.dev}" if j.gpu and j.dev is not None else "")
                  + (f" ({j.cpu} workers)" if "{workers}" in " ".join(j.cmd) else ""), flush=True)
        if time.time() - last >= 30:
            last = time.time()
            gpu_log()
            for j in jobs:
                if j.state == "run":
                    print(f"    {j.name:<18} {progress_line(j)}", flush=True)
        time.sleep(3)
    total = (time.time() - T0) / 60
    json.dump(dict(total_min=total, hardware=hw, jobs=timing), open(f"{OUT}/timing.json", "w"), indent=1)
    write_manifest(a, hw, dict(finished=time.strftime("%Y-%m-%d %H:%M:%S"), total_min=total,
                               job_states={j.name: j.state for j in jobs}, job_minutes=timing))
    if by["report"].state == "done":                       # re-render with the timing table
        subprocess.run([PY, "-m", "core.report"], cwd=ROOT, stdout=subprocess.DEVNULL)
    bad = [j.name for j in jobs if j.state in ("fail", "skip")]
    print(f"\nfinished in {total:.0f} min" + (f" -- FAILED: {bad}" if bad else " -- all jobs OK")
          + f"\nreport: {OUT}/REPORT.md", flush=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
