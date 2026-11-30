# new_runs — combined model, both missions, one command

Trains the **combined model** (64 filters, 8 TCN layers with an 8.5 h look-back, GELU,
dropout 0.1, GATv2 attention, STGLR one-way + dynamic graph, telecommands through their own
path with priority ≥ 2 commands, anomaly rows left out of the loss) on ESA-ADB Mission 1 and
Mission 2 (lightweight channels). The shared part of the model has identical shapes on both
missions, ready for federated learning. Each mission keeps its own embeddings, thresholds and
detection rule.

Detectors:
- ESA's sliding Telemanom (M1 only)
- past-only robust z (Detector B)
- silence
- Global STD-k
- **drift**
- two-tier thresholds
- onset refinement
- merging
- alarm typing (commanded vs uncommanded)

The detector setting is chosen on two periods the models never saw, and it must work on both.
The test split is evaluated **once**, at the end. The report compares against v1, the earlier
claimable result, fixed out-of-limit checks, and ESA's best published numbers.

## Files

| file | what it does |
|---|---|
| `setup.sh` | one-time setup on the cloud machine + self-check + speed benchmark (~2 min) |
| `run.sh` | starts everything in the background; safe to re-run (finished jobs are skipped) |
| `status.sh` | progress, ETAs, GPU use |
| `pack_results.sh` | packs report + scores + logs + models into `results.tar.gz` for download |
| `run_all.py` | the scheduler: job graph, GPU/CPU placement, live ETAs, resume |
| `core/train.py` | trains one model, writes its forecast errors |
| `core/select.py` | chooses the detector setting on the two unseen folds (all CPU cores) |
| `core/evaluate.py` | the single test evaluation + fixed-limit baseline + which detector caught what |
| `core/report.py` | writes `out/REPORT.md` |
| `core/model.py`, `detect.py`, `period.py`, `features.py`, `score.py`, `esa.py`, `data.py`, `config.py`, `selfcheck.py` | the model, detectors, inputs, ESA scoring, data access, settings |
| `make_bundle.py` | (laptop only) builds `data/`, `vendor/`, `reference/` and `../new_runs_bundle.tar.gz` |
| `data/` `vendor/` `reference/` | lightweight data (bit-identical to the official CSVs), ESA's metric code, earlier results |

## On RunPod

1. **Deploy a pod.**
   - GPU: **2× L40S** (fastest) or 1× L40S.
   - Community Cloud, **On-Demand** (not Spot).
   - Template: **RunPod PyTorch** (CUDA 12.x).
   - **Volume disk ≥ 60 GB** mounted at `/workspace`; container disk 20 GB.
2. **Upload** `new_runs_bundle.tar.gz` (0.36 GB) to `/workspace`: Jupyter's upload button,
   or `runpodctl send new_runs_bundle.tar.gz` on the laptop and `runpodctl receive <code>` on
   the pod.
3. In the pod's terminal:
   ```bash
   cd /workspace && tar xzf new_runs_bundle.tar.gz && cd new_runs
   bash setup.sh        # checks everything, measures this GPU, prints the time per training job
   bash run.sh          # starts the run in the background and follows the log
   ```
   Close the tab whenever you like. To check progress later: `cd /workspace/new_runs && bash status.sh`.
4. When `status.sh` shows `finished ... all jobs OK`:
   ```bash
   bash pack_results.sh      # -> results.tar.gz, download it (Jupyter file browser / runpodctl send)
   ```
   `out/REPORT.md` has every table.
5. **Stop and delete the pod** so billing ends.

Options: `bash run.sh --seeds 0,1,2` trains 3 final seeds and averages their errors (an
ensemble); `bash run.sh --missions M1` runs one mission; `bash run.sh --dry-run` prints the plan.

## Locally (laptop)

```bash
conda activate timeeval
python make_bundle.py                      # data + bundle (already done)
python -m core.selfcheck                   # checks + benchmark on this machine
NR_OUT=$PWD/out_smoke python run_all.py --smoke   # every job, tiny training (~50 min on an M4)
```


## Full channel sets (M1 76 in / 58 scored, M2 100 in / 47 scored)

Two archives (built by `make_bundle_full.py`):
- `new_runs_full_data.tar.gz` (~0.7 GB): all channels, stored channel-major;
- `new_runs_full_code.tar.gz` (~0.1 MB): code, plus a `SET` file that switches every script
  to the full set. Outputs go to `out_full/`.

What changes on the full set (the lightweight runs are untouched):
- attention over each channel's top-10 neighbours only, identical to the full computation
  (verified) but ~10x less memory;
- a std floor of 1e-3 for near-constant channels (M1 8, M2 20);
- per-channel silence length (6 x the channel's normal gap);
- only Target=YES channels are scored;
- a parallel steepest-ascent search, with a cheap first phase.

```bash
cd /workspace
tar xzf new_runs_full_data.tar.gz && tar xzf new_runs_full_code.tar.gz && cd new_runs
bash setup.sh                          # checks + benchmark on the full set -> out_full/bench.json
bash run.sh --cpus 32 --ram 188        # use YOUR pod's vCPU / RAM from the RunPod page
bash status.sh                         # progress
bash pack_results.sh                   # -> results.tar.gz (from out_full/)
```
