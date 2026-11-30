# FL_Basilisk: Basilisk-only satellite fleet + federated learning

Everything for the Basilisk fleet experiment lives here. Nothing outside this folder was changed.

| Folder | What |
|---|---|
| `sim/` | Dataset generator. `config.py` (all settings), `timeline.py` (telecommands, faults), `bsk_sat.py` (Basilisk run), `export.py` (CSV + labels), `run_fleet.py` (one command), `checks.py` (dataset report) |
| `data/fleet_<k>/` | Generated datasets, plain CSV, ESA-ADB layout: `SAT_1..3/` with `channels/`, `telecommands/`, `labels.csv`, `anomaly_types.csv`, `resampled_30s_{train,test}.csv`, `truth/` |
| `data/work/` | Raw Basilisk records (faulty run + fault-free twin per satellite) |
| `train/` | Model + FL: `fedsim.py` (solo, solo + fine-tune, plain FL, FL + personalization, centralised), `baselines.py`, `summarize.py`, `core/` (GDN2 + ESA metric code) |
| `results/fleet_<k>/` | Models, forecast errors, `results_<arm>.json`, `baselines.json`; `results/summary.md` = final tables |

Run:
```
conda activate bsk;      python sim/run_fleet.py --fleets 1     # generate fleet 1
                         python sim/checks.py data/fleet_1      # dataset report
bash train/run_train.sh 1                                       # all arms + baselines
conda activate timeeval; python train/summarize.py results/fleet_1 results/fleet_2
```

Fleet: 3 satellites, one design. SAT_1 survey -> imaging in test (mission change), trains on sensor faults (F2);
SAT_2 imaging, trains on actuator faults (F1); SAT_3 newly launched (data from day 92), trains on power/thermal faults (F3).
Test half of every satellite has all three families. Split: days 0-116 weights, 116-137 early stopping,
137-182 detector settings, 182-364 test (scored once).
