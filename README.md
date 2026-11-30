# Federated Anomaly Detection for Satellite Fleets

## Overview
Satellites send back thousands of sensor readings, and operators need to know quickly when something
is going wrong. Today this is mostly done with fixed limit checks, which react late and miss faults that
stay within normal ranges.

This project builds an anomaly detection system for satellites and a way for a fleet of satellites to
improve it together:

- **Better data preparation.** We recover information about missing sensor data that standard
  preprocessing hides, and which turns out to signal many anomalies.
- **TGDN (Temporal Graph Deviation Network).** A model that learns how sensors normally behave together,
  forecasts each one, and raises a small number of precise alarms when readings drift from the forecast.
- **Federated learning across a satellite fleet.** Satellites of the same design train a shared model
  without ever exchanging raw telemetry. Since no public multi-satellite dataset exists, we simulate
  fleets in the Basilisk spacecraft simulator with realistic injected faults.

## Key results
- On the European Space Agency's anomaly detection benchmark (ESA-ADB), TGDN scores **0.866** (Mission 1)
  and **0.987** (Mission 2) event-wise F0.5, above every published method on the benchmark.
- On simulated fleets with only 30 days of data per satellite, federated learning raises detection
  F0.5 from **0.196 to 0.440** and cuts false alarms by about two-thirds.

## Repository
| Folder | Contents |
|---|---|
| `preprocessing/` | Data setup and our added features |
| `tgdn_model/` | The TGDN model, detectors, training and evaluation |
| `basilisk_fleet_fl/` | Satellite fleet simulation and federated learning experiments |

## Reproducing
1. Clone [ESA-ADB](https://github.com/kplabs-pl/ESA-ADB) and download the ESA Anomaly Dataset (link in its README).
2. `bash preprocessing/setup_env.sh <path to ESA-ADB>` and run the preprocessing scripts in `preprocessing/`.
3. Train and evaluate the model from `tgdn_model/` (`bash run.sh` on a GPU machine).
4. Generate fleets and run the federated experiments from `basilisk_fleet_fl/`.
