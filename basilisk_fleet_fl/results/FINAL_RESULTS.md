# Final results: Basilisk 3-satellite fleet, solo vs federated vs personalised

All telemetry is generated in Basilisk 2.12.2: 3 satellites, 10 channels plus the AOCS mode, 13 telecommands that change the dynamics, and 10 fault types injected inside Basilisk modules. Labels come from a fault-free twin run.

Each satellite trains on one fault family, and the test half contains all families. The test half (days 182-364) is scored once with ESA-ADB's event-wise F0.5. Detector settings are chosen on the validation window only.

Three fleets were generated independently with fresh seeds.

## Regimes (declared before any results)

- **Early mission (30 days):** each satellite keeps only the last 30 days of its own telemetry before validation. This is the main regime: it is the situation FL exists for.
- **Full history (116 days):** run on fleet 1 only, because the time budget did not allow more. It serves as the data-rich contrast.

## 1. Detection, early-mission regime (3 fleets, 9 satellites)

Values are the mean over fleets, with the range across fleets in brackets. Caught is out of 90 faults.

| Model | F0.5 anomalies, fleet settings | False alarms | Caught | F0.5 anomalies, own settings |
|---|---|---|---|---|
| Solo | 0.196 [0.100-0.366] | 911 | 17 | 0.293 |
| Solo + fine-tune | 0.222 [0.101-0.401] | 902 | 35 | 0.221 |
| **Plain FL** | **0.440 [0.349-0.486]** | 290 | 27 | 0.314 |
| FL + personalization | 0.323 [0.201-0.400] | 187 | 22 | **0.333** |
| Centralised (pooled data, fleet 1 only) | 0.412 | 6 | 7/30 | 0.275 |

**Baselines (no forecaster):**

| Baseline | F0.5 anomalies |
|---|---|
| Limit check | 0.313 [0.214-0.487] |
| GlobalSTD 3 sd | 0.006 |
| GlobalSTD 5 sd | 0.005 |
| iForest | 0.004 |

**Telemanom-ESA** (ESA-ADB's forecasting benchmark: same rows, same metric code):

| Variant | F0.5 anomalies | F0.5 all events | Caught | False alarms |
|---|---|---|---|---|
| Inputs = 10 target channels (3 fleets) | 0.012 [0.012-0.013] | 0.020 | 79/90 | 6353 |
| Inputs = all channels + telecommands (fleet 1 only) | 0.013 | 0.019 | 29/30 | 2276 |

Telemanom catches most faults but alarms on about 20 % of test time, so its precision is about 1 %. Giving it the telecommands does not change this.

Method: the network was ported from Keras to PyTorch with Keras' default initialisers and Adam settings. The data generator is copied line for line, and thresholding and pruning call ESA-ADB's own `errors.py`. Settings are ESA-ADB's Mission-1 configs 1 and 2.

Known deviations from the original (found in a line-by-line audit on 22 Nov):
- **Weights scored.** The port scores the best-validation checkpoint. The original's `Model.save()` overwrites that checkpoint after `fit`, so ESA-ADB scores the final-epoch weights (20 epochs after the best).
- **Validation split.** Validation is the last 15 % of the fit window, the same rows as our models. ESA's Mission-1 dates give about 20 %.
- **Training data.** Telemanom trains on the 30-day window, the same as our arms. ESA trained on at least 3 months.

The following runs were cut off by a session restart after early stopping had already settled, and were scored from their saved best checkpoint:
- inputs = target channels, fleet 1 SAT_3 (training had stopped);
- all-inputs variant, SAT_1 (training had stopped), SAT_2 and SAT_3 (1 epoch short of the early-stopping limit, with no improvement in the last 19).

Fleet 3 SAT_3 was retrained from scratch.

**Fleet means, fleet settings:**

| Fleet | Solo | Plain FL | FL + personalization | Limit check |
|---|---|---|---|---|
| 1 | 0.100 | 0.486 | 0.201 | 0.238 |
| 2 | 0.121 | 0.485 | 0.400 | 0.487 |
| 3 | 0.366 | 0.349 | 0.368 | 0.214 |

## 2. Forecast error on validation (lower is better), early-mission regime

| Fleet / satellite | Solo | Plain FL | FL + personalization |
|---|---|---|---|
| 1 / SAT_1 | 0.0620 | 0.0603 | **0.0486** |
| 1 / SAT_2 | 0.0748 | 0.0899 | **0.0670** |
| 1 / SAT_3 | 0.0727 | 0.0902 | **0.0674** |
| 2 / SAT_1 | 0.0496 | 0.0532 | **0.0350** |
| 2 / SAT_2 | 0.0652 | 0.0721 | **0.0625** |
| 2 / SAT_3 | **0.0479** | 0.0639 | 0.0483 |
| 3 / SAT_1 | 0.0607 | 0.0537 | **0.0420** |
| 3 / SAT_2 | 0.0454 | 0.0642 | **0.0424** |
| 3 / SAT_3 | 0.0499 | 0.0519 | **0.0412** |
| **Mean** | 0.0587 | 0.0666 | **0.0505 (-14 % vs solo)** |

FL + personalization predicts better than solo on 8 of 9 satellites; the ninth is a tie.

## 3. Full-history contrast (fleet 1, 116 days per satellite)

| Model | F0.5 anomalies, fleet settings | False alarms |
|---|---|---|
| Solo | 0.397 | 1 |
| Plain FL | 0.157 | 74 |
| FL + personalization | 0.256 | 64 |
| Centralised | 0.144 | 158 |

Forecast error, solo vs FL + personalization:

| Satellite | Solo | FL + personalization |
|---|---|---|
| SAT_1 | 0.050 | 0.050 |
| SAT_2 | 0.055 | 0.064 |
| SAT_3 | 0.053 | 0.050 |

With plenty of local data, federation brings no gain.

FL trained on 30 days (0.440 to 0.486) matches or beats solo trained on 116 days (0.397).

## 4. Checks

- **Past-only (causality):** alarms were recomputed from data cut at 30 %, 60 % and 85 % of the test half. The check found zero differences before the cut minus 70 rows, for solo, plain FL and FL + personalization (fleet 1, 30-day regime). Outputs are in `results/fleet_1_hist30d/causal_*.out`.
- **Dataset:**
  - every injected fault is visible against the twin;
  - anomalous time is 1.2-2.5 % (ESA-ADB: 0.8-1.6 %);
  - 63-88 % of anomalies are multivariate.

  See `data/fleet_k/dataset_report.json`.

## 5. What the results support, and what they do not

**Supported:**
- The GDN2 forecaster with the detector stack is far above iForest, GlobalSTD and Telemanom-ESA on every fleet. These all score 0.004-0.013, so the faults are hard for them.
- Order of mean anomaly F0.5 (fleet settings): Telemanom-ESA 0.012 < solo GDN2 0.196 < limit check 0.313 < plain FL 0.440.
- When local data is scarce, federation helps clearly:
  - plain FL is about 2.2x solo F0.5;
  - the declared headline, FL + personalization vs solo on fleet settings, is 0.323 vs 0.196, i.e. 1.6x;
  - FL + personalization lowers forecast error on 8 of 9 satellites.
- On each satellite's own detector settings, the order is solo < plain FL < FL + personalization (0.293 < 0.314 < 0.333).

**Not supported, and must be stated:**
- On fleet settings, personalization does not add to plain FL (0.323 vs 0.440). It raises false alarms on some satellites.
- The limit check ties plain FL on fleet 2 (0.487 vs 0.485). Fleet 3 shows no FL gain on detection (0.349 vs 0.366), although forecasts improve there.
- With full history (fleet 1), FL loses to solo.
- Event counts are small (10 test faults per satellite), so single events move the scores.

**Run limits (time budget):**
- The centralised arm was run on fleet 1 only.
- Full history was run on fleet 1 only.
- Fleets 2 and 3 were generated once and not regenerated.
- Baselines are fitted on the full training half, which gives them more data than the 30-day models.

## Files

- **Results:**
  - `results/fleet_{1,2,3}_hist30d/`
  - `results/fleet_1/` (full history)
  - `results/summary.md` (all tables)
- **Data:** `data/fleet_{1,2,3}/` (CSV, ESA-ADB layout)
- **Code:** `sim/` (Basilisk generator), `train/` (training, FL, detection, baselines, causal check, `telemanom_esa.py`, `tm_score.py`)
