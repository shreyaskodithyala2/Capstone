# Results: Basilisk fleet, 3 satellites

Fleets: fleet_1_hist30d, fleet_2_hist30d, fleet_3_hist30d. Test half (days 182-364) scored once with ESA-ADB's metrics. Headline (declared before training): FL + personalization vs Solo, fleet settings, anomalies-only event-wise F0.5.

## Fleet means (mean over satellites; across fleets: mean [min-max])

| Model | Settings | F0.5 anomalies | F0.5 all events | Caught | False alarms | Unseen-family recall |
|---|---|---|---|---|---|---|
| Solo | fleet settings | 0.196 [0.100-0.366] | 0.415 [0.217-0.651] | 17/90 | 911 | 0.183 [0.095-0.302] |
| Solo | own settings | 0.293 [0.168-0.371] | 0.556 [0.481-0.596] | 19/90 | 418 | 0.190 [0.111-0.262] |
| Solo + fine-tune | fleet settings | 0.222 [0.101-0.401] | 0.355 [0.219-0.518] | 35/90 | 902 | 0.333 [0.302-0.397] |
| Solo + fine-tune | own settings | 0.221 [0.168-0.273] | 0.493 [0.407-0.589] | 21/90 | 472 | 0.220 [0.111-0.349] |
| Plain FL | fleet settings | 0.440 [0.349-0.486] | 0.653 [0.493-0.759] | 27/90 | 290 | 0.286 [0.254-0.302] |
| Plain FL | own settings | 0.314 [0.286-0.366] | 0.560 [0.504-0.614] | 23/90 | 116 | 0.251 [0.246-0.254] |
| FL + personalization | fleet settings | 0.323 [0.201-0.400] | 0.508 [0.331-0.637] | 22/90 | 187 | 0.201 [0.103-0.254] |
| FL + personalization | own settings | 0.333 [0.280-0.405] | 0.563 [0.489-0.697] | 22/90 | 816 | 0.235 [0.159-0.341] |
| Centralised (pooled data) | fleet settings | 0.412 | 0.675 | 7/30 | 6 | 0.206 |
| Centralised (pooled data) | own settings | 0.275 | 0.470 | 9/30 | 256 | 0.302 |

## Baselines (no forecaster)

| Method | F0.5 anomalies | F0.5 all events |
|---|---|---|
| Limit check | 0.313 [0.214-0.487] | 0.440 [0.332-0.608] |
| GlobalSTD (3 sd) | 0.006 [0.004-0.009] | 0.011 [0.008-0.015] |
| GlobalSTD (5 sd) | 0.005 [0.005-0.006] | 0.009 [0.009-0.010] |
| iForest | 0.004 [0.004-0.006] | 0.007 [0.006-0.009] |

## Telemanom-ESA (ESA-ADB's forecasting benchmark, PyTorch port, official thresholding code)

| Variant | F0.5 anomalies | F0.5 all events | Caught | False alarms | Unseen-family recall |
|---|---|---|---|---|---|
| Telemanom-ESA, inputs = target channels (3 fleets) | 0.012 [0.012-0.013] | 0.020 [0.019-0.021] | 79/90 | 6353 | 0.899 [0.794-1.000] |
| Telemanom-ESA, inputs = all channels + telecommands (1 fleet) | 0.013 | 0.019 | 29/30 | 2276 | 1.000 |

## Per satellite (fleet settings): F0.5 anomalies / caught / false alarms

### fleet_1_hist30d

| Model | SAT_1 | SAT_2 | SAT_3 |
|---|---|---|---|
| Solo | 0.012 / 3/10 / 170 | 0.011 / 5/10 / 502 | 0.277 / 3/10 / 8 |
| Solo + fine-tune | 0.012 / 3/10 / 170 | 0.013 / 5/10 / 431 | 0.277 / 3/10 / 8 |
| Plain FL | 0.374 / 2/10 / 2 | 0.585 / 4/10 / 2 | 0.498 / 3/10 / 2 |
| FL + personalization | 0.034 / 3/10 / 67 | 0.067 / 3/10 / 50 | 0.500 / 3/10 / 2 |
| Centralised (pooled data) | 0.438 / 3/10 / 3 | 0.227 / 1/10 / 2 | 0.573 / 3/10 / 1 |
| Limit check | 0.072 | 0.556 | 0.087 |
| GlobalSTD (3 sd) | 0.003 | 0.011 | 0.011 |
| GlobalSTD (5 sd) | 0.005 | 0.005 | 0.006 |
| iForest | 0.002 | 0.003 | 0.005 |

### fleet_2_hist30d

| Model | SAT_1 | SAT_2 | SAT_3 |
|---|---|---|---|
| Solo | 0.357 / 1/10 / 0 | 0.005 / 1/10 / 229 | 0.000 / 0/10 / 0 |
| Solo + fine-tune | 0.682 / 3/10 / 0 | 0.021 / 4/10 / 208 | 0.500 / 3/10 / 2 |
| Plain FL | 0.576 / 3/10 / 1 | 0.586 / 4/10 / 2 | 0.293 / 2/10 / 4 |
| FL + personalization | 0.680 / 3/10 / 0 | 0.067 / 4/10 / 64 | 0.453 / 2/10 / 1 |
| Limit check | 0.735 | 0.136 | 0.588 |
| GlobalSTD (3 sd) | 0.011 | 0.006 | 0.002 |
| GlobalSTD (5 sd) | 0.006 | 0.006 | 0.005 |
| iForest | 0.005 | 0.006 | 0.006 |

### fleet_3_hist30d

| Model | SAT_1 | SAT_2 | SAT_3 |
|---|---|---|---|
| Solo | 0.357 / 1/10 / 0 | 0.385 / 2/10 / 2 | 0.357 / 1/10 / 0 |
| Solo + fine-tune | 0.079 / 3/10 / 25 | 0.112 / 8/10 / 51 | 0.298 / 3/10 / 7 |
| Plain FL | 0.454 / 2/10 / 1 | 0.015 / 4/10 / 275 | 0.577 / 3/10 / 1 |
| FL + personalization | 0.357 / 1/10 / 0 | 0.192 / 1/10 / 3 | 0.556 / 2/10 / 0 |
| Limit check | 0.084 | 0.056 | 0.500 |
| GlobalSTD (3 sd) | 0.004 | 0.002 | 0.007 |
| GlobalSTD (5 sd) | 0.006 | 0.004 | 0.006 |
| iForest | 0.004 | 0.004 | 0.005 |

