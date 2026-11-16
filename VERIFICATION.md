# Verification record

## Real UCI household study

The archive matched the handbook SHA-256,
`9f84b46ade8a2d8e1286ec4b2b6c2987a45a755c59f263be3b3b3d10dfbda3ff`.
The pipeline processed 2,075,259 input rows and produced 34,589 hourly bins,
including 504 marked incomplete.

| Forecast policy | Validation MAE (kWh) | Holdout MAE (kWh) |
| --- | ---: | ---: |
| Histogram gradient boosting | 0.426 | 0.437 |
| Weekly seasonal | 0.490 | 0.553 |
| Daily seasonal | 0.536 | 0.509 |
| Persistence | 0.725 | 0.679 |

The comparison used 118,720 matched validation predictions and 112,684 matched
holdout predictions. Validation selected gradient boosting with 31 leaf nodes
and a 0.05 learning rate. Its holdout MAE was 14.1% below the lowest baseline
holdout MAE. The source represents one household.

Pipeline and bundle checks ran with Python 3.12. The bundled study's model fitting
and prediction used the available scikit-learn 1.1.3 cache in an isolated
Python 3.8 compatibility process. The release training command uses scikit-learn
in the project's native Python 3.12 environment. A fresh native training install
still needs access to compatible scikit-learn and SciPy wheels.

## Synthetic demo

| Test | Result |
| --- | ---: |
| Isolated spikes detected against fixed forecasts | 12 / 12 |
| Isolated spikes detected under causal replay | 7 / 12 |
| False alerts on eligible clean control hours | 0 / 385 |
| Injected dropouts flagged as data quality | 2 / 2 |

Causal replay let injected readings affect later forecasts. The weekly baseline
could inherit an injected spike at the same hour seven days later, which
reduced detection on that recipe. The two reports are kept separately.

## Executed checks and environment limits

- Verified both bundle manifests, hashes and Parquet schemas.
- Installed the hashed Apple Silicon demo dependencies from cached wheels in a
  clean Python 3.12 environment, then ran its dependency consistency check.
- Exercised the forecast, alerts, and evaluation tabs with Streamlit AppTest.
- Ran the unit and integration suite, Ruff lint and formatting checks.
- Live browser checks require a local listener. This execution environment
  rejected the bind. The Linux lock and Docker/Podman runtime checks remain open.
