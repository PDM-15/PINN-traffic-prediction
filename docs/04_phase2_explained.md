# EDA fixes and Phase 2 (baselines) explained

Code: `src/data.py`, `src/physics.py` (fixes), `src/features.py`, `src/evaluate.py`, `src/common.py`, `src/baselines.py`.
Results: `results/phase1_checks.json` (re-run), `results/phase2_baselines_seed0.json`, `results/xgboost_seed0_test_pred.npz`.
Run from `src/`: `python baselines.py ../../PEMS04.npz ../../PEMS04.csv ../results 0` (about 40 min on 4 CPU cores; needs `xgboost`).

## 1. The three EDA fixes, and how they were checked

| Fix | What changed | Check (re-run of Phase 1) |
|---|---|---|
| 1. Fundamental diagram bounds | A sensor keeps its own wave speed w only if 5 to 30 mph; otherwise it uses the network median. Jam density is capped at 250 veh/mile per lane × estimated lanes, and w is recomputed so the triangle still passes through capacity. | w now 5.3 to 29.6 mph (median 13.2); jam density max 1281 veh/mile instead of 5250. 178 sensors use their own w. The FD still fits the real test data within 3.0% of capacity. |
| 2. Copied sensors | `quality_flags` finds edges whose two ends are identical in all 3 channels. They are excluded from every conservation metric. | 10 edges found (as in the EDA). The real-data residual floor is now 34.4 veh / 5 min, the ramp-term reduction is still 62%. |
| 3. Unreliable sensors | Flagged if lanes < 1.5 or > 6, or flow unchanged > 20% of the time. Kept in training; every result is also reported without them. | 24 sensors flagged (ids listed in `phase1_checks.json`). |

## 2. How Phase 2 works

### Common inputs (`features.py`), used by all three models
For each sensor at each window, the model sees the last hour of its own flow and density (12 values each), the last 15 minutes of occupancy and speed, the last 15 minutes of the average flow and density of its direct upstream and downstream neighbours, and the time of day and weekend flag. Missing readings stay missing (NaN). Speed at missing steps is hidden as well, because PeMS filled it in.

### Shared evaluation (`evaluate.py` + `common.report`)
Every model's test predictions go through exactly the same function, which reports:
- MAE, RMSE, MAPE for density and flow at 15, 30 and 60 minutes and averaged over the hour. MAPE only where the true value is at least 10 veh / 5 min (flow) or 5 veh/mile (density), so near-empty roads do not blow it up.
- The same for reliable sensors only, and for congested moments only (observed speed below 40 mph).
- Physics: the conservation residual of the predictions, the same residual on the real data (the floor), distance from the fundamental diagram, and the share of negative or above-jam predictions.

### Persistence
"The next hour will look like the last reading." No learning. Any model that cannot beat it has learned nothing.

### XGBoost
One model per target (density, flow) and per horizon step (1 to 12), so 24 models. Each model is shared by all 307 sensors (a "global" model). It is trained on every third training window (about 1 million rows; neighbouring windows overlap by 55 of 60 minutes, so little information is lost), with early stopping on the validation set and a MAE objective.

## 3. Results (test set, seed 0)

### Accuracy, all sensors, averaged over the hour
| Model | Density MAE (veh/mile) | Density MAPE | Flow MAE (veh/5 min) | Flow RMSE | Flow MAPE |
|---|---|---|---|---|---|
| Persistence | 7.92 | 19.7% | 31.57 | 48.29 | 19.1% |
| **XGBoost** | **5.66** | **12.8%** | **21.46** | **33.95** | **12.4%** |

By horizon, XGBoost density MAE is 4.79 / 5.70 / 6.90 at 15 / 30 / 60 minutes, versus 5.94 / 7.67 / 11.04 for persistence. The gap grows with the horizon, as expected.

Reliable sensors only: almost identical (density MAE 5.61, flow MAE 21.48). The 24 flagged sensors do not distort the averages.

### Congested moments only (speed < 40 mph)
| Model | Density MAE | Flow MAE |
|---|---|---|
| Persistence | 38.16 | 48.45 |
| XGBoost | 36.39 | 39.50 |

**This is the important result for your research question.** During congestion, density errors are about 6 times larger than average, and XGBoost is barely better than persistence (−5%). Congestion is exactly where the LWR physics (shock waves travelling backwards) should help. It is the regime where the PINN has to prove itself.

### Physical consistency
| Model | Conservation residual (veh / 5 min) | FD distance | Negative predictions |
|---|---|---|---|
| Real data (floor) | 34.5 | 3.0% | 0 |
| Persistence | 38.4 | 2.9% | 0 |
| XGBoost | 27.7 | 3.2% | 0.12% |

### What XGBoost relies on
The most important inputs for 5-minute-ahead flow are the last flow value, then the one before, then the last density, then time of day. Neighbour features add little. That is typical: short-term traffic is dominated by its own recent past.

## 4. A methodological issue this revealed (needs your attention)
XGBoost's conservation residual (27.7) is **below** that of the real data (34.5). That does not mean XGBoost is "more physical than reality". Its predictions are smoother than real traffic: they leave out random fluctuations and sensor noise, and smooth curves balance more easily. So **a low conservation residual on its own cannot prove physical consistency**. A model that always predicted the daily average would also score well.

What I suggest for the PINN comparison (Phase 4):
- Always read the residual **together with accuracy**. A model is more physically consistent only if it lowers the residual **without** getting less accurate.
- Add one more metric: compute the residual using the *prediction errors*. That checks whether the model gets the *changes* in density right where flow imbalances occur, which is the actual content of the conservation law. Mean residual alone does not test this.
- Focus the physics comparison on the congested subset, where it matters.

## 5. Limitations of this run
- **One seed only.** The final comparison (Phase 5) uses 5 seeds and the same tuning budget for every model.
- **Hyperparameters were not tuned yet.** Most of the 24 models hit the 1000-tree limit, so XGBoost could improve slightly with more trees or a higher learning rate. It is already a strong baseline.
- **No direct comparison with published PEMS04 numbers yet.** Our MAPE threshold and input features differ from the standard benchmark setup, so the numbers are not directly comparable. If you want literature comparability, Phase 5 can add a run in the standard flow-only protocol.

## 6. Next: Phase 3 (LSTM)
The LSTM needs PyTorch and ideally your GPU. This cloud machine has only 4 CPU cores and no GPU. A small LSTM would still train here in a reasonable time, but for 5 seeds and the PINN λ grid your GPU will be much faster. I can either write and test the code here with a short run, then you run the full training on your machine, or train everything here on CPU (slower, probably several hours).
