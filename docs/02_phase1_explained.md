# Phase 1 explained: data pipeline and physics preprocessing

Code: `src/data.py`, `src/physics.py`, `src/check_phase1.py`. Results: `results/phase1_checks.json`.
Run it yourself from `src/`: `python check_phase1.py ../../PEMS04.npz ../../PEMS04.csv` (needs only NumPy and pandas).

## 1. What each file does

### `data.py`: turning raw numbers into traffic quantities
- `load_pems04` reads the (time, sensor, channel) array and builds:
  - `q = 12 × flow`: a 5-minute count becomes vehicles per hour, so it can be combined with speed in mph.
  - `rho = q / speed`: density in vehicles per mile, across all lanes. This is the identity *flow = density × speed* rearranged.
  - `mask`: False where flow is 0 (a missing reading). Missing values become NaN so they can never be silently used as real zeros.
- `load_graph` reads the edges. Each edge `from → to` is one road segment; `cost` is converted to miles (assumed metres).
- `time_features` gives each step its time-of-day slot (0 to 287) and a weekend flag. The data starts on Monday 1 Jan 2018.
- `split_bounds` cuts time into train (first 60%), validation (next 20%) and test (last 20%). It is chronological on purpose: shuffling would let the model "see the future", which is leakage.
- `window_starts` lists every 1-hour input + 1-hour output window that lies fully inside one split.
- `adjacency` and `neighbour_mean` build the "average of my upstream neighbours" and "average of my downstream neighbours" features that all three models will receive.

### `physics.py`: the LWR pieces
- `conservation_residual` is the counting equation from Section 3.2 of the design doc. For a segment between sensors i and j: *change in cars on the segment = cars in − cars out + ramp flow*. Whatever does not balance is the residual R, in vehicles per 5 minutes. It is written with plain indexing and arithmetic so the same function will later work on PyTorch tensors inside the PINN loss.
- `fit_ramp_profiles` estimates the typical net ramp flow on every segment, for each 15-minute slot of a weekday or weekend day, **using training data only**. It is the average of whatever the counting equation leaves unexplained.
- `fit_fundamental_diagrams` fits a triangle-shaped flow-density curve to each sensor:
  - free-flow speed `vf` = median speed in light traffic;
  - capacity `C` = 99th percentile of flow;
  - backward wave speed `w` = how fast flow falls as density rises past the critical point. If a sensor saw fewer than 50 congested samples, it borrows the network median.
- `fd_residual` measures how far a (flow, density) pair is from the sensor's curve, as a fraction of capacity.

## 2. What the checks show

| Check | Result | What it means |
|---|---|---|
| Missing readings | 1.59% | Matches the earlier inspection |
| Windows (train / val / test) | 10172 / 3375 / 3376 | Enough samples; no window crosses a split |
| Density A (q/v) vs B (occupancy-based) | correlation 0.95, median difference 5.5% | The two estimates agree, so ρ = q/v is a sound choice |
| Lanes per sensor (from data) | median 3.65 (5%–95%: 1.8–5.6) | Physically realistic |
| Conservation residual, real test data, no ramp term | 88 veh / 5 min per segment | Ramps dominate, as predicted |
| Same, with the ramp profile | 33 veh / 5 min (−62%) | The ramp term explains most of the imbalance |
| Same with `cost` in feet instead of metres | identical | Assumption A4 does not matter in practice: the storage term is tiny either way |
| Free-flow speed vf | median 67 mph (63–70) | Realistic for Bay Area freeways |
| Backward wave speed w | median 12.8 mph (205 sensors fitted their own) | Matches the 10–12 mph range in the literature |
| Real test data, distance from FD | 2.9% of capacity on average | The FD fits well, mainly because most data is free flow |

## 3. Two things to keep in mind for the thesis
1. **The real data does not have zero residual.** Even with the ramp profile, real traffic leaves about 33 vehicles per segment per 5 minutes unexplained. That is the "floor". Ramp flows vary from day to day and sensors have counting errors. So the goal for the PINN is a residual close to this floor, not zero. This is why the evaluation compares predicted residuals with the real-data residual.
2. **The FD looks very good partly because congestion is rare.** On the 3.3% of congested samples it will fit worse. That is why we evaluate the congested subset separately.

## 4. Next: Phase 2
Persistence (repeat the last hour) and XGBoost, using these features and splits. It needs `xgboost` installed. I will also add the shared evaluation code (masked MAE / RMSE / MAPE, per horizon) so all three models are scored by the same function.
