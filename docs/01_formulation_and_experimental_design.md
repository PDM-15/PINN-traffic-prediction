# PINN for traffic prediction on PEMS04: formulation and experimental design (v1, for approval)

Status: **approved 15 Dec 2026** (decisions recorded in Section 8). Phase 1 in progress. Small inspection scripts were run on the uploaded files, and every number below comes from them unless it is marked **[Published]**.

Labels used throughout:
- **[Data]**: measured by me on your uploaded `PEMS04.npz` / `PEMS04.csv`.
- **[Published]**: established in the literature (sources at the end).
- **[Our reasoning]**: my own derivation or design choice. These are the parts you should scrutinise and defend in your thesis.
- **[Assumption]**: something we must assume because the data cannot tell us.

---

## 1. What is actually in the data

### 1.1 `PEMS04.npz` [Data]
- One array, `data`, shape **(16992, 307, 3)**, float64, **no NaNs**.
- 16992 steps / 288 steps per day = **59 days** at **5-minute** resolution, for **307 sensors**.
- **[Published]** PEMS04 is Caltrans PeMS data from the San Francisco Bay Area, Jan to Feb 2018, released with ASTGCN (Guo et al., AAAI 2019). The three channels are, in order, flow, occupancy, speed.

| Channel | Meaning | Unit (as I read it) | Range | Mean | Median |
|---|---|---|---|---|---|
| 0 | flow | vehicles per 5 min, summed over all lanes | 0 to 919 | 211.7 | 180 |
| 1 | occupancy | fraction of time the loop is covered (0 to 1), averaged over lanes | 0 to 0.772 | 0.053 | 0.044 |
| 2 | speed | mph | 3.0 to 85.2 | 63.5 | 65.6 |

Checks that support these readings:
- Occupancy versus speed correlation is **-0.83**, which is the expected sign: more occupied, slower.
- The network-average daily flow profile goes from about 47 veh/5 min at 3 AM to about 316 at 3 PM. Weekends are clearly lower (days 1, 7, 8, 14, 15... at about 160 to 200 versus about 215 to 230 on weekdays), consistent with a start date of Monday 1 Jan 2018 (New Year's Day is also low).
- **Lane count check.** For a loop detector, flow ≈ lanes × (occupancy / effective vehicle length) × speed. Solving for lanes per sensor with an effective length of 22 ft gives a median of **3.6 lanes** (5th to 95th percentile 1.8 to 5.6). That is realistic for Bay Area freeways, so the three channels are mutually consistent and the units above are very likely right.
- Within each sensor, `flow / (occupancy × speed)` varies by only about 12% (median IQR). **[Published background]** PeMS estimates speed at most single-loop stations from flow and occupancy (the "g-factor" method), so **speed is largely derived, not independently measured**. This matters: speed carries little information that flow and occupancy do not already carry.

### 1.2 Data quality [Data]
- **Zeros as missing values.** 1.59% of flow and occupancy values are exactly 0, while speed is never below 3 mph. A real zero flow on a Bay Area freeway at a 5-minute scale is implausible at most hours, and zero flow with 65 mph speed is impossible, so **zeros are missing-data markers and speed was imputed**.
- 24 sensors have more than 5% zeros; the worst has **38%**. 52 sensors have at least one gap of 1 hour or more; the longest gap is **408 steps (34 hours)**.
- No time step has all sensors missing.
- About 5.4% of flow values equal the previous value, and 7.9% of speed values, which is a sign of some stuck or imputed segments.
- **Congestion is rare.** Only **3.3%** of samples have speed below 40 mph, although 163 sensors spend more than 1% of the time below 40 mph. The data is dominated by free flow. This is important for the physics (Section 3.4).

### 1.3 `PEMS04.csv` (sensor graph) [Data]
- 340 **directed** edges `from, to, cost`, no edge appears in both directions, every node 0 to 306 appears.
- **12 connected components**: one of 237 sensors, one of 32, and ten small ones (sizes 2 to 9). The graph is a set of freeway corridors with merges and diverges, not one road.
- Node degrees: 194 nodes have degree 2 (ordinary corridor points), 50 are corridor ends, the rest are junctions (up to degree 7). 219 edges are simple corridor links with no branching at either end.
- `cost`: 3.2 to 2712, median 367. **[Assumption]** The unit is undocumented in the original release; it is most likely metres (so a median sensor spacing of about 0.37 km). We should state this and run a sensitivity check (Section 3.6).
- **Is `from → to` the driving direction?** I tested whether flow changes at `from` lead flow changes at `to` by 5 to 10 minutes. In **273 of 330** testable edges, `from` leads. That is good evidence (not proof) that edges point downstream. The other 57 may be edges where congestion waves travel backward, or mislabelled edges. **[Assumption]** `from` is upstream.
- Flow at neighbouring sensors is highly correlated (median 0.89).

### 1.4 The finding that shapes the whole design [Data]
If the road between two sensors had no on- or off-ramps, then over a long period the average flow at both ends would be equal (vehicles are conserved). On PEMS04:
- The ratio of mean downstream flow to mean upstream flow ranges from **0.45 to 2.1** (5th to 95th percentile). Only **46 of 340** edges are within 5% of 1, and 21 within 2%.
- On each edge, the instantaneous imbalance `|q_in − q_out|` has a median of **648 veh/h**, while the change in the number of vehicles stored on the segment over 5 minutes corresponds to only about **2 to 6 veh/h**.

**What this means.** Most edges contain on- and off-ramps that are **not measured** in this dataset, and the storage term in the conservation law is about **100 times smaller** than the unexplained boundary flow. A naive "LWR residual = 0" constraint would therefore be **wrong on PEMS04** and would push the network away from the real data. The formulation below handles this explicitly. This is the most important honest point to put in your methodology chapter.

---

## 2. The LWR model and why it cannot be applied directly

### 2.1 The continuous model [Published]
The LWR model (Lighthill & Whitham 1955; Richards 1956) describes a single road with position x and time t:

```
∂ρ/∂t + ∂q/∂x = 0          (conservation of vehicles)
q = Q(ρ)                    (fundamental diagram: flow is a function of density)
```

ρ is density (veh/km), q is flow (veh/h), and Q is the fundamental diagram (FD). A common FD is the triangular one: q = v_f·ρ in free flow, q = w·(ρ_jam − ρ) in congestion, with free-flow speed v_f, backward wave speed w, jam density ρ_jam.

The classical PINN approach (Raissi et al. 2019; applied to traffic by Huang & Agarwal 2020 and Shi, Mo, Di et al. 2021) trains a network ρ̂(x, t) and penalises the PDE residual ∂ρ̂/∂t + ∂Q(ρ̂)/∂x, computed with automatic differentiation, at "collocation points".

### 2.2 Why that does not transfer to PEMS04 [Our reasoning, supported by Section 1]
1. **No single spatial coordinate.** The network has 12 components with merges and diverges. "x" is not defined across a junction, so ∂/∂x by autodiff has no meaning there.
2. **Sparse space, coarse time.** At 65 mph (about 29 m/s) a vehicle covers about 8.7 km in one 5-minute step, while sensors are about 0.37 km apart. The CFL condition of a standard explicit scheme (v_f·Δt ≤ Δx) is violated by a factor of about 20, so we **cannot use LWR as a step-by-step simulator** at the data's resolution.
3. **Unobserved sources and sinks.** The basic LWR equation has no ramps. Section 1.4 shows ramps dominate the vehicle balance.
4. **Different task.** Published traffic PINNs mostly do **state estimation** (fill in the field inside the observed time window). Our task is **forecasting** (predict the next hour). A network ρ̂(x, t) of coordinates cannot extrapolate into unseen future time; it has to be conditioned on recent history.
5. **Density is not measured.** It must be estimated (Section 3.1).

So we keep the physics but change its form: we use the **integral (finite-volume) form** of the conservation law on the sensor graph, plus the **fundamental diagram** as a closure, and add a **source term** for unobserved ramps.

---

## 3. Proposed formulation

### 3.1 Estimating density [Our reasoning]
Two options; both use only the data we have.

**Option A (recommended): ρ = q / v.** Flow per hour divided by speed gives vehicles per mile across all lanes.
```
q_i(t) = 12 · flow_i(t)            [veh/h, all lanes]
ρ_i(t) = q_i(t) / v_i(t)            [veh/mile, all lanes]
```
- Needs no lane count and no effective vehicle length.
- It is "total" density, which is exactly the quantity that is conserved (vehicles, not vehicles per lane).
- [Data] Median 34 veh/mile, 99th percentile 206 veh/mile, which is plausible for 3 to 4 lanes.
- Caveat: speed is partly derived from flow and occupancy (Section 1.1), so this is effectively an occupancy-based density.

**Option B (cross-check): ρ = n_i · occ_i / L_eff**, with L_eff ≈ 22 ft and lane count n_i estimated per sensor from training data (Section 1.1). Using a fixed per-sensor n_i makes it less noisy in heavy congestion. We report how close A and B are, as a validation table.

Density is undefined where flow is missing (zero). Those samples are masked everywhere (inputs flagged, excluded from losses and metrics).

### 3.2 Discretising conservation on the graph [Our reasoning]
Treat each directed edge e = (i → j) as a **cell**: the road segment of length L_e between upstream sensor i and downstream sensor j. Count vehicles. Over one 5-minute interval, vehicles stored in the cell change by what comes in at i, minus what leaves at j, plus net ramp flow r_e:

```
L_e · [ ρ̄_e(t+1) − ρ̄_e(t) ]  =  Δt · [ q_i(t+1) − q_j(t+1) ]  +  Δt · r_e(t+1)
with  ρ̄_e(t) = ( ρ_i(t) + ρ_j(t) ) / 2   and  Δt = 5 min
```

Why this is valid even though CFL is violated:
- This is the **integral form** of ∂ρ/∂t + ∂q/∂x = s, integrated over the cell and over the interval. It is an exact accounting identity, not a numerical time-stepping scheme. CFL limits the stability of *simulating forward* with an explicit scheme; it does not limit *checking* a balance between quantities that are all predicted.
- PeMS flow is a **5-minute count**, which is exactly the time integral of flow over the interval. This is a good match.
- The only approximations are (a) density at the cell is the average of its two end sensors (trapezoid rule) and (b) the PeMS 5-minute average density stands in for density at the interval boundary.

Junctions do not need special treatment: each edge is its own cell, so a merge just means two cells share a downstream sensor. (A node-based version, "sum of incoming = sum of outgoing at a junction", is equivalent in spirit; the edge version is simpler.)

**Conservation residual** used in training (in veh per 5 min):
```
R_e(t) = L_e·[ ρ̂̄_e(t+1) − ρ̂̄_e(t) ] − Δt·[ q̂_i(t+1) − q̂_j(t+1) ] − Δt·r_e(t+1)
```
Hats are model predictions. For forecast horizon step 1, ρ̂(t) is the last observed value.

### 3.3 The unobserved ramp term r_e [Our reasoning, the key design choice]
If r_e is free, the residual is trivially zero and the physics does nothing. If r_e = 0, the constraint contradicts the data (Section 1.4). Proposed middle ground:

- **r_e(t) = r̄_e(time-of-day, weekday/weekend)**: the average of (q_j − q_i) on that edge, at that time slot, computed **on the training set only** (storage is negligible, so this estimates the typical net ramp flow). It is fixed, not learned, so it cannot absorb errors.
- The physics loss then says: *the predicted flow imbalance across each segment must equal its typical ramp pattern plus the change in stored vehicles.* Deviations from the usual pattern must be explained by a change in density, which is exactly what conservation implies.

Honest framing for the thesis: this is **physics structure (conservation) plus an empirical closure for boundary flows the sensors do not see**. It is not "pure" LWR, and we should say so.

Alternatives considered (not recommended now): learn r_e per edge as a small free parameter table (risk: absorbs everything); restrict the loss to the 46 near-balanced edges (too few, and biased towards simple corridors). The second is a useful **ablation**.

### 3.4 Fundamental diagram closure [Our reasoning on published FD]
The second half of LWR says q = Q(ρ). Per sensor i, fit a triangular FD on training data:
```
Q_i(ρ) = min( v_f,i · ρ ,  w_i · (ρ_jam,i − ρ) )
```
- v_f,i: from free-flow samples (e.g. upper speed percentile in light traffic).
- w_i, ρ_jam,i: from congested samples where available; otherwise a shared network value (**[Published]** observed backward wave speeds on freeways are typically around 15 to 20 km/h, about 10 to 12 mph; we fit it from the data rather than assume it).
- FD residual: F_i(t) = q̂_i(t) − Q_i(ρ̂_i(t)), normalised by capacity.

Limitations: the real FD is a scatter cloud, not a line, especially in congestion (hysteresis, capacity drop). Because only 3.3% of samples are congested, the congested branch is poorly identified at many sensors. So the FD term gets a smaller weight, and we check whether it hurts accuracy in congestion.

### 3.5 Total PINN loss
```
L = L_data  +  λ_c · mean_e,t (R_e / scale_c)²  +  λ_f · mean_i,t (F_i / scale_f)²
```
- L_data: masked MAE (or Huber) on normalised q and ρ.
- The physics terms are computed on the **predicted** outputs, over all edges and all 12 horizon steps.
- λ_c, λ_f chosen on the **validation set** by a small grid (e.g. {0, 0.01, 0.1, 1}). λ_c = λ_f = 0 must reproduce the LSTM exactly; that is a built-in sanity check.
- No extra collocation points are needed: every training window already gives predictions at all sensors and horizons, which is where we evaluate the residual.

### 3.6 Assumptions and limitations (summary)
| # | Assumption / limitation | Why we accept it | How we check it |
|---|---|---|---|
| A1 | Channels are flow (veh/5 min), occupancy (0 to 1), speed (mph) | Lane-count consistency check gives 3.6 lanes | Section 1.1 |
| A2 | Flow = 0 means missing | Speed never 0; zero flow at 65 mph impossible | Masked in all losses and metrics |
| A3 | `from` is upstream of `to` | 273 of 330 edges show `from` leading | Report; ablate by dropping the 57 others |
| A4 | `cost` is in metres | Plausible spacing; undocumented | Rerun with feet; storage term is small either way |
| A5 | ρ = q/v is a valid density | Standard identity q = ρv | Compare with occupancy-based density |
| A6 | Ramp flows follow a stable daily pattern | Only option without ramp sensors | Physics residual on test data shows how much is left |
| A7 | Equilibrium FD holds approximately | Standard LWR closure | Small λ_f, congestion-subset evaluation |
| L1 | Speed is partly derived, not measured | PeMS g-factor method | Mentioned as limitation |
| L2 | Little congestion (3.3%) | Data property | Physics benefit may be small on average, so evaluate the congested subset separately |
| L3 | 59 days only, one season | Data property | No claims beyond this period |

---

## 4. The three models

All three use **exactly the same inputs, targets, splits, normalisation, missing-data masks and evaluation code**.

**Common task.** Input: the last 12 steps (1 hour). Output: the next 12 steps (5 to 60 minutes) of **flow q and density ρ** at every sensor. **[Published]** 12-in / 12-out is the standard PEMS04 protocol, which keeps flow results comparable with the literature. Density is our primary target (it is in your abstract); flow is reported too because the physics needs both and the literature reports flow.

**Common input features per sensor** [Our reasoning]: own q, ρ, occupancy, speed history; the same history averaged over its direct upstream and downstream neighbours; time-of-day and weekday/weekend encodings; a missing-value mask. Giving every model the neighbour information makes the comparison fair: any PINN gain must come from the physics loss, not from extra inputs.

### 4.1 Baseline: XGBoost (recommended over linear regression and random forest)
- One global model shared across sensors, one model per horizon step (12 models) per target, on flattened lag features.
- Why XGBoost: much stronger than linear regression on non-linear daily patterns, faster and usually more accurate than random forest on tabular lags, and widely used as a non-deep baseline.
- No physics, no recurrence. It answers "do we need deep learning at all?".

### 4.2 LSTM (conventional deep learning)
- Shared-weight LSTM applied to each sensor's input sequence (2 layers, about 64 hidden units, to tune on validation), followed by a linear head that outputs 12 × 2 values (q and ρ).
- All sensors are processed in one batch, so the output is a full network snapshot per window.
- Trained with L_data only.

### 4.3 PINN (proposed)
- **Identical architecture and inputs to the LSTM**. The only difference is the loss in Section 3.5.
- This is deliberate: it turns the comparison into a clean experiment where the *only* change is the physics. That directly answers your research question ("does adding LWR conservation improve prediction and physical consistency compared with an LSTM?").
- Output post-processing: none (no clipping), so physical violations of the raw prediction are measured honestly.

---

## 5. Fair comparison protocol
1. **Split**: chronological 60/20/20 (about 35.4 / 11.8 / 11.8 days) [Published standard]. No window crosses a split boundary. No shuffling across time.
2. **Fitting on train only**: normalisation statistics, FD parameters, ramp profiles r̄_e, lane counts. Nothing from validation or test leaks in.
3. **Equal tuning budget**: the same number of hyperparameter trials per model, selected on validation MAE (for the PINN, λ is part of this budget).
4. **Seeds**: 5 random seeds for LSTM and PINN, report mean ± std. (XGBoost: 5 seeds of row/column subsampling.)
5. **Accuracy metrics** (masked; on original units): MAE, RMSE, MAPE, for ρ and q, at 15, 30 and 60 minutes and averaged over all 12 steps. MAPE only where the true value is above a small threshold, to avoid division by near-zero.
6. **Physical-consistency metrics** (the core of your claim):
   - mean |R_e| conservation residual of the *predictions* on test data, compared with the same quantity on the *real* test data (the floor we cannot beat);
   - mean |F_i| FD deviation;
   - % of predictions with negative q or ρ, or ρ above ρ_jam.
7. **Regime analysis**: all metrics again on the congested subset (speed < 40 mph) and at peak hours, because that is where physics should help most and where "unrealistic congestion patterns" (your problem statement) appear.
8. **Statistical test**: Diebold-Mariano test (or paired Wilcoxon) on per-window errors, PINN vs LSTM.
9. **Ablations** (PINN only): conservation only; FD only; both; conservation restricted to the 46 balanced edges; r_e = 0 (to show empirically why the ramp term is needed).
10. **Sanity floor**: a persistence forecast (repeat the last value), which needs no training, so we can tell whether each model learned anything.

**Success criteria** (what would count as a positive result): the PINN has a clearly lower conservation residual than the LSTM, with no statistically significant loss of accuracy, and ideally lower error on the congested subset. A null result (physics improves consistency but not accuracy) is still a publishable, honest finding.

---

## 6. Project layout (proposed, minimal)
```
data/         raw files (read-only)
src/
  data.py     load, mask, density, windows, splits
  physics.py  ramp profiles, FD fit, residuals R and F
  models.py   XGBoost wrapper, LSTM (PINN reuses it)
  train.py    one entry point: --model {xgb,lstm,pinn}
  evaluate.py metrics, regime split, tests
configs/      one YAML per experiment
results/      metrics tables and figures
notebooks/    01_data_analysis.ipynb (the explanations for you)
```

## 7. Roadmap
| Phase | Work | Check before moving on |
|---|---|---|
| 0 | You approve this design | Your sign-off |
| 1 | Data pipeline, density, graph, ramp profiles, FD fits, data notebook | Residual of real data with r̄_e is much smaller than without it; A/B density agree |
| 2 | Persistence + XGBoost | XGBoost beats persistence |
| 3 | LSTM | Beats XGBoost or we understand why; flow MAE in the range published for LSTM on PEMS04 |
| 4 | PINN, λ grid, ablations | λ = 0 reproduces LSTM exactly |
| 5 | Final 5-seed runs, metrics, tests, figures | All tables generated from one script |
| 6 | Write-up of method, results, limitations | — |

Each phase comes with a short explanation of what the code does and why, since you want to understand it, not just run it.

## 8. Decisions (answered 15 Dec 2026)
1. Primary target: **density, with flow also reported.**
2. Baseline: **XGBoost for now**; revisit other baselines once results are in.
3. Ramp term: accepted, described as **"conservation with an empirical source term"**.
4. GPU: **available**, so the LSTM/PINN code will use CUDA when present (and still run on CPU).

---

## Sources
- Lighthill & Whitham (1955), Richards (1956): original LWR papers. [Published, from memory]
- Daganzo (1994), Cell Transmission Model: the standard Godunov-type discretisation of LWR. [Published, from memory]
- Raissi, Perdikaris, Karniadakis (2019), Physics-informed neural networks, J. Comput. Phys. [Published, from memory]
- Huang & Agarwal (2020), Physics-informed deep learning for traffic state estimation, IEEE ITSC. [Published, from memory]
- Shi, Mo, Huang, Di, Du (2021), Physics-Informed Deep Learning for Traffic State Estimation: Illustrations With LWR and CTM Models: https://arxiv.org/abs/2101.06580
- Di, Shi, Fu, et al. (2023), Physics-Informed Deep Learning for Traffic State Estimation: A Survey and the Outlook, Algorithms 16(6):305: https://www.mdpi.com/1999-4893/16/6/305
- Guo et al. (2019), ASTGCN (origin of PEMS04), AAAI: https://github.com/Davidham3/ASTGCN
