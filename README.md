# Physics-informed traffic prediction on PEMS04

Predicting the next hour of traffic **flow** and **density** at 307 freeway sensors, and testing whether traffic physics helps a neural network do it.

Most traffic prediction models ignore the fact that vehicles are not created or destroyed on the road. This project builds that rule, from the Lighthill–Whitham–Richards (LWR) traffic model, into a neural network (a physics-informed neural network, or PINN). It compares the result with a simple persistence forecast, XGBoost, an LSTM, and the same network without the physics.

Everything is in explained Jupyter notebooks, saved with their outputs, so you can read the results on GitHub without running anything.

## Main results

Test set, average over the next hour. Lower is better. The three neural models are the mean ± standard deviation over 3 seeds. Persistence and XGBoost were run once.

| Model | Density MAE (veh/mile) | Flow MAE (veh/5 min) | Density MAE in congestion | Flow MAE in congestion | Conservation residual* |
|---|---|---|---|---|---|
| Persistence (repeat the last reading) | 7.92 | 31.57 | 38.16 | 48.45 | 38.41 |
| XGBoost | 5.66 | 21.46 | 36.38 | 39.50 | 27.71 |
| LSTM | 5.56 ± 0.02 | 21.35 ± 0.11 | 36.21 ± 0.11 | 40.14 ± 0.12 | 27.12 ± 0.13 |
| Graph network, no physics | **4.88 ± 0.01** | **18.43 ± 0.06** | **33.27 ± 0.35** | **37.39 ± 0.19** | 20.04 ± 0.27 |
| **Final PINN** (graph network + physics) | 4.89 ± 0.01 | 18.61 ± 0.06 | 33.35 ± 0.28 | 37.44 ± 0.31 | **17.38 ± 0.10** |

\* Average number of vehicles per 5 minutes that do not balance on a road segment. The real data itself scores 34.50, because ramps are not measured and sensors are noisy. Every trained model is below that, probably because predictions are smoother than real traffic. So use this column only to compare models with similar accuracy.

**What this shows**

- **The final PINN is more accurate than the LSTM:** 12% lower density error and 13% lower flow error, in all 3 seeds. At 60 minutes ahead the gain is 17% and 19%.
- **That gain comes from the new network design, not from the physics.** The same network without physics is equally accurate or slightly better (by at most about 1% in overall error). The design adds sensor, time-of-day and weekday identity and an exchange between neighbouring sensors. These parts were not tested one by one.
- **The physics makes the predictions more consistent.** The two physics parts (the LWR gate and the physics loss) together lower the conservation residual by a further 13%, in all 3 seeds. They were not tested separately.

### Reproducibility and evaluation

The final neural-network experiments are evaluated using three random seeds. Reported results are presented as mean ± standard deviation to show variation across training runs.
Persistence and XGBoost baselines are evaluated once.
All models use the same time-based training, validation and test split to maintain a consistent comparison.
The evaluation considers both overall prediction performance and performance during congestion, using:

- Density Mean Absolute Error (MAE).
- Flow Mean Absolute Error (MAE).
- Conservation residual.

Lower MAE indicates better prediction accuracy, while a lower conservation residual indicates better consistency with the traffic conservation principle.
The saved notebook outputs and result tables provide the experimental details without requiring readers to execute the notebooks.

### Earlier experiments

These led to the final model. One seed each, same test set.

| Model | Density MAE | Flow MAE | Conservation residual |
|---|---|---|---|
| LSTM, 100 epochs | 5.54 | 21.28 | 27.13 |
| PINN, physics weights 0.01 | 5.54 | 21.25 | 26.03 |
| PINN, physics weights 0.03 | 5.59 | 21.54 | 25.11 |
| PINN, physics weights 0.1 | 5.66 | 22.07 | 23.27 |
| PINN with learned ramp flows and fundamental diagram | 5.53 | 21.24 | 26.46 |
| PINN with flow = density × speed built in | 6.62 | 26.02 | 27.21 |

With the plain LSTM network, a light physics loss kept the accuracy, and a heavier one traded accuracy for consistency. The full tables for all 13 model configurations are in [`results/summary_seed0.txt`](results/summary_seed0.txt).

## How the final PINN works

1. **LSTM:** reads the last hour of readings at each sensor.
2. **Identity:** adds a small learned vector for the sensor, the time of day and the weekday.
3. **Exchange between neighbours with an LWR gate:** information travels downstream in free flow and upstream in congestion, as the LWR model says.
4. **Physics loss:** the training loss also penalises breaking the physics:

```
loss = data error + 0.01 * conservation error + 0.01 * fundamental-diagram error
```

- **Conservation:** the change in vehicles on a road segment = vehicles in − vehicles out + typical ramp flow. PEMS04 has no ramp sensors, so the typical ramp flow is estimated from the training data.
- **Fundamental diagram:** the relationship between flow and density, fitted to each sensor on the training data.

The physics loss is switched off for the first 3 epochs and then increased gradually.

## Data

[PEMS04](https://github.com/guoshnBJTU/ASTGNN/tree/main/data/PEMS04) has 59 days of readings every 5 minutes from 307 sensors: flow, occupancy and speed. Density is not measured, so it is calculated as flow ÷ speed. The data is split by time: 60% training, 20% validation, 20% test.

The data files are not in this repository. Download `PEMS04.npz` and `PEMS04.csv` from the link above.

## Repository layout

```
notebooks/           the project, one notebook per step (start here)
src/                 helper code that the notebooks import
  data.py            loads the data, computes density, splits it, flags faulty sensors
  physics.py         conservation residual, ramp profiles, fundamental diagram
  features.py        inputs and targets
  evaluate.py        the evaluation used for every model
  common.py          shared set-up, saving results, the comparison summary
results/             accuracy, physics and training-log tables for every model
reference_results/   earlier check values for notebooks 1 and 3
docs/                research design and background notes
```

| Notebook | What it does |
|---|---|
| [`01_data_and_physics_checks`](notebooks/01_data_and_physics_checks.ipynb) | loads the data and checks the physics on real traffic |
| [`02_eda`](notebooks/02_eda.ipynb) | explores the data: daily patterns, congestion, faulty sensors |
| [`03_xgboost`](notebooks/03_xgboost.ipynb) | persistence and XGBoost baselines |
| [`04_lstm`](notebooks/04_lstm.ipynb) | LSTM |
| [`05_pinn`](notebooks/05_pinn.ipynb) | first PINN: the same LSTM with a physics loss |
| [`05b_pinn_improved`](notebooks/05b_pinn_improved.ipynb) | warm-up and different physics weights |
| [`05c_pinn_learned_physics`](notebooks/05c_pinn_learned_physics.ipynb) | learned physics, and physics built into the output |
| [`05d_final_models`](notebooks/05d_final_models.ipynb) | **final comparison over 3 seeds** |
| [`06_compare_models`](notebooks/06_compare_models.ipynb) | tables and charts for all models (seed 0) |

## Run it yourself

You need Python 3.10 or newer. An NVIDIA GPU is strongly recommended for training.

```bash
git clone https://github.com/PDM-15/PINN-traffic-prediction.git
cd PINN-traffic-prediction
python -m venv venv
venv\Scripts\activate            # Windows (Linux/Mac: source venv/bin/activate)
pip install -r requirements.txt
```

1. For a GPU, install PyTorch with the command from [pytorch.org](https://pytorch.org).
2. Create a folder named `data` and put `PEMS04.npz` and `PEMS04.csv` in it.
3. Open the notebooks from the `notebooks/` folder, so that their relative paths work, and run them in order.

Trained models are not included, so the notebooks train them the first time and load them after that. To check the code quickly first, set `QUICK_TEST = True` in a model notebook. More settings are explained in [`notebooks/README.md`](notebooks/README.md).

## Limitations

- One dataset, covering 59 days in one region.
- Ramp traffic is not measured, so conservation only holds approximately.
- Congestion is still hard for every model: density error is roughly 7 times higher than on average.

## Background notes

1. [Research design and physics derivation](docs/01_formulation_and_experimental_design.md)
2. [Data and physics set-up](docs/02_phase1_explained.md)
3. [Guide to the data exploration](docs/03_eda_guide.md)
4. [Baselines explained](docs/04_phase2_explained.md)

These notes were written early in the project, before the final models. Some mention scripts and `.json` files that are not in this repository. The notebooks replace them.

Document the sources behind the work:
- Lighthill–Whitham–Richards (LWR) traffic-flow model.
- PEMS04 dataset and its original source.
- PyTorch and XGBoost.
