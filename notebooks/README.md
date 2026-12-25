# Notebooks: the whole project step by step

Each notebook is one step of the project. Every code cell has a short explanation above it saying what it does and why, so the notebooks can be read on their own.

| Notebook | What it does | Trains a model? |
|---|---|---|
| `01_data_and_physics_checks.ipynb` | loads PEMS04, computes flow and density, checks conservation of vehicles and the fundamental diagram on the real data | no (about 1 min) |
| `02_eda.ipynb` | exploratory data analysis: daily patterns, congestion, data problems, neighbouring sensors | no (about 1 min) |
| `03_xgboost.ipynb` | persistence and XGBoost baselines | XGBoost (GPU recommended) |
| `04_lstm.ipynb` | LSTM, data loss only | yes (GPU recommended) |
| `05_pinn.ipynb` | the same LSTM plus the physics loss (conservation + fundamental diagram) | yes (GPU recommended) |
| `05b_pinn_improved.ipynb` | improves the PINN: warm-up, a sweep over the physics weights with an LSTM baseline trained the same way, a validation table and an accuracy-vs-physics trade-off plot | yes, about 5 runs (GPU) |
| `05c_pinn_learned_physics.ipynb` | PINN with learned physics (a learned ramp source term per road segment, trainable fundamental diagram per sensor) and physics as structure (flow = density × speed, density between 0 and jam density), against the 5b LSTM and PINN | yes, 2 new runs (GPU) |
| `05d_final_models.ipynb` | the final comparison over 3 seeds: LSTM, a graph network without physics, and the physics-guided PINN (same graph network + LWR gate + physics loss) | yes, 9 runs (GPU); any LSTM already trained in 5b is reused |
| `06_compare_models.ipynb` | tables and charts comparing every model that has been run | no (seconds) |

Run them in this order. Notebook 1 explains the building blocks (data and physics); they are stored in `../src/`, and notebooks 2 to 6 import them from there. The final results are in notebook 5d, and the [main README](../README.md) summarises them.

## Before you start
1. Create a `data/` folder next to this one and put `PEMS04.npz` and `PEMS04.csv` in it (download link in the [main README](../README.md#data)).
2. Install the packages: `pip install -r ../requirements.txt` (for the GPU, install PyTorch with the command from pytorch.org).
3. Open the notebooks from this `notebooks/` folder (Jupyter or VS Code), so that the paths `../data`, `../src` and `../results` work.
4. In notebooks 01, 03, 04 and 05, replace the full folder paths (`C:\Users\...`) with `"../data"`, `"../src"` and `"../results"`.

## Settings at the top of the model notebooks
* `RETRAIN = False` (default): if a trained model or saved predictions already exist in `results/`, they are **loaded**, so you can re-run a notebook without waiting for training. Trained models are not in the repository, so the first run trains them. Set `True` to train again.
* `QUICK_TEST = True`: a tiny run (a few windows, 1 epoch) only to check that the code works. Its files go to `results/quick_test/`, so they never mix with the real results.
* `DEVICE` (XGBoost) is `"cuda"` for an NVIDIA GPU; use `"cpu"` otherwise. The LSTM and PINN use the GPU automatically when PyTorch sees one.
* PINN only: `LAMBDA_C` and `LAMBDA_F` are the weights of the two physics losses. Choose them on the validation loss (notebook 6, section 7), never on the test results.
