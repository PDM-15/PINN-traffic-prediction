# PINN for traffic prediction on PEMS04: complete code (XGBoost, LSTM, PINN)

> **New: explained Jupyter notebooks.** The folder `notebooks/` contains one notebook per step, with a plain-language explanation before every code block. Start with `notebooks/README.md`. The scripts below still work and write the same result files.

Everything from the start in one package: data checks, EDA, the physics set-up, and the three models (XGBoost baseline, LSTM, PINN). All outputs are readable `.txt` and `.csv` files.

> **Important: replace your old folder completely.** The error `module 'common' has no attribute 'report_tables'` came from mixing files from two different versions of the package. Delete your old `src/` and use only the files in this zip.

## Folder layout
```
data/                     put PEMS04.npz and PEMS04.csv here
src/
  data.py                 load data, missing values, density, splits, lanes, quality flags
  physics.py              LWR pieces: conservation residual, ramp profiles, fundamental diagram
  features.py             inputs and targets shared by all models
  evaluate.py             one evaluation for every model
  common.py               shared set-up, saving results, the comparison summary
  lstm_model.py           the LSTM network (used by BOTH the LSTM and the PINN)
  train_nn.py             one training procedure (used by BOTH the LSTM and the PINN)

  step1_check_data.py     STEP 1  data and physics checks            ~1 min
  step2_eda_profiling.py  STEP 2  ydata-profiling EDA reports         ~1 min
  step3_xgboost.py        STEP 3  persistence + XGBoost               ~40 min CPU, faster with --device cuda
  step4_lstm.py           STEP 4  LSTM                                GPU recommended
  step5_pinn.py           STEP 5  PINN = same LSTM + physics loss     GPU recommended
  step6_compare.py        STEP 6  comparison table of all models      seconds
docs/                     design document and plain-language explanations
reference_results/        our results for steps 1 and 3, to check your run against
```
Only the `step*.py` files are meant to be run. The other files only define functions that the steps use.

## Set-up
```bash
python -m venv venv
venv\Scripts\activate            # Windows   (Linux/Mac: source venv/bin/activate)
pip install -r requirements.txt
```
For your NVIDIA GPU, install PyTorch with the command from https://pytorch.org (choose your CUDA version) instead of the plain `pip install torch`.
Copy `PEMS04.npz` and `PEMS04.csv` into `data/`.

## Run order (always from inside `src/`)
```bash
cd src
python step1_check_data.py
python step2_eda_profiling.py
python step3_xgboost.py --device cuda

python step4_lstm.py --epochs 2     # quick test first
python step4_lstm.py                # full LSTM run

python step5_pinn.py --epochs 2     # quick test first
python step5_pinn.py                # full PINN run (physics weights 0.1 and 0.1)

python step6_compare.py             # one table with every model
```
Useful options (all model steps): `--seed 1` for another seed, `--eval-only` to re-evaluate a saved model without training again.
PINN only: `--lambda-c` and `--lambda-f` set the weights of the conservation and fundamental-diagram losses.

## How the LSTM and the PINN differ
Both use the same network (`lstm_model.py`), the same data, the same training procedure and the same evaluation (`train_nn.py`). The only difference is the loss:
```
LSTM:  loss = data error
PINN:  loss = data error + lambda_c * conservation error + lambda_f * fundamental-diagram error
```
So any difference in the results comes from the physics. A built-in check: `python step5_pinn.py --lambda-c 0 --lambda-f 0` should reproduce the LSTM (on a GPU it can differ very slightly, because some GPU operations are not perfectly repeatable).

**Choosing the lambdas:** try a few values (for example 0.01, 0.1 and 1) and keep the run with the lowest `val_data_loss` in its training log. Never choose based on the test results. Each run's files carry its lambdas in their name (e.g. `pinn_c0.1_f0.1`), so runs do not overwrite each other.

## Output files (in `results/`)
| File | What it is | Open with |
|---|---|---|
| `step1_checks.txt` | data and physics checks | text editor |
| `../eda/*_profile.html` | EDA reports | web browser |
| `summary_seed0.txt` | **main result**: all models run so far, side by side (also printed) | text editor |
| `accuracy_<model>_seed0.csv` | every accuracy number: subset, target, horizon, MAE, RMSE, MAPE | Excel |
| `physics_<model>_seed0.csv` | physical-consistency numbers | Excel |
| `<model>_seed0_training_log.csv` | LSTM/PINN losses per epoch (plot for a learning curve) | Excel |
| `xgboost_feature_importance_seed0.csv` | which inputs XGBoost relies on | Excel |
| `<model>_seed0_model.pt` | trained LSTM/PINN weights, saved **before** any report is written | Python |
| `<model>_seed0_test_pred.npz` | raw test predictions | Python |

## What you should get
- Step 1 should match `reference_results/step1_checks.txt`.
- Step 3 (seed 0) should be close to `reference_results/summary_seed0.txt`: XGBoost density MAE about 5.66 veh/mile and flow MAE about 21.5 veh / 5 min (hour average). Small differences on a GPU are normal.
- Steps 4 and 5 have no reference result yet, because they have not been trained here. The LSTM should beat persistence clearly. How the PINN compares with the LSTM is what the study measures. Look especially at the congested rows and the physics table.

## How the code was checked
All files were syntax- and lint-checked. Steps 4 and 5 were run end to end on 16 windows only (a few seconds; this does not count as training), to confirm that training, saving, `--eval-only`, evaluation and the summary all work. No full training was run.

## Docs (reading order)
1. `docs/01_formulation_and_experimental_design.md`: research design, assumptions, physics derivation
2. `docs/02_phase1_explained.md`: data pipeline and physics set-up
3. `docs/03_eda_guide.md`: how to read the EDA reports
4. `docs/04_phase2_explained.md`: baselines and results

The docs were written before the scripts were renamed (`check_phase1.py` became step 1, `eda_profiling.py` became step 2, `baselines.py` became step 3). Where they mention `.json`, the results are now the `.txt` and `.csv` files above. One detail differs from the design doc: the PINN's physics terms use the mean **absolute** residual instead of the squared one, so that a few road segments with unusual ramp traffic cannot dominate the training.
