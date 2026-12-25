"""
common.py - Shared set-up for every model run.

prepare() loads the data and fits everything that comes FROM DATA (lanes, ramp profiles,
fundamental diagrams, quality flags) on the TRAINING split only, so no information from the
validation or test period leaks into the models.

report() runs the full evaluation (evaluate.py) for one model's test predictions.
save_results() writes one model's results as two CSV files (every model uses the same names):
    results/accuracy_<model>_seed<S>.csv   and   results/physics_<model>_seed<S>.csv
summary() reads ALL such files that exist for a seed and builds one readable comparison text,
so every script (and step6_compare.py) shows every model that has been run so far.
"""
import glob
import os
import pandas as pd
from data import (load_pems04, load_graph, time_features, split_bounds, window_starts,
                  estimate_lanes, quality_flags)
from physics import fit_ramp_profiles, fit_fundamental_diagrams
from features import build_series, targets
from evaluate import accuracy, physics, congested_mask, masked


def prepare(npz, csv):
    d = load_pems04(npz)
    T, N = d["q"].shape
    graph = load_graph(csv)
    tod, weekend = time_features(T)
    splits = split_bounds(T)
    lanes = estimate_lanes(d, splits["train"])
    return dict(
        d=d, graph=graph, splits=splits, N=N,
        starts={name: window_starts(b) for name, b in splits.items()},
        series=build_series(d, graph),
        ramp=dict(profiles=fit_ramp_profiles(d["rho"], d["q"], graph, tod, weekend, splits["train"]),
                  tod=tod, weekend=weekend),
        fd=fit_fundamental_diagrams(d["rho"], d["q"], d["speed"], splits["train"], lanes),
        flags=quality_flags(d, graph, lanes))


def report(ctx, pred_flow, pred_rho, starts):
    """All metrics for one model: all sensors, reliable sensors only, congestion only, physics."""
    true_flow, true_rho = targets(ctx["series"], starts)
    reliable = ~ctx["flags"]["unreliable_sensor"]
    congested = congested_mask(ctx["series"], starts)
    return {
        "all_sensors": {"density": accuracy(pred_rho, true_rho, "rho"),
                        "flow": accuracy(pred_flow, true_flow, "flow")},
        "reliable_sensors_only": {"density": accuracy(pred_rho, true_rho, "rho", reliable),
                                  "flow": accuracy(pred_flow, true_flow, "flow", reliable)},
        "congested_only_speed_below_40": {"density": accuracy(pred_rho, masked(true_rho, congested), "rho"),
                                          "flow": accuracy(pred_flow, masked(true_flow, congested), "flow")},
        "physics": physics(pred_flow, pred_rho, ctx["series"], starts, ctx["graph"], ctx["ramp"],
                           ctx["fd"], ctx["flags"]["duplicate_edge"])}


PHYSICS_LABELS = {"conservation_mean_abs_R_pred": "conservation residual, predictions",
                  "conservation_mean_abs_R_true_floor": "conservation residual, real data (floor)",
                  "fd_mean_abs_residual_pred": "distance from FD (fraction of capacity)",
                  "pct_negative_flow_or_density": "% negative flow or density",
                  "pct_density_above_jam": "% density above jam density"}
MODEL_ORDER = ["persistence", "xgboost", "lstm", "pinn"]


def save_results(out_dir, model_name, seed, rep):
    """Save one model's report() output as two readable CSV files (open them in Excel)."""
    rows = []
    for subset in ("all_sensors", "reliable_sensors_only", "congested_only_speed_below_40"):
        for target in ("density", "flow"):
            for horizon, m in rep[subset][target].items():
                rows.append({"model": model_name, "subset": subset, "target": target,
                             "horizon": horizon, "MAE": round(m["MAE"], 2),
                             "RMSE": round(m["RMSE"], 2), "MAPE_%": round(m["MAPE_pct"], 1)})
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, f"accuracy_{model_name}_seed{seed}.csv"), index=False)
    physics_row = {"model": model_name, **{PHYSICS_LABELS[k]: round(v, 3) for k, v in rep["physics"].items()}}
    pd.DataFrame([physics_row]).to_csv(os.path.join(out_dir, f"physics_{model_name}_seed{seed}.csv"), index=False)


def summary(out_dir, seed):
    """One readable text comparing every model whose result files exist for this seed."""
    acc_files = sorted(glob.glob(os.path.join(out_dir, f"accuracy_*_seed{seed}.csv")))
    phys_files = sorted(glob.glob(os.path.join(out_dir, f"physics_*_seed{seed}.csv")))
    if not acc_files:
        return "No result files found."
    acc = pd.concat([pd.read_csv(f) for f in acc_files], ignore_index=True)
    phys = pd.concat([pd.read_csv(f) for f in phys_files], ignore_index=True)
    order = [m for m in MODEL_ORDER if m in set(acc["model"])] + sorted(set(acc["model"]) - set(MODEL_ORDER))
    phys = phys.set_index("model").loc[[m for m in order if m in set(phys["model"])]]

    def mae_table(subset):
        t = acc[acc["subset"] == subset].pivot_table(index=["target", "model"], columns="horizon", values="MAE")
        t = t[["15min", "30min", "60min", "avg"]]
        return t.reindex([(tg, m) for tg in ("density", "flow") for m in order if (tg, m) in t.index]).to_string()

    avg = acc[(acc["subset"] == "all_sensors") & (acc["horizon"] == "avg")].copy()
    avg["model"] = pd.Categorical(avg["model"], order, ordered=True)
    avg = avg.sort_values(["target", "model"])[["target", "model", "MAE", "RMSE", "MAPE_%"]]
    return "\n".join([
        f"RESULTS ON THE TEST SET (seed {seed}) - models found: {', '.join(order)}",
        "=" * 70,
        "MAE = mean absolute error. Density in veh/mile, flow in veh per 5 min. Lower is better.",
        "", "1. All sensors - MAE by forecast horizon", mae_table("all_sensors"),
        "", "2. Reliable sensors only - MAE", mae_table("reliable_sensors_only"),
        "", "3. Congested moments only (observed speed < 40 mph) - MAE", mae_table("congested_only_speed_below_40"),
        "", "4. Hour-average MAE / RMSE / MAPE, all sensors", avg.to_string(index=False),
        "", "5. Physical consistency (conservation residual in vehicles per 5 min per road segment;",
        "   the 'real data (floor)' row is the same residual computed on the true values)",
        phys.T.to_string(float_format=lambda v: f"{v:.3f}")])
