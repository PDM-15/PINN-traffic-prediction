"""
evaluate.py - ONE evaluation used for every model, so all results are comparable
(design document, Section 5).

All predictions are arrays shaped (W, 12, N): W test windows, 12 forecast steps, N sensors.
Missing true values (NaN) are skipped automatically.

Accuracy metrics:
    MAE  = mean absolute error            (same unit as the data; easiest to interpret)
    RMSE = root mean squared error        (punishes large errors more)
    MAPE = mean absolute percentage error (only where the true value is not tiny, see MAPE_MIN)
Reported at 15, 30 and 60 minutes ahead, and averaged over the whole hour.

Physics metrics:
    conservation residual of the predictions, compared with the residual of the REAL data
    (the real data is not perfectly balanced either, so it gives a realistic "floor"),
    distance from the fundamental diagram, and % of impossible values.
"""
import numpy as np
from physics import conservation_residual, ramp_at, fd_residual
from features import N_IN

MAPE_MIN = {"flow": 10.0, "rho": 5.0}                       # veh / 5 min, veh / mile
HORIZONS = {"15min": 2, "30min": 5, "60min": 11, "avg": slice(None)}   # index of the forecast step


def accuracy(pred, true, name, sensor_keep=None):
    """MAE, RMSE and MAPE per horizon. name is "flow" or "rho".
    sensor_keep: optional True/False per sensor, to evaluate a subset of sensors."""
    if sensor_keep is not None:
        pred, true = pred[..., sensor_keep], true[..., sensor_keep]
    out = {}
    for h, k in HORIZONS.items():
        p, t = pred[:, k], true[:, k]
        ok = ~np.isnan(t)
        err = p[ok] - t[ok]
        big = ok & (t >= MAPE_MIN[name])
        out[h] = {"MAE": float(np.mean(np.abs(err))),
                  "RMSE": float(np.sqrt(np.mean(err ** 2))),
                  "MAPE_pct": float(100 * np.mean(np.abs(p[big] - t[big]) / t[big]))}
    return out


def physics(pred_flow, pred_rho, series, starts, graph, ramp, fd, duplicate_edge):
    """Physical consistency of the predictions.

    For forecast step 1, the "previous density" is the last observed value; for later steps it is
    the model's own previous prediction.
    """
    t1 = starts[:, None] + N_IN + np.arange(12)[None, :]           # time index of each forecast step
    keep = ~duplicate_edge                                         # EDA fix 2

    def residual(flow, rho, rho_prev_observed):
        rho_prev = np.concatenate([rho_prev_observed[:, None], rho[:, :-1]], axis=1)
        r = ramp_at(ramp["profiles"], ramp["tod"][t1], ramp["weekend"][t1])
        R = conservation_residual(rho_prev, rho, flow * 12.0, graph, r)   # flow -> veh/h
        return R[..., keep]

    rho_last = series["rho"][starts + N_IN - 1]
    R_pred = residual(pred_flow, pred_rho, rho_last)
    R_true = residual(series["flow"][t1], series["rho"][t1], rho_last)
    F_pred = fd_residual(pred_flow * 12.0, pred_rho, fd)
    return {"conservation_mean_abs_R_pred": float(np.nanmean(np.abs(R_pred))),
            "conservation_mean_abs_R_true_floor": float(np.nanmean(np.abs(R_true))),
            "fd_mean_abs_residual_pred": float(np.mean(np.abs(F_pred))),
            "pct_negative_flow_or_density": float(100 * np.mean((pred_flow < 0) | (pred_rho < 0))),
            "pct_density_above_jam": float(100 * np.mean(pred_rho > fd["rho_jam"]))}


def congested_mask(series, starts):
    """True where the OBSERVED speed in the forecast window is below 40 mph (congestion)."""
    t1 = starts[:, None] + N_IN + np.arange(12)[None, :]
    with np.errstate(invalid="ignore"):
        return series["speed"][t1] < 40


def masked(true, keep):
    """Copy of `true` with everything outside `keep` set to NaN, so accuracy() ignores it."""
    return np.where(keep, true, np.nan)
