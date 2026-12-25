"""
features.py - The inputs and targets that ALL three models use (design document, Section 4).

Using exactly the same inputs for XGBoost, LSTM and PINN is what makes the comparison fair:
any difference between LSTM and PINN must then come from the physics loss, not from extra data.

Task: look at the last hour (12 steps) and predict the next hour (12 steps) of
      flow (veh / 5 min) and density (veh / mile) at every sensor.

Inputs for one sensor at one window:
    own history      : flow and density (last 12 steps), occupancy and speed (last 3 steps)
    neighbours       : average flow and density of the direct upstream and downstream sensors
                       (last 3 steps each)
    time             : time of day (as sine and cosine, so 23:55 is "close" to 00:00)
                       and a weekend flag
Missing readings stay NaN. XGBoost handles NaN by itself.
"""
import numpy as np
from data import adjacency, neighbour_mean, time_features

N_IN, N_OUT = 12, 12          # 1 hour in, 1 hour out (the standard PEMS04 setting)

# How many past steps of each series are used as inputs ("lags")
LAGS = dict(flow=12, rho=12, occ=3, speed=3,
            up_flow=3, up_rho=3, down_flow=3, down_rho=3)


def build_series(d, graph):
    """All (time, sensor) series the features are made from."""
    N = d["q"].shape[1]
    flow = d["q"] / 12.0                                   # back to veh / 5 min
    A_up, A_down = adjacency(graph, N)
    occ = np.where(d["mask"], d["occ"], np.nan)
    speed = np.where(d["mask"], d["speed"], np.nan)        # PeMS filled in speed at missing steps; hide it
    return dict(flow=flow, rho=d["rho"], occ=occ, speed=speed,
                up_flow=neighbour_mean(flow, A_up), up_rho=neighbour_mean(d["rho"], A_up),
                down_flow=neighbour_mean(flow, A_down), down_rho=neighbour_mean(d["rho"], A_down))


def tabular(series, starts):
    """Feature table for tree models such as XGBoost.

    Returns X with one row per (window, sensor): len(starts) * N rows, rows ordered window by
    window, and the list of column names (e.g. "flow_lag0" = the most recent flow value).
    """
    T, N = series["flow"].shape
    tod, weekend = time_features(T)
    last = starts + N_IN - 1                               # last input step of each window
    cols, names = [], []
    for key, n_lags in LAGS.items():
        for lag in range(n_lags):
            cols.append(series[key][last - lag].reshape(-1))
            names.append(f"{key}_lag{lag}")
    angle = 2 * np.pi * tod[last] / 288
    for values, name in ((np.sin(angle), "tod_sin"), (np.cos(angle), "tod_cos"),
                         (weekend[last].astype(float), "weekend")):
        cols.append(np.repeat(values, N))                  # same time value for every sensor
        names.append(name)
    return np.stack(cols, axis=1).astype(np.float32), names


def targets(series, starts):
    """True values to predict: flow and density, each shaped (windows, 12 steps, N sensors)."""
    idx = starts[:, None] + N_IN + np.arange(N_OUT)[None, :]
    return series["flow"][idx], series["rho"][idx]
