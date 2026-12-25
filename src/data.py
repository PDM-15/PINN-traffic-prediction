"""
data.py - Load PEMS04 and turn the raw numbers into traffic quantities.

What PEMS04 contains (checked in the design document, Section 1):
    PEMS04.npz : one array called "data" with shape (16992, 307, 3)
                 16992 time steps (59 days x 288 five-minute steps per day)
                 307 sensors (loop detectors on Bay Area freeways)
                 3 channels: [0] flow      = vehicles counted in 5 minutes, all lanes together
                             [1] occupancy = fraction of time a vehicle is over the detector (0 to 1)
                             [2] speed     = average speed in miles per hour (mph)
    PEMS04.csv : the road graph, one row per road segment: from, to, cost
                 "from" is the upstream sensor, "to" the downstream sensor (assumption A3),
                 "cost" is the distance between them, assumed to be in metres (assumption A4).

Main ideas used in this file:
    * A flow of 0 is a MISSING reading, not an empty road (assumption A2). We replace it by NaN
      ("not a number") so it can never be used by mistake as a real value.
    * Density (vehicles per mile) is not measured. We compute it from the identity
          flow = density x speed   ->   density = flow / speed
      This counts vehicles over all lanes, which is what the conservation law needs.
    * Data is split by TIME: first 60% for training, next 20% for validation, last 20% for testing.
      Never shuffle time series before splitting, or the model would "see the future".
"""
import numpy as np
import pandas as pd

STEPS_PER_DAY = 288          # 24 hours x 12 five-minute steps
DT_HOURS = 5 / 60            # length of one time step, in hours
METRES_PER_MILE = 1609.344
START_WEEKDAY = 0            # the data starts on Monday 1 January 2018 (0 = Monday ... 6 = Sunday)
L_EFF_MILES = 22 / 5280      # "effective vehicle length" (car + detector, about 22 ft), used to estimate lanes


def load_pems04(npz_path):
    """Read PEMS04.npz and return a dictionary of 2-D arrays, each shaped (time, sensor).

    Returned keys:
        flow, occ, speed : the three raw channels
        mask             : True where the reading is valid (flow > 0)
        q                : flow converted to vehicles per HOUR (NaN where missing)
        rho              : density in vehicles per MILE, all lanes (NaN where missing)
    """
    x = np.load(npz_path)["data"]                  # shape (T, N, 3)
    flow, occ, speed = x[..., 0], x[..., 1], x[..., 2]

    mask = flow > 0                                # valid readings
    q = np.where(mask, flow * 12.0, np.nan)        # 12 five-minute periods per hour -> veh/h
    rho = np.where(mask, q / speed, np.nan)        # (veh/h) / (miles/h) = veh/mile
    return dict(flow=flow, occ=occ, speed=speed, q=q, rho=rho, mask=mask)


def load_graph(csv_path, cost_unit="m"):
    """Read the road graph. Returns arrays `up`, `down` (sensor numbers) and `length` (miles).

    cost_unit: "m" (default, assumed metres) or "ft" (feet). The check script runs both,
    to show that this unknown unit does not change the results.
    """
    e = pd.read_csv(csv_path)
    units_per_mile = {"m": METRES_PER_MILE, "ft": 5280.0}[cost_unit]
    return dict(up=e["from"].to_numpy(),
                down=e["to"].to_numpy(),
                length=e["cost"].to_numpy() / units_per_mile)


def time_features(T):
    """For every time step: the time-of-day slot (0..287) and a weekend flag (1 = Sat/Sun)."""
    t = np.arange(T)
    tod = t % STEPS_PER_DAY
    weekday = (START_WEEKDAY + t // STEPS_PER_DAY) % 7
    weekend = (weekday >= 5).astype(np.int64)
    return tod, weekend


def split_bounds(T, train=0.6, val=0.2):
    """Chronological split. Returns {"train": (start, end), "val": ..., "test": ...};
    `end` is exclusive, like Python ranges."""
    a = int(T * train)
    b = int(T * (train + val))
    return {"train": (0, a), "val": (a, b), "test": (b, T)}


def window_starts(bounds, n_in=12, n_out=12):
    """All start positions of a (1 hour input + 1 hour output) window that fits fully
    inside one split. This guarantees no window mixes, e.g., training and test data."""
    start, end = bounds
    return np.arange(start, end - n_in - n_out + 1)


def adjacency(graph, N):
    """Two N x N matrices of 0/1:
        A_up[i, k]   = 1 if sensor k is directly UPSTREAM of sensor i   (k -> i)
        A_down[i, k] = 1 if sensor k is directly DOWNSTREAM of sensor i (i -> k)
    """
    A_up = np.zeros((N, N))
    A_down = np.zeros((N, N))
    A_up[graph["down"], graph["up"]] = 1
    A_down[graph["up"], graph["down"]] = 1
    return A_up, A_down


def neighbour_mean(X, adj):
    """Average of X over each sensor's neighbours, skipping missing (NaN) values.

    X:   (T, N) array
    adj: (N, N) matrix from adjacency()
    A sensor with no valid neighbour at a time step gets NaN.
    """
    valid = ~np.isnan(X)
    total = np.nan_to_num(X) @ adj.T              # sum of neighbour values (missing counted as 0)
    count = valid.astype(float) @ adj.T           # how many neighbours had a valid value
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(count > 0, total / count, np.nan)


def estimate_lanes(d, bounds):
    """Estimate the number of lanes at each sensor, from TRAINING data only.

    For a loop detector:  flow = lanes x (occupancy / effective length) x speed
    so                    lanes = flow x effective length / (occupancy x speed)
    We take the median over time, which is robust to noisy readings.
    """
    start, end = bounds
    with np.errstate(all="ignore"):
        lanes_t = d["q"] * L_EFF_MILES / (d["occ"] * d["speed"])
        return np.nanmedian(lanes_t[start:end], axis=0)


def quality_flags(d, graph, lanes, stuck_pct=20.0, lane_range=(1.5, 6.0)):
    """Flag suspicious data found in the EDA (fixes 2 and 3).

    duplicate_edge[e] = True if the two sensors of road segment e report IDENTICAL flow,
        occupancy and speed for all 59 days. PeMS copied one sensor into the other, so the
        pair carries no independent information. These segments are left out of the
        conservation metrics (otherwise they would look perfectly "physical" for free).

    unreliable_sensor[n] = True if the estimated lane count is implausible, or the flow value
        stays exactly the same from one step to the next more than `stuck_pct` % of the time
        (a stuck or filled-in sensor). These sensors are KEPT for training; results are
        reported with and without them.
    """
    i, j = graph["up"], graph["down"]
    x = np.stack([d["flow"], d["occ"], d["speed"]], axis=-1)
    duplicate_edge = np.array([np.array_equal(x[:, a], x[:, b]) for a, b in zip(i, j)])

    stuck = 100 * (np.diff(d["flow"], axis=0) == 0).mean(axis=0)
    bad_lanes = (lanes < lane_range[0]) | (lanes > lane_range[1])
    unreliable = (stuck > stuck_pct) | bad_lanes
    return dict(duplicate_edge=duplicate_edge, unreliable_sensor=unreliable)
