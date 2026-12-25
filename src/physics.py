"""
physics.py - The traffic-physics pieces (LWR model) used by the PINN and by the evaluation.

Background (design document, Sections 2 and 3):
    The LWR model has two parts:
      1. Conservation of vehicles:   d(density)/dt + d(flow)/dx = 0
         "Cars are not created or destroyed on the road."
      2. Fundamental diagram (FD):   flow = Q(density)
         "In equilibrium, flow is a fixed function of density."

    We cannot use the continuous equation directly (the road network has junctions, sensors are
    ~0.4 km apart, data is every 5 minutes, and on/off-ramps are not measured). So we use:

      * The COUNTING form of conservation on each road segment (edge i -> j of length L):
            change in cars on the segment = cars in at i - cars out at j + net ramp flow
            L * (rho_bar(t+1) - rho_bar(t)) = dt * (q_i(t+1) - q_j(t+1)) + dt * r(t+1)
        where rho_bar is the average density of the two end sensors.
        Whatever does not balance is the RESIDUAL R (in vehicles per 5 minutes).

      * A typical ramp flow r for each segment, time of day and day type, learned from the
        TRAINING data only ("conservation with an empirical source term").

      * A triangle-shaped FD per sensor:  Q(rho) = min(vf * rho,  w * (rho_jam - rho))
            vf      = free-flow speed (mph)
            w       = speed at which congestion waves travel backwards (mph)
            rho_jam = jam density (vehicles per mile, all lanes)

    The residual functions use only indexing and + - * /, so the same code works on NumPy arrays
    (evaluation) and on PyTorch tensors (the PINN loss, later).
"""
import warnings
import numpy as np
from data import DT_HOURS

SLOTS_PER_BIN = 3            # ramp profiles use 15-minute bins (3 x 5-minute steps)


def conservation_residual(rho_t, rho_t1, q_t1, graph, ramp_t1):
    """Vehicle-balance residual on every road segment over one 5-minute step.

    rho_t   : density at time t        (..., N sensors)   veh/mile
    rho_t1  : density at time t+1      (..., N)           veh/mile
    q_t1    : flow during step t+1     (..., N)           veh/hour
    ramp_t1 : net ramp flow            (..., E segments)  veh/hour  (or 0 for "no ramps")
    returns : residual R               (..., E)           vehicles per 5 minutes
              R = 0 means vehicles are perfectly conserved on that segment.
    """
    i, j, L = graph["up"], graph["down"], graph["length"]
    rho_bar_t1 = (rho_t1[..., i] + rho_t1[..., j]) / 2
    rho_bar_t = (rho_t[..., i] + rho_t[..., j]) / 2
    storage_change = L * (rho_bar_t1 - rho_bar_t)              # change in vehicles on the segment
    net_inflow = DT_HOURS * (q_t1[..., i] - q_t1[..., j])      # vehicles in minus vehicles out
    ramps = DT_HOURS * ramp_t1                                 # vehicles from on/off-ramps
    return storage_change - net_inflow - ramps


def fit_ramp_profiles(rho, q, graph, tod, weekend, bounds):
    """Estimate the typical net ramp flow r (veh/h) on each segment, from TRAINING data only.

    Setting R = 0 in the balance and solving for r gives:
        r = L * d(rho_bar)/dt - (q_i - q_j)
    We average this over all training days, separately for each 15-minute slot of the day and
    for weekdays / weekends.

    returns an array (2, 96, E): [day type (0 weekday, 1 weekend), 15-min bin, segment].
    Bins with no valid data get 0.
    """
    start, end = bounds
    i, j, L = graph["up"], graph["down"], graph["length"]
    rho_bar = (rho[:, i] + rho[:, j]) / 2
    r = L * (rho_bar[start + 1:end] - rho_bar[start:end - 1]) / DT_HOURS \
        - (q[start + 1:end, i] - q[start + 1:end, j])                    # (time, E)
    bins = tod[start + 1:end] // SLOTS_PER_BIN
    day_type = weekend[start + 1:end]

    n_bins = 288 // SLOTS_PER_BIN
    profiles = np.zeros((2, n_bins, len(i)))
    for d in (0, 1):
        for b in range(n_bins):
            rows = r[(day_type == d) & (bins == b)]
            if len(rows):
                with warnings.catch_warnings():       # segment with no valid data in a bin -> 0
                    warnings.simplefilter("ignore", RuntimeWarning)
                    profiles[d, b] = np.nan_to_num(np.nanmean(rows, axis=0))
    return profiles


def ramp_at(profiles, tod, weekend):
    """Look up the ramp flow for given time steps. tod/weekend can be any shape;
    the result has that shape plus a last axis of E segments."""
    return profiles[weekend, tod // SLOTS_PER_BIN]


def fit_fundamental_diagrams(rho, q, speed, bounds, lanes, min_congested=50,
                             w_range=(5.0, 30.0), jam_per_lane=250.0):
    """Fit a triangular FD to every sensor, using TRAINING data only.

    Step by step, for each sensor:
      vf    = median speed when traffic is light (density below the sensor's median density)
      C     = capacity = 99th percentile of flow (the highest flow it really carries)
      rho_c = C / vf = critical density, where free flow turns into congestion
      w     = median of (C - q) / (rho - rho_c) over congested samples (rho > 1.2 * rho_c).
              The sensor keeps its own w only if it has at least `min_congested` such samples
              AND w is between 5 and 30 mph (EDA fix 1). Otherwise it uses the network median.
      rho_jam = rho_c + C / w, but at most 250 veh/mile per lane (EDA fix 1). If we cap it,
              w is recomputed so the triangle still passes through the point (rho_c, C).
    """
    start, end = bounds
    R, Q, V = rho[start:end], q[start:end], speed[start:end]
    N = R.shape[1]
    vf, C, w = np.zeros(N), np.zeros(N), np.full(N, np.nan)

    for n in range(N):
        ok = ~np.isnan(R[:, n])
        r, qq, v = R[ok, n], Q[ok, n], V[ok, n]
        vf[n] = np.median(v[r < np.median(r)])
        C[n] = np.percentile(qq, 99)
        rc = C[n] / vf[n]
        congested = r > 1.2 * rc
        if congested.sum() >= min_congested:
            w[n] = np.median((C[n] - qq[congested]) / (r[congested] - rc))

    own_w = ~np.isnan(w) & (w >= w_range[0]) & (w <= w_range[1])
    w = np.where(own_w, w, np.median(w[own_w]))
    rho_c = C / vf
    jam_cap = jam_per_lane * np.clip(lanes, 1, 6)
    rho_jam = np.minimum(rho_c + C / w, jam_cap)
    w = C / (rho_jam - rho_c)
    return dict(vf=vf, C=C, w=w, rho_c=rho_c, rho_jam=rho_jam, own_w=own_w)


def fd_flow(rho, fd):
    """Equilibrium flow predicted by the FD for a given density (veh/h)."""
    free = fd["vf"] * rho
    congested = fd["w"] * (fd["rho_jam"] - rho)
    return np.minimum(free, congested)


def fd_residual(q, rho, fd):
    """How far an observed or predicted (flow, density) pair is from the FD,
    as a fraction of the sensor's capacity. 0 = exactly on the curve."""
    return (q - fd_flow(rho, fd)) / fd["C"]
