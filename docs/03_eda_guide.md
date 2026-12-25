# Initial EDA with ydata-profiling: how to read the reports

Code: `src/eda_profiling.py` (run from `src/`: `python eda_profiling.py ../../PEMS04.npz ../../PEMS04.csv ../eda`).
Needs `pip install ydata-profiling "setuptools<81"` (the second package fixes a missing `pkg_resources` import on Python 3.13).
Set `YDATA_PROFILING_NO_ANALYTICS=True` to stop the library sending usage statistics.

## Why three reports, not one
ydata-profiling expects a flat table: one row per observation, one column per variable. PEMS04 is a 3-D array (time × sensor × channel), which would become 921 columns if flattened naively, and the report would be unreadable. So the data is reshaped into three tidy tables, each answering a different question:

| Report | One row is | Rows | Question it answers |
|---|---|---|---|
| `readings_profile.html` | one sensor at one 5-minute step | 300,000 (random sample of 5.2 M, seed 0) | What do the traffic variables look like, and how do they relate? |
| `sensors_profile.html` | one sensor | 307 | How different are the sensors, and which ones are unreliable? |
| `segments_profile.html` | one road segment (graph edge) | 340 | Is the graph consistent with traffic physics? |

The sample in the readings report is random, so distributions and correlations are representative, but the timeline is not continuous. Time patterns are better seen with the `hour` and `day_of_week` columns.

In each report, start with **Overview → Alerts**, then open **Variables**, then **Correlations** (also **Interactions** for scatter plots, e.g. occupancy against speed).

## What to look for, and what I found

### Readings
- **flow_veh_per_5min** has a spike at 0: these are missing readings (`flow_missing` = True, about 1.6%). `density_veh_per_mile` is empty (missing) at exactly those rows, which is how the pipeline handles them.
- **speed_mph** is strongly left-skewed: most readings are near 65 mph, with a long tail of slow, congested readings.
- **Correlations**: flow and density have a rank correlation of 0.99. That is what free-flow traffic looks like (density ≈ flow / constant speed). It confirms that most of the data is free flow, so the congested part of the fundamental diagram has little data.
- **day_of_week**: Sunday is the lowest (179 veh / 5 min), Friday the highest (229). Monday is low partly because of New Year's Day.

### Sensors
- **missing_pct**: median 0.01%, but a handful of sensors have up to 38%. **longest_gap_hours** goes up to 34 hours.
- **unchanged_flow_pct**: 9 sensors repeat the previous value more than 20% of the time. These are probably stuck or imputed.
- **estimated_lanes**: median 3.6. Eight sensors are below 1.5 and nine above 6. Those are likely calibration problems, not real roads.
- **FD parameters**: free-flow speed is stable (58 to 72 mph). The wave speed and jam density vary much more. 18 sensors have w < 5 mph and 9 have w > 30 mph, and 7 have jam density above 1500 veh/mile, which is physically impossible. All of these are sensors that fitted their own wave speed from few or noisy congested points. **This is an issue to fix before the FD loss is used** (see below).

### Segments
- **flow_correlation**: median 0.90; neighbouring sensors move together.
- **mean_flow_ratio_down_over_up**: median 1.00, but it ranges from 0.16 to 5.2. That is the unobserved on- and off-ramp flow.
- **upstream_leads_downstream**: True for 80% of segments, supporting the assumption that edges point downstream.
- **New finding:** 10 segments (15 sensors) have **exactly identical** flow, occupancy and speed at both ends for all 59 days, although the sensors are 270 to 560 m apart. Real sensors never agree perfectly. PeMS has copied one sensor's data into another (imputation). These sensors carry no independent information, and their conservation residual is trivially perfect.

## Changes this suggests for the pipeline (for your approval)
1. **FD fit:** use a sensor's own wave speed only if it lies in a plausible band (about 5 to 30 mph); otherwise use the network median. Cap jam density at a physical limit (about 250 veh/mile per lane × estimated lanes).
2. **Duplicated sensors:** keep them as model inputs, but exclude the 10 identical segments from the conservation metrics, and report how many test errors come from these 15 sensors.
3. **Unreliable sensors** (implausible lane estimates, more than 20% stuck values): flag them in a list, so we can report results with and without them. We do not delete them, because the PEMS04 literature uses all 307 sensors and we want comparable numbers.
