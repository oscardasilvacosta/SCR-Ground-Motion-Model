# rfPGA1.1

rfPGA1.1 predicts the larger of the two as-recorded horizontal component PGAs in
percent g (%g). This is not RotD100 or RotD50. The model uses a random forest
with extremely randomized splits and does not directly use absolute source
or station coordinates as predictors.

## Run a Prediction

Use the reference environment, R 4.4.2 and ranger 0.17.0. From the repository root:

```sh
Rscript rfPGA1.1/predict.R rfPGA1.1/example_inputs.csv rfPGA1.1_example_predictions.csv
```

The example rows are synthetic. Replace them with your prepared site inputs
while retaining the headers. The output column `predicted_PGA_pctg` is already
in %g. The [fitted model](rfPGA1.1_FULL.rds) contains the original fitted trees
and inference metadata. The export removes the training call and other
fit-only fields; it does not refit the forest.
Run `Rscript rfPGA1.1/test_prediction.R` for an installation check.

| CSV field | Definition |
|---|---|
| `Mw` | Moment magnitude |
| `event_depth_km` | Hypocentral depth (km) |
| `hypocentral_distance_km` | Hypocentral distance (km) |
| `vs30_m_s` | Vs30 (m/s) |
| `forward_sin` | **Cosine** of the initial event-to-site bearing, measured clockwise from north. The historical field name is retained for compatibility. North = 1, east = 0, south = -1. |
| `is_SCR` | SCR indicator: 1 for SCR and 0 for the other modelling group. The legacy ESM UNK label does not independently establish a non-SCR setting. |
| `fault_mechanism` | `NF`, `TF`, `SS`, `O`, or `U`. The script encodes the category into the five fitted flags. |
| `Rrup_km`, `Rjb_km` | Shortest distance to the finite rupture and shortest horizontal distance to its surface projection (km). Supply both or leave both blank. |

The point-source hypocentral distance convention is `sqrt(Re^2 + depth^2)`,
with great-circle `Re` and Earth radius 6,371.0088 km. The static inputs in the
earlier XGB2.9G directories do not by themselves define an rfPGA1.1 event.

## Finite-Fault Distance Inputs

Where available, rupture distance (Rrup) and Joyner-Boore distance (RJB) were
included to characterise source-to-site geometry relative to the finite
rupture, which is particularly relevant for large earthquakes. Valid pairs
were available for 2,435 recordings from 66 earthquakes, or 25.5% of the
9,553-recording dataset. For the other 7,118 recordings, both distances were
coded as -1 to indicate that a usable pair was unavailable. The same encoding
was used for training and prediction. It allows the regression trees to
distinguish missing information from physical distances without imputing a
distance. At prediction time, supply both distances together or leave both
blank. Zero RJB is a valid supplied distance.

## Evaluation

| Test | R2 | MAE (%g) | RMSE (%g) |
|---|---:|---:|---:|
| Five-fold SCR development validation (3,766 out-of-fold predictions) | 0.715 | 0.871 | 2.505 |
| Locked recording-level SCR test (665 recordings) | 0.759 | 0.732 | 2.029 |
| Strict whole-earthquake validation (mean of 50 splits; all RF test cases) | 0.669 | 1.041 | 2.630 |
| Strict whole-earthquake validation (mean of 50 splits; screened, matched GMPE subset) | 0.713 | 1.693 | 3.335 |
| Independent SCR events (78 recordings shared by all five configurations) | 0.228 | 2.327 | 4.011 |
| Independent SCR events (96 RF predictions, including Palermo) | 0.231 | 2.089 | 3.660 |

R2 is squared Pearson correlation. The recording-level test can share
earthquakes with training. The strict splits exclude all records from the
withheld earthquakes when fitting each RF. The published GMPEs are not
necessarily independent of those earthquakes.

The main GMPE tables use the **original, native horizontal-component
predictions**, not the harmonized sensitivity values. Differences in PGA
definition contribute to the errors and should not be attributed solely to
model performance. The five-GMPE combination and Kotha 2020 were not evaluated
for the deep Palermo event in the independent comparison; the common
78-recording benchmark excludes those 18 observations from every model.

See the [aggregate evaluation](results/evaluation_metrics.csv),
[locked-test bootstrap intervals](results/heldout_bootstrap_intervals.csv),
[native whole-earthquake benchmark](results/whole_earthquake_native_GMPE_metrics.csv),
[native independent-event benchmark](results/independent_native_GMPE_metrics.csv),
and [Lisbon scenario summary](results/scenario_PGA_summary.csv), which compares
rfPGA1.1 point predictions with native GMPE P50 fields. Scenario H (Mw 8.7)
is outside the fitted magnitude range and is illustrative only.

## Reproducibility and Limits

The full forest used 560 trees, seven candidate predictors per node, four
random thresholds per candidate, a 0.70 sample fraction without replacement,
minimum node size 5, and maximum depth 16. The exact processed ESM/IPMA
database, observation-level forecasts, and third-party figures are not
distributed in this release. The upstream ESM flatfile has
[DOI 10.13127/esm/flatfile.1.0](https://doi.org/10.13127/esm/flatfile.1.0).
The older Zenodo link in this repository is not an rfPGA1.1 download.

The observed magnitude range is Mw 4.5-7.6. Coverage is sparse in parts of
the joint predictor space even within these limits. This is a research model,
not a certified engineering-design or hazard tool.
