# rfPGA1.1: SCR Ground-Motion Model

rfPGA1.1 predicts the larger of the two recorded horizontal component peak
ground accelerations (PGA), in percent g (%g). It uses a random forest with
extremely randomized splits for research on ground motions in stable
continental regions.

- [Prediction guide and evaluation](rfPGA1.1/README.md)
- [Download the fitted R model](rfPGA1.1/rfPGA1.1_FULL.rds)
- [Example prediction inputs](rfPGA1.1/example_inputs.csv)
- [Evaluation and Lisbon scenario summaries](rfPGA1.1/results)

With R and the `ranger` package installed, run from the repository root:

```sh
Rscript rfPGA1.1/predict.R rfPGA1.1/example_inputs.csv rfPGA1.1_example_predictions.csv
```

The MIT licence covers the repository's source code and software documentation.
It does not grant rights to redistribute the underlying ESM or IPMA recordings.

## Citation

If you use rfPGA1.1 in your research, please cite the published article.

da Silva Costa, Ó., Menezes, R., Silva, A., & Reis, P. M. (2027).
Machine-learning-based urban seismic shaking scenarios for disaster preparedness
in stable continental regions: Application to Lisbon city.
*International Journal of Disaster Risk Reduction, 148*, 106624.
[https://doi.org/10.1016/j.ijdrr.2026.106624](https://doi.org/10.1016/j.ijdrr.2026.106624)
