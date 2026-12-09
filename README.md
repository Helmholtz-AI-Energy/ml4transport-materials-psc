# HTM effect of perovskite solar cell performance
This repository contains the database and code for **Data-driven analysis of hole-transporting materials for perovskite solar cells performance** by *M del Cueto*, *K Rawski-Furman*, *J Aragó* , *E Ortí* and *A Troisi*

---

## Prerequisites

Use Python 3.12, the current tested environment. The upstream reproduction used
Python 3.8.10; dependencies are listed in `pyproject.toml` and can be installed
with pip:

```
pip install .
```

---

## Contents


- **data/database_heterogeneous.csv**: file containing the data for all HTM for all perovskite families and device architectures

- **data/database_homogeneous.csv**: file containing the data of HTMs with a MAPbX3 perovskite and mesoporous architecture

- **psc_transport_ml/htms_pce_predictor.py**: TOML-driven CLI and Python workflow
- **psc_transport_ml/config.py** and **data.py**: settings, CSV loading, feature assembly, and splitting
- **psc_transport_ml/models.py** and **kernels.py**: estimator construction and HTM similarity functions
- **psc_transport_ml/optimization.py** and **evaluation.py**: tuning and prediction assessment

- **examples/plot_fig4**: directory containing all files to reproduce Figure 4 of the manuscript

- **examples/plot_fig6**: directory containing all files to reproduce Figure 6 of the manuscript

---

## Usage and examples

From the repository root, reproduce either figure using the corresponding configuration:

```bash
python -m psc_transport_ml.htms_pce_predictor examples/plot_fig4/input_htms_PCE_predictor.toml
python -m psc_transport_ml.htms_pce_predictor examples/plot_fig6/input_htms_PCE_predictor.toml
```

Each command writes `Figure.png` in the working directory.

The Python API returns full-precision predictions and metrics:

```python
from psc_transport_ml.htms_pce_predictor import main

result = main("examples/plot_fig6/input_htms_PCE_predictor.toml", print_plots=False)
result["cv"]["metrics"]["rmse"]
if result["test"] is not None:
    result["test"]["device_ids"]
    result["test"]["observed"]
    result["test"]["predicted"]
    result["test"]["metrics"]["pearson_r"]
result["hyperparameters"]
```

`main()` returns a plain dictionary with `hyperparameters`, `cv`, and `test` keys.
It contains CV results and optional test results, each with device IDs,
observed and predicted PCE, RMSE, Pearson and Spearman correlations, and median
absolute error. `result["test"]` is `None` when `test_proportion = 0.0`. Printed output
is retained; `print_plots=None` (the default) follows the input configuration.
CSV paths still resolve relative to the working directory.

`pce_bin_edge_count` sets the number of PCE bin edges used for stratifying the
train/test split. It defaults to 7 for paper reproduction; changing it can change
which devices enter the test set. It is unused when `test_proportion = 0.0`.

Set `fingerprint_length` in the TOML configuration to the number of bits in each
stored fingerprint (default: 2048). The data must already contain fingerprints
of that length; this setting does not generate new fingerprints. Entries must
be exactly 0 or 1, including when written as `0.0` or `1.0`.

To create TOML copies of the legacy configurations:

```bash
python scripts/convert_config.py examples/plot_fig4/input_htms_PCE_predictor.inp examples/plot_fig6/input_htms_PCE_predictor.inp
```

The helper writes a `.toml` file beside each input, lowercasing option names and
retaining values. Python tuples become arrays and comments are omitted. Existing
outputs are not overwritten. The predictor reads the resulting `.toml` files.

---

## GPR baseline

Run the GPR baseline from the repository root:

```bash
python -m psc_transport_ml.htms_pce_predictor examples/gpr_baseline/input.toml
```

The example config uses these model settings:

```toml
ml = "GPR"
optimize_hyperparams = false
length_scale = 4.0
noise_variance = 0.1
```

This uses a fixed RBF covariance on the assembled features. Its length scale
is in preprocessed feature units, and its noise variance is in squared PCE
percentage points. Continuous descriptors are scaled inside each training fold
for GPR. KRR and kNN retain the original workflow's full-dataset scaling for
compatibility with the reproduction tests. The RBF baseline does not reuse the
paper's custom kernel. It is a starting point for experimentation.

When a test split is configured, the GPR result contains `test["latent_std"]`
and `test["predictive_std"]`. The latter includes the configured measurement
noise. These are model-based estimates and require calibration checks before
they are used to rank candidates.

---

## HTM comparison with the PSD kernel

From the repository root, run matched KRR and GPR on the Figure 6 split:

```bash
PYTHONPATH=. python scripts/compare_psd_kernel.py ./comparison-output
```

The script reports test errors and interval coverage and saves the GPR plot as a PNG and PDF.

---

## Optional Propulate tuning for HTM KRR

With an MPI runtime available, install the optional dependencies:

```bash
python -m pip install -e ".[propulate]"
```

Copy a Figure 6 TOML configuration and set or add these options:

```toml
optimize_hyperparams = true
optimizer = "propulate"
optimizer_seed = 2020
propulate_population = 10
propulate_evaluations = 20
```

Run the copy through the same module entry point. The Propulate backend currently
runs with one MPI rank and uses a fresh temporary checkpoint directory per search.
It shares the KRR parameter bounds and training-only CV objective with differential
evolution. Differential evolution remains the default and accepts
`optimizer_seed` and `diff_maxiter` for controlled comparisons.

After installing the `dev` and `propulate` extras, run the matched-budget Figure 6 test:

```bash
python -m pytest -q -rP tests/test_propulate_htm.py
```

The test holds the Figure 6 train/test split, five CV folds, and search bounds
fixed. Each backend scores 20 candidates, tuning `gamma_fp` and `alpha` while
holding the other weights fixed. The final held-out evaluation is separate.

One local run (Python 3.12, SciPy 1.12.0, Propulate 1.2.2, seed 2020):

| Optimizer | CV RMSE | Held-out RMSE |
| --- | ---: | ---: |
| Differential evolution | 2.9836 | 2.7268 |
| Propulate | 2.9751 | 2.7406 |

RMSE is in PCE percentage points. This small, single-seed check verifies the
integration and equal budget. Ranking the optimizers would require more runs.

---

## Check reproduction of the paper

From the repository root, using the Python environment with the requirements installed:

```bash
python -m pip install -e ".[dev]"
python -m pytest -v
```

The development requirements add pytest. The two paper-reproduction cases run the
original Figure 4 and Figure 6 configurations, including leave-one-out
cross-validation, with plot generation disabled through the Python API. They do
not optimize hyperparameters or write figures. A small additional test checks the
no-test-set result and scalar optimization objective. The complete check takes
about two minutes in the current Python 3.12 environment.

The reference data in `tests/data/table1.csv` and `table2.csv` are transcribed from
Tables 1 and 2 of [del Cueto et al., J. Phys. Chem. C (2022)](https://doi.org/10.1021/acs.jpcc.2c04725),
PDF page 5 (journal page 13057). They contain all 27 heterogeneous and 10 homogeneous
test devices. The tests check test-device IDs, experimental PCE, predicted PCE,
and CV prediction counts (242 and 90). They also check the CV/test RMSE and Pearson
correlations reported in Section 3 on journal pages 13056–13057:

| Figure | CV RMSE | Test RMSE | CV Pearson r | Test Pearson r |
| --- | --- | --- | --- | --- |
| 4 | 3.0 | 3.0 | 0.68 | 0.72 |
| 6 | 2.8 | 2.7 | 0.59 | 0.57 |

PCE and RMSE are in percentage points. The paper calls the leave-one-out CV
results “training” results. Predictions and correlations allow a difference of
0.01 and RMSE allows 0.055. These conservative tolerances are retained from the
original printed-output comparison to allow for publication rounding. Tests now
compare returned full-precision arrays and metrics directly, without parsing text.
A tiny floating-point margin is included at the tolerance boundaries.
These tests establish agreement at publication precision, not full-precision
numerical equivalence. Individual CV predictions are not supplied in these tables.

There is one device-ID discrepancy: Table 2 lists 134, but the homogeneous CSV
contains no 134. It contains 133 (HTM-40, mesoporous, PCE 16.6) instead. In the
heterogeneous CSV, 134 is TPP-SmeTAD with planar architecture and therefore outside
the homogeneous subset. The test explicitly maps published ID 134 to CSV ID 133
while leaving the transcribed table unchanged. This appears to be a paper/table
label discrepancy; the numerical predictions are checked independently.

Keep the reference values fixed when refactoring; changes to preprocessing or
model evaluation can legitimately change the results and should be assessed separately.

---

## License
**Authors**: Marcos del Cueto, Karol Rawski-Furman, Juan Aragó, Enrique Ortí and Alessandro Troisi

Licensed under the [MIT License](LICENSE)
