# HTM effect of perovskite solar cell performance
This repository contains the database and code for **Data-driven analysis of hole-transporting materials for perovskite solar cells performance** by *M del Cueto*, *K Rawski-Furman*, *J Aragó* , *E Ortí* and *A Troisi*

---

## Prerequisites

The necessary packages (with the tested versions with Python 3.8.10) are specified in the file requirements.txt. These packages can be installed with pip:

```
pip3 install -r requirements.txt
```

---

## Contents


- **database_heterogeneous.csv**: file containing the data for all HTM for all perovskite families and device architectures

- **database_homogeneous.csv**: file containing the data of HTMs with a MAPbX3 perovskite and mesoporous architecture

- **htms_PCE_predictor.py**: code to perform the ML predictions

- **plot_fig4**: directory containing all files to reproduce Figure 4 of the manuscript

- **plot_fig6**: directory containing all files to reproduce Figure 6 of the manuscript

---

## Usage and examples

- The directories *plot_fig4* and *plot_fig6* contain the input files with the necessary information to reproduce Figure 4 and Figure 6, respectively. To do this, in each directory simply run:

```
python htms_PCE_predictor.py
```

This will generate a .png file with the results in: *Figure.png*

---

## Check reproduction of the paper

From the repository root, using the Python environment with the requirements installed:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -v
```

The development requirements add pytest. The two tests run the original Figure 4
and Figure 6 configurations, including leave-one-out cross-validation, with only
plot generation disabled. They do not optimize hyperparameters or write figures.
The complete check takes about two minutes in the current Python 3.12 environment.

The reference data in `tests/data/exp-vs-predicted-pce-heterogeneous.csv` and `exp-vs-predicted-pce-homogeneous.csv` are transcribed from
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
0.01 to accommodate independently rounded published and printed results; RMSE
allows 0.055 because the paper reports one decimal and the script prints two.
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
