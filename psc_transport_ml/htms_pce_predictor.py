"""
Predict perovskite device power conversion efficiency (PCE).

Use the HTM Kernel Ridge Regression or k-Nearest-Neighbors workflow published in:

Del Cueto, M., Rawski-Furman, C., Arago, J., Orti, E., & Troisi, A. (2022).
Data-driven analysis of hole-transporting materials for perovskite solar cells
performance. The Journal of Physical Chemistry. C, Nanomaterials and Interfaces,
126(31), 13053. https://doi.org/10.1021/acs.jpcc.2c04725

Feature blocks are ordered as fingerprints, structural descriptors, perovskite
family, architecture, electronic descriptors, and additives. Preprocessing and
splitting retain the original paper-reproduction behavior.
"""

from __future__ import annotations

import math
import sys
import tomllib
from collections.abc import Callable
from pathlib import Path
from time import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import gridspec, ticker
from scipy.optimize import differential_evolution
from scipy.stats import pearsonr, spearmanr
from sklearn.kernel_ridge import KernelRidge
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import (
    KFold,
    LeaveOneOut,
    cross_val_predict,
    train_test_split,
)
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler

DEFAULT_FINGERPRINT_LENGTH = 2048


def main(input_config: str | Path, *, print_plots: bool | None = None) -> dict:
    """
    Run the configured preprocessing, fitting, and evaluation workflow.

    Parameters
    ----------
    input_config : str | Path
        Path to the TOML input configuration.
    print_plots : bool | None
        Override plot generation; None uses the configuration value.

    Returns
    -------
    dict
        Keys are "hyperparameters", "cv", and "test". Each prediction set contains
        "device_ids", "observed", "predicted", and "metrics". The test set is None
        when `test_proportion` is zero.
    """
    config = read_config(input_config)
    if not 0 <= config["test_proportion"] < 1:
        raise ValueError("test_proportion must satisfy 0 <= test_proportion < 1")

    gamma_fp = config["gamma_fp"]
    gamma_mol = config["gamma_mol"]
    gamma_type = config["gamma_type"]
    gamma_arch = config["gamma_arch"]
    gamma_dft = config["gamma_dft"]
    gamma_dope = config["gamma_dope"]

    fingerprint_columns = config["xcols_fp"]
    structural_columns = config["xcols_mol"]
    perovskite_family_columns = config["xcols_type"]
    architecture_columns = config["xcols_arch"]
    electronic_columns = config["xcols_dft"]
    additive_columns = config["xcols_dope"]
    target_columns = config["ycols"]

    if print_plots is None:
        print_plots = config["print_plots"]

    # Load data from csv file into dataframe.
    df = pd.read_csv(config["inp_csv_file"])

    # Assemble features and targets from the dataframe.
    features, targets = prepare_features_and_targets(
        df,
        fingerprint_columns,
        structural_columns,
        perovskite_family_columns,
        architecture_columns,
        electronic_columns,
        additive_columns,
        target_columns,
        fingerprint_length=config.get("fingerprint_length", DEFAULT_FINGERPRINT_LENGTH),
    )

    # Use all rows for cross-validation unless a test set is requested.
    features_cv, targets_cv, device_ids_cv = features, targets, df["No."].to_numpy()
    features_test = targets_test = device_ids_test = None
    if config["test_proportion"] > 0:
        # Stratify PCE using the configured edge count; the paper used seven.
        bin_edges = np.linspace(
            math.floor(targets.min()),
            math.ceil(targets.max()),
            config.get("pce_bin_edge_count", 7),
        )
        # Split features, targets, and IDs together to keep rows aligned.
        (
            features_cv,
            features_test,
            targets_cv,
            targets_test,
            device_ids_cv,
            device_ids_test,
        ) = train_test_split(
            features,
            targets,
            device_ids_cv,
            test_size=config["test_proportion"],
            random_state=2022,
            stratify=np.digitize(targets, bin_edges),
        )

    # Set bounds for hyperparams optimization
    bounds: list[list[float]] = []
    if gamma_fp > 0:
        bounds = bounds + [config["gamma_fp_lim"]]
    if gamma_mol > 0:
        bounds = bounds + [config["gamma_mol_lim"]]
    if gamma_type > 0:
        bounds = bounds + [config["gamma_type_lim"]]
    if gamma_arch > 0:
        bounds = bounds + [config["gamma_arch_lim"]]
    if gamma_dft > 0:
        bounds = bounds + [config["gamma_dft_lim"]]
    if gamma_dope > 0:
        bounds = bounds + [config["gamma_dope_lim"]]
    # kNN
    if config["ml"] == "kNN":
        all_hyperparams = {
            "gamma_fp": gamma_fp,
            "gamma_mol": gamma_mol,
            "gamma_type": gamma_type,
            "gamma_arch": gamma_arch,
            "gamma_dft": gamma_dft,
            "gamma_dope": gamma_dope,
            "neighbor_value": config["neighbors"][0],
        }
    # KRR
    elif config["ml"] == "KRR":
        all_hyperparams = {
            "gamma_fp": gamma_fp,
            "gamma_mol": gamma_mol,
            "gamma_type": gamma_type,
            "gamma_arch": gamma_arch,
            "gamma_dft": gamma_dft,
            "gamma_dope": gamma_dope,
            "alpha": config["alpha"],
        }
        bounds = bounds + [config["alpha_lim"]]
    # If not optimizing parameters
    if not config["optimize_hyperparams"]:
        final_call = True
        best_hyperparams = dict(all_hyperparams)
        result = evaluate_model(
            None,
            features_cv,
            features_test,
            targets_cv,
            targets_test,
            config["ml"],
            all_hyperparams,
            config["cv"],
            config["kfold"],
            fingerprint_columns,
            structural_columns,
            perovskite_family_columns,
            architecture_columns,
            electronic_columns,
            additive_columns,
            target_columns,
            final_call,
            print_plots,
            device_ids_cv,
            device_ids_test,
        )
    # If optimizing parameters
    elif config["optimize_hyperparams"]:
        final_call = False
        # kNN
        if config["ml"] == "kNN":
            for k in config["neighbors"]:
                print("Start k=", k)
                all_hyperparams["neighbor_value"] = k
                if (
                    (
                        gamma_fp > 0
                        and gamma_mol == 0
                        and gamma_type == 0
                        and gamma_arch == 0
                        and gamma_dft == 0
                        and gamma_dope == 0
                    )
                    or (
                        gamma_fp == 0
                        and gamma_mol > 0
                        and gamma_type == 0
                        and gamma_arch == 0
                        and gamma_dft == 0
                        and gamma_dope == 0
                    )
                    or (
                        gamma_fp == 0
                        and gamma_mol == 0
                        and gamma_type > 0
                        and gamma_arch == 0
                        and gamma_dft == 0
                        and gamma_dope == 0
                    )
                    or (
                        gamma_fp == 0
                        and gamma_mol == 0
                        and gamma_type == 0
                        and gamma_arch > 0
                        and gamma_dft == 0
                        and gamma_dope == 0
                    )
                    or (
                        gamma_fp == 0
                        and gamma_mol == 0
                        and gamma_type == 0
                        and gamma_arch == 0
                        and gamma_dft > 0
                        and gamma_dope == 0
                    )
                    or (
                        gamma_fp == 0
                        and gamma_mol == 0
                        and gamma_type == 0
                        and gamma_arch == 0
                        and gamma_dft == 0
                        and gamma_dope > 0
                    )
                ):
                    rms = evaluate_model(
                        None,
                        features_cv,
                        features_test,
                        targets_cv,
                        targets_test,
                        config["ml"],
                        all_hyperparams,
                        config["cv"],
                        config["kfold"],
                        fingerprint_columns,
                        structural_columns,
                        perovskite_family_columns,
                        architecture_columns,
                        electronic_columns,
                        additive_columns,
                        target_columns,
                        final_call,
                        print_plots,
                        device_ids_cv,
                        device_ids_test,
                    )
                    opt_hyperparams = [
                        value
                        for name, value in all_hyperparams.items()
                        if name.startswith("gamma_") and value > 0
                    ]
                else:
                    mini_args = (
                        features_cv,
                        features_test,
                        targets_cv,
                        targets_test,
                        config["ml"],
                        all_hyperparams,
                        config["cv"],
                        config["kfold"],
                        fingerprint_columns,
                        structural_columns,
                        perovskite_family_columns,
                        architecture_columns,
                        electronic_columns,
                        additive_columns,
                        target_columns,
                        final_call,
                        print_plots,
                        device_ids_cv,
                        device_ids_test,
                    )
                    solver = differential_evolution(
                        evaluate_model,
                        bounds,
                        args=mini_args,
                        popsize=config["diff_popsize"],
                        tol=config["diff_tol"],
                        polish=False,
                        workers=config["ncpu"],
                        updating="deferred",
                    )
                    opt_hyperparams = solver.features
                    rms = solver.fun
                assert isinstance(rms, float)
                if k == config["neighbors"][0]:
                    best_k = k
                    all_hyperparams["neighbor_value"] = best_k
                    best_rms = rms
                    best_hyperparams = dict(all_hyperparams)
                    counter_input = 0
                    for i in [
                        "gamma_fp",
                        "gamma_mol",
                        "gamma_type",
                        "gamma_arch",
                        "gamma_dft",
                        "gamma_dope",
                    ]:
                        if best_hyperparams[i] > 0:
                            best_hyperparams[i] = opt_hyperparams[counter_input]
                            counter_input = counter_input + 1
                elif rms < best_rms:
                    best_k = k
                    all_hyperparams["neighbor_value"] = best_k
                    best_hyperparams["neighbor_value"] = best_k
                    best_rms = rms
                    counter_input = 0
                    for i in [
                        "gamma_fp",
                        "gamma_mol",
                        "gamma_type",
                        "gamma_arch",
                        "gamma_dft",
                        "gamma_dope",
                    ]:
                        if best_hyperparams[i] > 0:
                            best_hyperparams[i] = opt_hyperparams[counter_input]
                            counter_input = counter_input + 1
                    print(best_hyperparams)
        # KRR
        elif config["ml"] == "KRR":
            # call differential evolution algorithm
            initial_hyperparams = dict(all_hyperparams)
            mini_args = (
                features_cv,
                features_test,
                targets_cv,
                targets_test,
                config["ml"],
                all_hyperparams,
                config["cv"],
                config["kfold"],
                fingerprint_columns,
                structural_columns,
                perovskite_family_columns,
                architecture_columns,
                electronic_columns,
                additive_columns,
                target_columns,
                final_call,
                print_plots,
                device_ids_cv,
                device_ids_test,
            )
            solver = differential_evolution(
                evaluate_model,
                bounds,
                args=mini_args,
                popsize=config["diff_popsize"],
                tol=config["diff_tol"],
                polish=False,
                workers=config["ncpu"],
                updating="deferred",
            )
            opt_hyperparams = solver.features
            best_hyperparams = dict(initial_hyperparams)
            counter_input = 0
            for i in [
                "gamma_fp",
                "gamma_mol",
                "gamma_type",
                "gamma_arch",
                "gamma_dft",
                "gamma_dope",
                "alpha",
            ]:
                if best_hyperparams[i] > 0:
                    print("overwrite", i, "with:", opt_hyperparams[counter_input])
                    best_hyperparams[i] = opt_hyperparams[counter_input]
                    counter_input = counter_input + 1
        # Once optimized hyperparams are found, do final calculation using those values
        final_call = True
        print("###############################################")
        print("Doing final call with optimized hyperparameters")
        print("###############################################")
        result = evaluate_model(
            None,
            features_cv,
            features_test,
            targets_cv,
            targets_test,
            config["ml"],
            best_hyperparams,
            config["cv"],
            config["kfold"],
            fingerprint_columns,
            structural_columns,
            perovskite_family_columns,
            architecture_columns,
            electronic_columns,
            additive_columns,
            target_columns,
            final_call,
            print_plots,
            device_ids_cv,
            device_ids_test,
        )
    assert isinstance(result, dict)
    return result


def read_config(input_config: str | Path) -> dict:
    """
    Read model settings from a TOML configuration file.

    Parameters
    ----------
    input_config : str | Path
        Path to the input configuration file.

    Returns
    -------
    dict
        Input configuration dictionary.
    """
    # Open input file and return config loaded from toml file.
    with Path(input_config).open("rb") as source:
        return tomllib.load(source)


def prepare_features_and_targets(
    df: pd.DataFrame,
    fingerprint_columns: list[str],
    structural_columns: list[str],
    perovskite_family_columns: list[str],
    architecture_columns: list[str],
    electronic_columns: list[str],
    additive_columns: list[str],
    target_columns: list[str],
    *,
    fingerprint_length: int = DEFAULT_FINGERPRINT_LENGTH,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Parse fingerprints and assemble the original standardized feature matrix.

    Parameters
    ----------
    df : pd.DataFrame
        Source dataset; left unchanged by preprocessing.
    fingerprint_columns : list[str]
        Fingerprint column names; the first column contains the stored bit vectors.
    structural_columns : list[str]
        Structural descriptor column names, in feature order.
    perovskite_family_columns : list[str]
        One-hot perovskite-family column names.
    architecture_columns : list[str]
        One-hot device-architecture column names.
    electronic_columns : list[str]
        Electronic descriptor column names, in feature order.
    additive_columns : list[str]
        Binary additive column names.
    target_columns : list[str]
        Target column names; the workflow expects a single PCE target.
    fingerprint_length : int, optional
        Expected number of bits per fingerprint; defaults to the paper's 2,048 bits.

    Returns
    -------
    features : np.ndarray
        Feature matrix ordered as fingerprint, structural descriptors, family,
        architecture, electronic descriptors, and additives.
    targets : np.ndarray
        One-dimensional numeric PCE target array.

    Raises
    ------
    ValueError
        If fingerprint_length is not positive, or a fingerprint has the wrong length
        or contains values other than 0 and 1.

    Notes
    -----
    Scaling is fitted on the full dataset to preserve the published workflow.
    """
    if fingerprint_length < 1:
        raise ValueError("fingerprint_length must be positive")

    # Remove literal quotes from CSV PCE values.
    targets = (
        df[target_columns].replace("'", "", regex=True).to_numpy(dtype=float).ravel()
    )

    # Check the numeric values before converting them to integer bits.
    fingerprints = []
    for row, value in enumerate(df[fingerprint_columns[0]]):
        try:
            fingerprint = [float(bit) for bit in value[1:-1].split(",")]
        except ValueError as error:
            raise ValueError(f"Row {row}: fingerprint values must be 0 or 1") from error
        if len(fingerprint) != fingerprint_length:
            raise ValueError(
                f"Row {row}: expected {fingerprint_length} fingerprint bits, "
                f"got {len(fingerprint)}"
            )
        if any(bit not in (0, 1) for bit in fingerprint):
            raise ValueError(f"Row {row}: fingerprint values must be 0 or 1")
        fingerprints.append([int(bit) for bit in fingerprint])

    # Fit on all rows to retain the paper's preprocessing; binary features stay unscaled.
    scaled_structural_features = StandardScaler().fit_transform(df[structural_columns])
    scaled_electronic_features = StandardScaler().fit_transform(df[electronic_columns])

    # The distance and kernel functions depend on this block order.
    features = np.column_stack(
        (
            fingerprints,
            scaled_structural_features,
            df[perovskite_family_columns].to_numpy(dtype=float),
            df[architecture_columns].to_numpy(dtype=float),
            scaled_electronic_features,
            df[additive_columns].to_numpy(dtype=float),
        )
    )
    return features, targets


def evaluate_model(
    hyperparams: np.ndarray | None,
    features_cv: np.ndarray,
    features_test: np.ndarray | None,
    targets_cv: np.ndarray,
    targets_test: np.ndarray | None,
    model_name: str,
    all_hyperparams: dict[str, float],
    cv_method: str,
    kfold: int,
    xcols_fp: list[str],
    xcols_mol: list[str],
    xcols_type: list[str],
    xcols_arch: list[str],
    xcols_dft: list[str],
    xcols_dope: list[str],
    ycols: list[str],
    final_call: bool,
    print_plots: bool,
    device_ids_cv: np.ndarray,
    device_ids_test: np.ndarray | None,
) -> float | dict:
    """Evaluate a candidate model or report its final predictions.

    Parameters
    ----------
    hyperparams : np.ndarray | None
        Candidate values for the optimized parameters, or None to use saved values.
    features_cv : np.ndarray
        Training features, with samples in rows.
    features_test : np.ndarray | None
        Held-out features, or None when no test set is requested.
    targets_cv : np.ndarray
        Training PCE values in percentage points.
    targets_test : np.ndarray | None
        Held-out PCE values, or None when no test set is requested.
    model_name : str
        Model selector: "KRR" or "kNN".
    all_hyperparams : dict[str, float]
        Kernel weights and model settings; candidate values update this dictionary.
    cv_method : str
        Cross-validation selector: "loo" or "kf".
    kfold : int
        Number of folds when cv_method is "kf".
    xcols_fp : list[str]
        Fingerprint column names; the first column contains the stored bit vectors.
    xcols_mol : list[str]
        Structural descriptor column names, in feature order.
    xcols_type : list[str]
        One-hot perovskite-family column names.
    xcols_arch : list[str]
        One-hot device-architecture column names.
    xcols_dft : list[str]
        Electronic descriptor column names, in feature order.
    xcols_dope : list[str]
        Binary additive column names.
    ycols : list[str]
        Target column names; the workflow expects a single PCE target.
    final_call : bool
        Whether to report individual predictions and optionally plot results.
    print_plots : bool
        Whether to save the final parity plot.
    device_ids_cv : np.ndarray
        Device IDs aligned with the training rows.
    device_ids_test : np.ndarray | None
        Device IDs aligned with held-out rows, if present.

    Returns
    -------
    float | dict
        CV RMSE during optimization (final_call=False), otherwise predictions,
        metrics, and a copy of the selected hyperparameters.
    """
    # Build ML objects
    # Update values of all_hyperparams depending on what values are given by diff_evol
    if hyperparams is not None:
        counter_input = 0
        for key in [
            "gamma_fp",
            "gamma_mol",
            "gamma_type",
            "gamma_arch",
            "gamma_dft",
            "gamma_dope",
        ]:
            if all_hyperparams[key] > 0:
                all_hyperparams[key] = hyperparams[counter_input]
                counter_input = counter_input + 1
        if model_name == "KRR":
            all_hyperparams["alpha"] = hyperparams[counter_input]
            counter_input = counter_input + 1
    # Set gamma values
    gamma_fp = all_hyperparams["gamma_fp"]
    if gamma_fp < 0:
        gamma_fp = -gamma_fp
    gamma_mol = all_hyperparams["gamma_mol"]
    if gamma_mol < 0:
        gamma_mol = -gamma_mol
    gamma_type = all_hyperparams["gamma_type"]
    if gamma_type < 0:
        gamma_type = -gamma_type
    gamma_arch = all_hyperparams["gamma_arch"]
    if gamma_arch < 0:
        gamma_arch = -gamma_arch
    gamma_dft = all_hyperparams["gamma_dft"]
    if gamma_dft < 0:
        gamma_dft = -gamma_dft
    gamma_dope = all_hyperparams["gamma_dope"]
    if gamma_dope < 0:
        gamma_dope = -gamma_dope
    # Negative value used to indicate that it is not optimized: return to positive value
    if model_name == "KRR":
        alpha = all_hyperparams["alpha"]
        if alpha < 0:
            alpha = -alpha

    if model_name == "kNN":
        neighbor_value = all_hyperparams["neighbor_value"]
        estimator = KNeighborsRegressor(
            n_neighbors=neighbor_value,
            weights="distance",
            metric=total_dist,
            algorithm="brute",
            metric_params={
                "gamma_fp": gamma_fp,
                "gamma_mol": gamma_mol,
                "gamma_type": gamma_type,
                "gamma_arch": gamma_arch,
                "gamma_dft": gamma_dft,
                "gamma_dope": gamma_dope,
                "xcols_fp": xcols_fp,
                "xcols_mol": xcols_mol,
                "xcols_type": xcols_type,
                "xcols_arch": xcols_arch,
                "xcols_dft": xcols_dft,
                "xcols_dope": xcols_dope,
            },
        )
    elif model_name == "KRR":
        estimator = KernelRidge(
            alpha=alpha,
            kernel=build_krr_kernel(),
            kernel_params={
                "gamma_fp": gamma_fp,
                "gamma_mol": gamma_mol,
                "gamma_type": gamma_type,
                "gamma_arch": gamma_arch,
                "gamma_dft": gamma_dft,
                "gamma_dope": gamma_dope,
                "xcols_fp": xcols_fp,
                "xcols_mol": xcols_mol,
                "xcols_type": xcols_type,
                "xcols_arch": xcols_arch,
                "xcols_dft": xcols_dft,
                "xcols_dope": xcols_dope,
            },
        )
    # If NOT final call
    if not final_call:
        # Predict values with k-fold / LOO cross-validation
        y_cv_real, y_cv_predicted = kf_loo_cv(
            features_cv, targets_cv, estimator, cv_method, kfold
        )
        # Predict test values
        if targets_test is None:
            y_test_real = None
            y_test_predicted = None
        else:
            assert features_test is not None
            y_test_real, y_test_predicted = test_set(
                features_cv, features_test, targets_cv, targets_test, estimator
            )
        # Get metrics
        cv_metrics, test_metrics = get_pred_errors(
            y_cv_real,
            y_cv_predicted,
            y_test_real,
            y_test_predicted,
            estimator,
            model_name,
        )
    # If final call
    elif final_call:
        y_test_real = None
        y_test_predicted = None
        labels_plot = ["Train"]
        y_cv_real, y_cv_predicted = kf_loo_cv(
            features_cv, targets_cv, estimator, cv_method, kfold
        )
        print("CV predictions")
        for i in range(len(y_cv_real)):
            print(
                f"PSC No.: {device_ids_cv[i]:4d}. Real PCE: {y_cv_real[i]:6.2f}. "
                f"Predicted PCE: {y_cv_predicted[i]:6.2f}"
            )
        # If there is test
        if targets_test is not None:
            assert features_test is not None and device_ids_test is not None
            labels_plot.append("Test")
            y_test_real, y_test_predicted = test_set(
                features_cv, features_test, targets_cv, targets_test, estimator
            )
            print("Test predictions")
            for i in range(len(y_test_real)):
                print(
                    f"PSC No.: {device_ids_test[i]:4d}. Real PCE: {y_test_real[i]:6.2f}. "
                    f"Predicted PCE: {y_test_predicted[i]:6.2f}"
                )
        print("")
        # Plot predictions
        if print_plots:
            plot(
                y_cv_real,
                y_cv_predicted,
                y_test_real,
                y_test_predicted,
                "Figure.png",
                labels_plot,
            )
        # Calculate rmse of predicted values
        cv_metrics, test_metrics = get_pred_errors(
            y_cv_real,
            y_cv_predicted,
            y_test_real,
            y_test_predicted,
            estimator,
            model_name,
        )
    assert cv_metrics is not None
    if not final_call:
        return cv_metrics["rmse"]
    cv_result = {
        "device_ids": device_ids_cv,
        "observed": y_cv_real,
        "predicted": y_cv_predicted,
        "metrics": cv_metrics,
    }
    test_result = None
    if y_test_real is not None:
        assert device_ids_test is not None and y_test_predicted is not None
        assert test_metrics is not None
        test_result = {
            "device_ids": device_ids_test,
            "observed": y_test_real,
            "predicted": y_test_predicted,
            "metrics": test_metrics,
        }
    return {
        "hyperparameters": all_hyperparams.copy(),
        "cv": cv_result,
        "test": test_result,
    }


def plot(
    x: np.ndarray,
    y: np.ndarray,
    x2: np.ndarray | None,
    y2: np.ndarray | None,
    plot_name: str | Path,
    labels_plot: list[str],
) -> None:
    """Save an experimental-versus-predicted PCE parity plot.

    Parameters
    ----------
    x : np.ndarray
        Observed CV PCE values in percentage points.
    y : np.ndarray
        Predicted CV PCE values in percentage points.
    x2 : np.ndarray | None
        Observed held-out PCE values, if present.
    y2 : np.ndarray | None
        Predicted held-out PCE values, if present.
    plot_name : str | Path
        Destination PNG path.
    labels_plot : list[str]
        Labels for the CV and optional test series.
    """
    # set up figure
    plt.figure()
    gs = gridspec.GridSpec(1, 1)
    ax = plt.subplot(gs[0])
    ax.tick_params(
        axis="both", which="major", direction="in", labelsize=8, pad=2, length=5
    )
    # calculate metrics of train set
    r, _ = pearsonr(x, y)
    rmse = math.sqrt(mean_squared_error(x, y))
    # set up max and min values of plot
    ma = np.max([x.max(), y.max()]) + 0.5
    mi = np.min([x.min(), y.min()]) - 0.5
    # options for plot_target_predictions
    ax.set_xlabel(r"Experimental PCE (%)", size=12, labelpad=2)
    ax.set_ylabel(r"Predicted PCE  (%)", size=12, labelpad=2)
    ax.set_xlim(mi, ma)
    ax.set_ylim(mi, ma)
    ax.set_aspect("equal")
    ax.annotate(
        f"{labels_plot[0]:>5s}: $r$ = {r:.2f}. $rmse$ = {rmse:.1f}%",
        xy=(0.03, 0.93),
        xycoords="axes fraction",
        size=12,
        color="C0",
    )
    # plot train data
    ax.plot(
        np.arange(mi, ma + 0.5, 0.5), np.arange(mi, ma + 0.5, 0.5), color="k", ls="--"
    )
    ax.scatter(x, y, color="C0")
    # plot test set data, if any
    if x2 is not None:
        assert y2 is not None
        r2, _ = pearsonr(x2, y2)
        rmse2 = math.sqrt(mean_squared_error(x2, y2))
        ax.scatter(x2, y2, color="C1")
        ax.annotate(
            f"{labels_plot[1]:>5s}: $r$ = {r2:.2f}. $rmse$ = {rmse2:.1f}%",
            xy=(0.03, 0.87),
            xycoords="axes fraction",
            size=12,
            color="C1",
        )
    # set up tick options
    xtickmaj = ticker.MaxNLocator(10)
    xtickmin = ticker.AutoMinorLocator(5)
    ytickmaj = ticker.MaxNLocator(10)
    ytickmin = ticker.AutoMinorLocator(5)
    ax.xaxis.set_major_locator(xtickmaj)
    ax.xaxis.set_minor_locator(xtickmin)
    ax.yaxis.set_major_locator(ytickmaj)
    ax.yaxis.set_minor_locator(ytickmin)
    ax.xaxis.set_ticks_position("both")
    ax.yaxis.set_ticks_position("both")
    ax.tick_params(
        axis="both", which="minor", direction="in", labelsize=20, pad=10, length=2
    )
    plt.savefig(plot_name, dpi=600, bbox_inches="tight")
    plt.close()


def kf_loo_cv(
    x: np.ndarray,
    y: np.ndarray,
    estimator: KernelRidge | KNeighborsRegressor,
    cv_method: str,
    kfold: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate out-of-fold predictions using the configured validation scheme.

    Parameters
    ----------
    x : np.ndarray
        Feature matrix with samples in rows.
    y : np.ndarray
        PCE targets in percentage points.
    estimator : KernelRidge | KNeighborsRegressor
        Configured scikit-learn regressor; test evaluation fits it in place.
    cv_method : str
        Cross-validation selector: "loo" or "kf".
    kfold : int
        Number of folds when cv_method is "kf".

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Observed and out-of-fold predicted PCE arrays in input row order.
    """
    # Assign cross-validation: k-fold or LOO (k-fold random state fixed now for reproducibility)
    if cv_method == "kf":
        cv = KFold(n_splits=kfold, shuffle=True, random_state=2020)
    elif cv_method == "loo":
        cv = LeaveOneOut()
    # calculate predicted values
    y_predicted = cross_val_predict(estimator, x, y, cv=cv)
    y_real = y
    y_real = np.array(y_real)
    y_predicted = np.array(y_predicted)
    return y_real, y_predicted


def test_set(
    features_cv: np.ndarray,
    features_test: np.ndarray,
    targets_cv: np.ndarray,
    targets_test: np.ndarray,
    estimator: KernelRidge | KNeighborsRegressor,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Fit on the training set and predict the held-out devices.

    Parameters
    ----------
    features_cv : np.ndarray
        Training features, with samples in rows.
    features_test : np.ndarray
        Held-out features, with samples in rows.
    targets_cv : np.ndarray
        Training PCE values in percentage points.
    targets_test : np.ndarray
        Held-out PCE values in percentage points.
    estimator : KernelRidge | KNeighborsRegressor
        Configured scikit-learn regressor; test evaluation fits it in place.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Observed and predicted held-out PCE arrays in input row order.
    """
    # Calculate predicted values.
    y_predicted = estimator.fit(features_cv, targets_cv).predict(features_test)
    y_real = np.array(targets_test)
    y_predicted = np.array(y_predicted)
    return y_real, y_predicted


def get_pred_errors(
    y_cv_real: np.ndarray | None,
    y_cv_predicted: np.ndarray | None,
    y_test_real: np.ndarray | None,
    y_test_predicted: np.ndarray | None,
    estimator: KernelRidge | KNeighborsRegressor,
    model_name: str,
) -> tuple[dict[str, float] | None, dict[str, float] | None]:
    """
    Calculate and print CV and held-out prediction metrics.

    Parameters
    ----------
    y_cv_real : np.ndarray | None
        Observed cross-validation PCE values, if present.
    y_cv_predicted : np.ndarray | None
        Out-of-fold predicted PCE values, if present.
    y_test_real : np.ndarray | None
        Observed held-out PCE values, if present.
    y_test_predicted : np.ndarray | None
        Predicted held-out PCE values, if present.
    estimator : KernelRidge | KNeighborsRegressor
        Configured scikit-learn regressor; test evaluation fits it in place.
    model_name : str
        Model selector: "KRR" or "kNN".

    Returns
    -------
    tuple[dict[str, float] | None, dict[str, float] | None]
        CV and held-out metrics at full precision. Missing sets return None,
        while their printed metrics retain the original zero placeholders.
    """
    rms_weights_order = 0
    # Calculate metrics validation set.
    if y_cv_real is None:
        r_cv = 0.0
        rho_cv = 0.0
        rms_cv = 0.0
        median_error_cv = 0.0
    else:
        assert y_cv_predicted is not None
        r_cv, _ = pearsonr(y_cv_real, y_cv_predicted)
        rho_cv, _ = spearmanr(y_cv_real, y_cv_predicted)
        weights = np.power(y_cv_real, rms_weights_order) / np.linalg.norm(
            np.square(y_cv_real)
        )
        rms_cv = math.sqrt(
            mean_squared_error(y_cv_real, y_cv_predicted, sample_weight=weights)
        )
        errors_cv = abs(y_cv_real - y_cv_predicted)
        median_error_cv = np.median(errors_cv)
    # Calculate metrics test set.
    if y_test_real is None:
        r_test = 0.0
        rho_test = 0.0
        rms_test = 0.0
        median_error_test = 0.0
    else:
        assert y_test_predicted is not None
        r_test, _ = pearsonr(y_test_real, y_test_predicted)
        rho_test, _ = spearmanr(y_test_real, y_test_predicted)
        weights = np.power(y_test_real, rms_weights_order) / np.linalg.norm(
            np.square(y_test_real)
        )
        rms_test = math.sqrt(
            mean_squared_error(y_test_real, y_test_predicted, sample_weight=weights)
        )
        errors_test = abs(y_test_real - y_test_predicted)
        median_error_test = np.median(errors_test)
    if model_name == "kNN":
        k = estimator.get_params()["n_neighbors"]
        gamma_fp = estimator.get_params()["metric_params"]["gamma_fp"]
        gamma_mol = estimator.get_params()["metric_params"]["gamma_mol"]
        gamma_type = estimator.get_params()["metric_params"]["gamma_type"]
        gamma_arch = estimator.get_params()["metric_params"]["gamma_arch"]
        gamma_dft = estimator.get_params()["metric_params"]["gamma_dft"]
        gamma_dope = estimator.get_params()["metric_params"]["gamma_dope"]
        print(
            f"k: {k:d}, gamma_fp: {gamma_fp:.6f}, gamma_mol: {gamma_mol:.6f}, "
            f"gamma_type: {gamma_type:.6f}, gamma_arch: {gamma_arch:.6f}, "
            f"gamma_dft: {gamma_dft:.6f}, gamma_dope: {gamma_dope:.6f}"
        )
        print(
            f"r_cv:   {r_cv:.2f}, rho_cv:   {rho_cv:.2f}, rmse_cv:   {rms_cv:.2f}, median_error_cv:   {median_error_cv:.2f}"
        )
        print(
            f"r_test: {r_test:.2f}, rho_test: {rho_test:.2f}, rmse_test: {rms_test:.2f}, median_error_test: {median_error_test:.2f}"
        )
        sys.stdout.flush()
    if model_name == "KRR":
        alpha = estimator.get_params()["alpha"]
        gamma_fp = estimator.get_params()["kernel_params"]["gamma_fp"]
        gamma_mol = estimator.get_params()["kernel_params"]["gamma_mol"]
        gamma_type = estimator.get_params()["kernel_params"]["gamma_type"]
        gamma_arch = estimator.get_params()["kernel_params"]["gamma_arch"]
        gamma_dft = estimator.get_params()["kernel_params"]["gamma_dft"]
        gamma_dope = estimator.get_params()["kernel_params"]["gamma_dope"]
        print(
            f"gamma_fp: {gamma_fp:.6f}, gamma_mol: {gamma_mol:.6f}, gamma_type: {gamma_type:.6f}, gamma_arch: {gamma_arch:.6f}, gamma_dft: {gamma_dft:.6f}, gamma_dope: {gamma_dope:.6f},alpha: {alpha:.6f}"
        )
        print(
            f"r_cv  : {r_cv:.2f}, rho_cv:   {rho_cv:.2f}, rmse_cv:   {rms_cv:.2f}, median_error_cv:   {median_error_cv:.2f}"
        )
        print(
            f"r_test: {r_test:.2f}, rho_test: {rho_test:.2f}, rmse_test: {rms_test:.2f}, median_error_test: {median_error_test:.2f}"
        )
        sys.stdout.flush()
    cv_metrics = None
    if y_cv_real is not None:
        cv_metrics = {
            "rmse": float(rms_cv),
            "pearson_r": float(r_cv),
            "spearman_r": float(rho_cv),
            "median_absolute_error": float(median_error_cv),
        }
    test_metrics = None
    if y_test_real is not None:
        test_metrics = {
            "rmse": float(rms_test),
            "pearson_r": float(r_test),
            "spearman_r": float(rho_test),
            "median_absolute_error": float(median_error_test),
        }
    return cv_metrics, test_metrics


def total_dist(
    x1: np.ndarray,
    x2: np.ndarray,
    gamma_fp: float,
    gamma_mol: float,
    gamma_type: float,
    gamma_arch: float,
    gamma_dft: float,
    gamma_dope: float,
    xcols_fp: list[str],
    xcols_mol: list[str],
    xcols_type: list[str],
    xcols_arch: list[str],
    xcols_dft: list[str],
    xcols_dope: list[str],
) -> float:
    """
    Calculate the weighted sum of distances across all six feature blocks.

    Parameters
    ----------
    x1 : np.ndarray
        First one-dimensional feature vector.
    x2 : np.ndarray
        Second one-dimensional feature vector.
    gamma_fp : float
        Weight of the fp feature block; zero disables its kernel factor.
    gamma_mol : float
        Weight of the mol feature block; zero disables its kernel factor.
    gamma_type : float
        Weight of the type feature block; zero disables its kernel factor.
    gamma_arch : float
        Weight of the arch feature block; zero disables its kernel factor.
    gamma_dft : float
        Weight of the dft feature block; zero disables its kernel factor.
    gamma_dope : float
        Weight of the dope feature block; zero disables its kernel factor.
    xcols_fp : list[str]
        Fingerprint column names; the first column contains the stored bit vectors.
    xcols_mol : list[str]
        Structural descriptor column names, in feature order.
    xcols_type : list[str]
        One-hot perovskite-family column names.
    xcols_arch : list[str]
        One-hot device-architecture column names.
    xcols_dft : list[str]
        Electronic descriptor column names, in feature order.
    xcols_dope : list[str]
        Binary additive column names.

    Returns
    -------
    float
        Weighted Tanimoto and Euclidean distance used by kNN.
    """
    # sanity check
    if x1.ndim != 1 or x2.ndim != 1:
        print("ERROR: Custom metric was expecting 1D vectors!")
        sys.exit()
    # All remaining columns belong to the fingerprint block.
    fingerprint_length = len(x1) - sum(
        len(columns)
        for columns in (xcols_mol, xcols_type, xcols_arch, xcols_dft, xcols_dope)
    )
    # Fingerprint Distance
    x1_fp = x1[0:fingerprint_length]
    x2_fp = x2[0:fingerprint_length]
    d_fp = tanimoto_dist(x1_fp, x2_fp)
    # Molecular Descriptors Distance
    x1_mol = x1[fingerprint_length : fingerprint_length + len(xcols_mol)]
    x2_mol = x2[fingerprint_length : fingerprint_length + len(xcols_mol)]
    d_mol = np.linalg.norm(x1_mol - x2_mol)
    # Perovskite Type Distance
    x1_type = x1[
        fingerprint_length + len(xcols_mol) : fingerprint_length
        + len(xcols_mol)
        + len(xcols_type)
    ]
    x2_type = x2[
        fingerprint_length + len(xcols_mol) : fingerprint_length
        + len(xcols_mol)
        + len(xcols_type)
    ]
    d_type = np.linalg.norm(x1_type - x2_type)
    # Perovskite Type Distance
    x1_arch = x1[
        fingerprint_length + len(xcols_mol) + len(xcols_type) : fingerprint_length
        + len(xcols_mol)
        + len(xcols_type)
        + len(xcols_arch)
    ]
    x2_arch = x2[
        fingerprint_length + len(xcols_mol) + len(xcols_type) : fingerprint_length
        + len(xcols_mol)
        + len(xcols_type)
        + len(xcols_arch)
    ]
    d_arch = np.linalg.norm(x1_arch - x2_arch)
    # DFT Descriptors Distance
    x1_dft = x1[
        fingerprint_length
        + len(xcols_mol)
        + len(xcols_type)
        + len(xcols_arch) : fingerprint_length
        + len(xcols_mol)
        + len(xcols_type)
        + len(xcols_arch)
        + len(xcols_dft)
    ]
    x2_dft = x2[
        fingerprint_length
        + len(xcols_mol)
        + len(xcols_type)
        + len(xcols_arch) : fingerprint_length
        + len(xcols_mol)
        + len(xcols_type)
        + len(xcols_arch)
        + len(xcols_dft)
    ]
    d_dft = np.linalg.norm(x1_dft - x2_dft)
    # Dopant Distance
    x1_dope = x1[
        fingerprint_length
        + len(xcols_mol)
        + len(xcols_type)
        + len(xcols_arch)
        + len(xcols_dft) : fingerprint_length
        + len(xcols_mol)
        + len(xcols_type)
        + len(xcols_arch)
        + len(xcols_dft)
        + len(xcols_dope)
    ]
    x2_dope = x2[
        fingerprint_length
        + len(xcols_mol)
        + len(xcols_type)
        + len(xcols_arch)
        + len(xcols_dft) : fingerprint_length
        + len(xcols_mol)
        + len(xcols_type)
        + len(xcols_arch)
        + len(xcols_dft)
        + len(xcols_dope)
    ]
    d_dope = np.linalg.norm(x1_dope - x2_dope)
    # Total Distance
    distance = (
        gamma_fp * d_fp
        + gamma_mol * d_mol
        + gamma_type * d_type
        + gamma_arch * d_arch
        + gamma_dft * d_dft
        + gamma_dope * d_dope
    )
    print(
        "TEST distances:",
        d_fp,
        d_mol,
        d_type,
        d_arch,
        d_dft,
        d_dope,
        ". Total:",
        distance,
    )
    return distance


def tanimoto_dist(x1: np.ndarray, x2: np.ndarray) -> float:
    """
    Calculate one minus Tanimoto similarity for two fingerprint vectors.

    Parameters
    ----------
    x1 : np.ndarray
        First one-dimensional feature vector.
    x2 : np.ndarray
        Second one-dimensional feature vector.

    Returns
    -------
    float
        Fingerprint distance; two all-zero fingerprints are undefined.
    """
    similarity = (np.dot(np.transpose(x1), x2)) / (
        np.dot(np.transpose(x1), x1)
        + np.dot(np.transpose(x2), x2)
        - np.dot(np.transpose(x1), x2)
    )
    distance = 1 - similarity
    return distance


def build_krr_kernel() -> Callable[..., float]:
    """Build the pairwise callable for the published product kernel.

    Returns
    -------
    Callable[..., float]
        Kernel callable accepted by scikit-learn KernelRidge.
    """

    def krr_kernel(
        x1: np.ndarray,
        x2: np.ndarray,
        gamma_fp: float,
        gamma_mol: float,
        gamma_type: float,
        gamma_arch: float,
        gamma_dft: float,
        gamma_dope: float,
        xcols_fp: list[str],
        xcols_mol: list[str],
        xcols_type: list[str],
        xcols_arch: list[str],
        xcols_dft: list[str],
        xcols_dope: list[str],
    ) -> float:
        """Calculate a product of exponential feature-block similarities.

        Parameters
        ----------
        x1 : np.ndarray
            First one-dimensional feature vector.
        x2 : np.ndarray
            Second one-dimensional feature vector.
        gamma_fp : float
            Weight of the fp feature block; zero disables its kernel factor.
        gamma_mol : float
            Weight of the mol feature block; zero disables its kernel factor.
        gamma_type : float
            Weight of the type feature block; zero disables its kernel factor.
        gamma_arch : float
            Weight of the arch feature block; zero disables its kernel factor.
        gamma_dft : float
            Weight of the dft feature block; zero disables its kernel factor.
        gamma_dope : float
            Weight of the dope feature block; zero disables its kernel factor.
        xcols_fp : list[str]
            Fingerprint column names; the first column contains the stored bit vectors.
        xcols_mol : list[str]
            Structural descriptor column names, in feature order.
        xcols_type : list[str]
            One-hot perovskite-family column names.
        xcols_arch : list[str]
            One-hot device-architecture column names.
        xcols_dft : list[str]
            Electronic descriptor column names, in feature order.
        xcols_dope : list[str]
            Binary additive column names.

        Returns
        -------
        float
            Kernel value; disabled blocks contribute a factor of one.
        """
        # sanity check
        if x1.ndim != 1 or x2.ndim != 1:
            print("ERROR: KRR kernel was expecting 1D vectors!")
            sys.exit()
        # All remaining columns belong to the fingerprint block.
        fingerprint_length = len(x1) - sum(
            len(columns)
            for columns in (xcols_mol, xcols_type, xcols_arch, xcols_dft, xcols_dope)
        )
        # Fingerprint Distance
        x1_fp = x1[0:fingerprint_length]
        x2_fp = x2[0:fingerprint_length]
        # Molecular Descriptors Distance
        x1_mol = x1[fingerprint_length : fingerprint_length + len(xcols_mol)]
        x2_mol = x2[fingerprint_length : fingerprint_length + len(xcols_mol)]
        # Perovskite Type Distance
        x1_type = x1[
            fingerprint_length + len(xcols_mol) : fingerprint_length
            + len(xcols_mol)
            + len(xcols_type)
        ]
        x2_type = x2[
            fingerprint_length + len(xcols_mol) : fingerprint_length
            + len(xcols_mol)
            + len(xcols_type)
        ]
        # Perovskite Type Distance
        x1_arch = x1[
            fingerprint_length + len(xcols_mol) + len(xcols_type) : fingerprint_length
            + len(xcols_mol)
            + len(xcols_type)
            + len(xcols_arch)
        ]
        x2_arch = x2[
            fingerprint_length + len(xcols_mol) + len(xcols_type) : fingerprint_length
            + len(xcols_mol)
            + len(xcols_type)
            + len(xcols_arch)
        ]
        # DFT Descriptors Distance
        x1_dft = x1[
            fingerprint_length
            + len(xcols_mol)
            + len(xcols_type)
            + len(xcols_arch) : fingerprint_length
            + len(xcols_mol)
            + len(xcols_type)
            + len(xcols_arch)
            + len(xcols_dft)
        ]
        x2_dft = x2[
            fingerprint_length
            + len(xcols_mol)
            + len(xcols_type)
            + len(xcols_arch) : fingerprint_length
            + len(xcols_mol)
            + len(xcols_type)
            + len(xcols_arch)
            + len(xcols_dft)
        ]
        # Dopant Distance
        x1_dope = x1[
            fingerprint_length
            + len(xcols_mol)
            + len(xcols_type)
            + len(xcols_arch)
            + len(xcols_dft) : fingerprint_length
            + len(xcols_mol)
            + len(xcols_type)
            + len(xcols_arch)
            + len(xcols_dft)
            + len(xcols_dope)
        ]
        x2_dope = x2[
            fingerprint_length
            + len(xcols_mol)
            + len(xcols_type)
            + len(xcols_arch)
            + len(xcols_dft) : fingerprint_length
            + len(xcols_mol)
            + len(xcols_type)
            + len(xcols_arch)
            + len(xcols_dft)
            + len(xcols_dope)
        ]
        # initialize kernel values
        k_fp = 1.0
        k_mol = 1.0
        k_type = 1.0
        k_arch = 1.0
        k_dft = 1.0
        k_dope = 1.0
        # calculate Tanimoto kernel
        if gamma_fp != 0:
            d_fp = tanimoto_dist(x1_fp, x2_fp)
            k_fp = np.exp(-gamma_fp * (d_fp) ** 2)
        # calculate Molecular kernel
        if gamma_mol != 0:
            d_mol = np.linalg.norm(x1_mol - x2_mol)
            k_mol = np.exp(-gamma_mol * (d_mol) ** 2)
        # calculate Type kernel
        if gamma_type != 0:
            d_type = np.linalg.norm(x1_type - x2_type)
            k_type = np.exp(-gamma_type * (d_type) ** 2)
        # calculate Arch kernel
        if gamma_arch != 0:
            d_arch = np.linalg.norm(x1_arch - x2_arch)
            k_arch = np.exp(-gamma_arch * (d_arch) ** 2)
        # calculate DFT kernel
        if gamma_dft != 0:
            d_dft = np.linalg.norm(x1_dft - x2_dft)
            k_dft = np.exp(-gamma_dft * (d_dft) ** 2)
        # calculate Dope kernel
        if gamma_dope != 0:
            d_dope = np.linalg.norm(x1_dope - x2_dope)
            k_dope = np.exp(-gamma_dope * (d_dope) ** 2)
        # total kernel
        kernel_value = k_fp * k_mol * k_type * k_arch * k_dft * k_dope
        return kernel_value

    return krr_kernel


if __name__ == "__main__":
    inp = "input_htms_PCE_predictor.toml"
    if len(sys.argv) == 2:
        print("Overriding input by argument")
        inp = sys.argv[1]
    elif len(sys.argv) > 2:
        print("ERROR: no more than one argument accepted")
        sys.exit()
    start = time()
    main(inp)
    finish = time() - start
    print(f"Process took {finish:0.4f} seconds")
