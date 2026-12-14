import math
import sys

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.base import RegressorMixin
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold, LeaveOneOut, cross_val_predict

from .models import build_estimator
from .optimization import search_parameters
from .plotting import plot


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
    *,
    gpr_kernel: str = "rbf",
) -> float | dict:
    """
    Evaluate a candidate model or report its final predictions.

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
        Model selector: "KRR", "kNN", or "GPR".
    all_hyperparams : dict[str, float]
        Base model settings. Candidate values override a copy during evaluation.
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
        Target column names passed by the HTM workflow. Metrics use the
        supplied target arrays.
    final_call : bool
        Whether to report individual predictions and optionally plot results.
    print_plots : bool
        Whether to save the final parity plot.
    device_ids_cv : np.ndarray
        Device IDs aligned with the training rows.
    device_ids_test : np.ndarray | None
        Device IDs aligned with held-out rows, if present.
    gpr_kernel : str, optional
        Covariance to use for GPR, either "rbf" or "htm_psd".

    Returns
    -------
    float | dict
        CV RMSE during optimization (final_call=False), otherwise predictions,
        metrics, and a copy of the selected hyperparameters. Held-out GPR
        results also include latent and measurement-inclusive standard deviations.
    """
    if hyperparams is not None:
        names = search_parameters(model_name, all_hyperparams)
        all_hyperparams = all_hyperparams | dict(zip(names, hyperparams, strict=True))
    estimator = build_estimator(
        model_name,
        all_hyperparams,
        (xcols_fp, xcols_mol, xcols_type, xcols_arch, xcols_dft, xcols_dope),
        gpr_kernel=gpr_kernel,
    )
    y_cv_real, y_cv_predicted = kf_loo_cv(
        features_cv, targets_cv, estimator, cv_method, kfold
    )
    if not final_call:
        return float(np.sqrt(mean_squared_error(y_cv_real, y_cv_predicted)))
    y_test_real = None
    y_test_predicted = None
    labels_plot = ["Train"]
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
        if model_name == "GPR":
            _, std = estimator.predict(features_test, return_std=True)
            test_result["latent_std"] = std
            test_result["predictive_std"] = np.sqrt(
                std**2 + all_hyperparams["noise_variance"]
            )
    return {
        "hyperparameters": all_hyperparams.copy(),
        "cv": cv_result,
        "test": test_result,
    }


def kf_loo_cv(
    x: np.ndarray,
    y: np.ndarray,
    estimator: RegressorMixin,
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
    estimator : RegressorMixin
        Configured scikit-learn regressor. A clone is fitted in each fold.
    cv_method : str
        Cross-validation selector: "loo" or "kf".
    kfold : int
        Number of folds when cv_method is "kf".

    Returns
    -------
    y_real : np.ndarray
        Measured PCE values in input row order.
    y_predicted : np.ndarray
        Out-of-fold PCE predictions in the same row order.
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
    estimator: RegressorMixin,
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
    estimator : RegressorMixin
        Configured scikit-learn regressor; test evaluation fits it in place.

    Returns
    -------
    y_real : np.ndarray
        Measured PCE values for the held-out devices in test row order.
    y_predicted : np.ndarray
        PCE predictions for the same devices in test row order.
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
    estimator: RegressorMixin,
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
    estimator : RegressorMixin
        Configured estimator used to report model settings.
    model_name : str
        Model selector: "KRR", "kNN", or "GPR".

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
