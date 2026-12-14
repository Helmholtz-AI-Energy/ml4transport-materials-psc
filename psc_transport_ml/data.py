import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

DEFAULT_FINGERPRINT_LENGTH = 2048
DEFAULT_PCE_BIN_EDGE_COUNT = 7


def load_htm_dataset(path: str | Path) -> pd.DataFrame:
    """
    Load device records from a CSV dataset file, configured for an HTM run.

    Parameters
    ----------
    path : str | pathlib.Path
        Path to the CSV dataset. Relative paths are
        resolved from the current working directory.

    Returns
    -------
    pandas.DataFrame
        Device records with the CSV column names. The workflow uses
        the `No.` column for device IDs and passes the configured feature
        and PCE columns to `prepare_features_and_targets`.

    Raises
    ------
    FileNotFoundError
        If the CSV path does not exist.
    pandas.errors.ParserError
        If pandas cannot parse the CSV.
    """
    return pd.read_csv(path)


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
    scale_continuous: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Parse stored fingerprints and assemble features and PCE targets.

    Parameters
    ----------
    df : pd.DataFrame
        Source dataset; left unchanged by preprocessing.
    fingerprint_columns : list[str]
        Fingerprint column names. The first column holds comma-separated bits
        enclosed in square brackets.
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
        A list containing exactly one PCE target column name.
    fingerprint_length : int, optional
        Expected number of bits per fingerprint; defaults to the paper's 2,048 bits.
    scale_continuous : bool, optional
        Fit structural and electronic scalers on all rows when true for paper
        reproduction. Pass false when the estimator handles fold-local scaling.

    Returns
    -------
    features : np.ndarray
        Feature matrix ordered as fingerprint, structural descriptors, family,
        architecture, electronic descriptors, and additives.
    targets : np.ndarray
        One-dimensional numeric PCE target array in the same row order as the features.

    Raises
    ------
    ValueError
        If the configuration does not specify exactly one target column
        or a positive fingerprint length, or a fingerprint is missing,
        malformed, the wrong length, or contains a value other than 0 or 1.
    """
    if fingerprint_length < 1:
        raise ValueError("fingerprint_length must be positive")
    if len(target_columns) != 1:
        raise ValueError("target_columns must contain exactly one PCE target column")

    # Remove literal quotes from CSV PCE values used as targets.
    targets = (
        df[target_columns].replace("'", "", regex=True).to_numpy(dtype=float).ravel()
    )

    # Process fingerprint values.
    # Check the numeric values before converting them to integer bits.
    fingerprints = []
    for row, value in enumerate(df[fingerprint_columns[0]]):
        if not isinstance(value, str):
            raise ValueError(f"Row {row}: fingerprint must be a bracketed string")
        value = value.strip()
        if not (value.startswith("[") and value.endswith("]")):
            raise ValueError(
                f"Row {row}: fingerprint must be enclosed in square brackets"
            )
        try:
            # Remove surrounding brackets "[]", split values at commas, and convert to float.
            fingerprint = [float(bit) for bit in value[1:-1].split(",")]
        except ValueError as error:  # Exception chaining
            raise ValueError(
                f"Row {row}: fingerprint contains a non-numeric entry"
            ) from error
        if len(fingerprint) != fingerprint_length:
            raise ValueError(
                f"Row {row}: expected {fingerprint_length} fingerprint bits, "
                f"got {len(fingerprint)}"
            )
        if any(bit not in (0, 1) for bit in fingerprint):
            raise ValueError(f"Row {row}: fingerprint values must be 0 or 1")
        fingerprints.append([int(bit) for bit in fingerprint])

    # Prepare structural and electronic descriptors, as specified in the toml config file.
    # Fit on all rows to retain the paper's preprocessing; binary features stay unscaled.
    structural = df[structural_columns].to_numpy(dtype=float)
    electronic = df[electronic_columns].to_numpy(dtype=float)
    # Standardize features to make them all equally important in the feature-distance-based kernel metric used later.
    if scale_continuous:
        if structural.shape[
            1
        ]:  # Scale if block contains at least one descriptor column.
            structural = StandardScaler().fit_transform(structural)
        if electronic.shape[1]:
            electronic = StandardScaler().fit_transform(electronic)

    # The distance and kernel functions depend on this block order.
    features = np.column_stack(
        (
            fingerprints,
            structural,
            df[perovskite_family_columns].to_numpy(dtype=float),
            df[architecture_columns].to_numpy(dtype=float),
            electronic,
            df[additive_columns].to_numpy(dtype=float),
        )
    )
    return features, targets


def split_devices(
    features: np.ndarray,
    targets: np.ndarray,
    device_ids: np.ndarray,
    config: Mapping[str, Any],
) -> tuple[
    np.ndarray,
    np.ndarray | None,
    np.ndarray,
    np.ndarray | None,
    np.ndarray,
    np.ndarray | None,
]:
    """
    Split device arrays together using PCE-stratified sampling.

    Parameters
    ----------
    features : np.ndarray
        Feature matrix with one row per device.
    targets : np.ndarray
        One-dimensional PCE targets aligned with the feature rows.
    device_ids : np.ndarray
        One-dimensional device IDs in the same row order.
    config : Mapping[str, Any]
        Experiment settings. `test_proportion` sets the held-out fraction.
        `pce_bin_edge_count` sets the number of stratification bin edges
        and defaults to seven (as used in the original publication).
        `split_seed` controls the random train/test split and defaults to
        2022 to preserve the published device assignments.

    Returns
    -------
    features_cv : np.ndarray
        Training features. Contains all device rows when the test fraction is zero.
    features_test : np.ndarray | None
        Held-out features, or None when no test set is requested.
    targets_cv : np.ndarray
        Measured training PCE values in the same row order as features_cv.
    targets_test : np.ndarray | None
        Measured held-out PCE values in the same row order as features_test,
        or None when no test set is requested.
    device_ids_cv : np.ndarray
        Device IDs in the same row order as features_cv.
    device_ids_test : np.ndarray | None
        Device IDs in the same row order as features_test, or None when no
        test set is requested.
    """
    # Use all rows for cross-validation unless a test set is requested.
    test_proportion = config["test_proportion"]
    features_cv, targets_cv, device_ids_cv = features, targets, device_ids
    features_test: np.ndarray | None = None
    targets_test: np.ndarray | None = None
    device_ids_test: np.ndarray | None = None
    if test_proportion > 0:
        # Stratify PCE using the configured edge count.
        # Create evenly spaced PCE bin edges.
        bin_edges = np.linspace(
            math.floor(targets.min()),
            math.ceil(targets.max()),
            config.get("pce_bin_edge_count", DEFAULT_PCE_BIN_EDGE_COUNT),
        )
        pce_bins = np.digitize(targets, bin_edges)

        occupied_bins, bin_counts = np.unique(pce_bins, return_counts=True)
        sparse_bins = occupied_bins[bin_counts < 2]

        if sparse_bins.size:
            raise ValueError(
                "PCE stratification requires at least two devices per occupied bin. "
                f"Bins with only one device: {sparse_bins.tolist()}. "
                "Try a smaller ``pce_bin_edge_count``."
            )

        # scikit-learn rounds a fractional test size up to a whole device.
        n_test = math.ceil(len(targets) * test_proportion)
        n_train = len(targets) - n_test
        n_bins = len(occupied_bins)
        if min(n_train, n_test) < n_bins:
            raise ValueError(
                f"PCE stratification has {n_bins} occupied bins, but the split "
                f"has only {n_train} training slots and {n_test} test slots available. "
                "Adjust ``test_proportion`` or reduce ``pce_bin_edge_count``."
            )

        # Split features, targets, and IDs together to keep rows aligned.
        # Stratification assigns each device a bin label that are used to aim for similar proportions of lower- and
        # higher-PCE labels in the training and test sets.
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
            random_state=config.get("split_seed", 2022),
            stratify=pce_bins,
        )

    return (
        features_cv,
        features_test,
        targets_cv,
        targets_test,
        device_ids_cv,
        device_ids_test,
    )
