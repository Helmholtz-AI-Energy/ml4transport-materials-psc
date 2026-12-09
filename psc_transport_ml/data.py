import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

DEFAULT_FINGERPRINT_LENGTH = 2048


def load_dataset(path: str | Path) -> pd.DataFrame:
    """Load a configured device CSV."""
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

    scale_continuous : bool, optional
        Scale on all rows for paper reproduction. Set false for fold-local scaling.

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
    structural = df[structural_columns].to_numpy(dtype=float)
    electronic = df[electronic_columns].to_numpy(dtype=float)
    if scale_continuous:
        if structural.shape[1]:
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


def split_devices(features, targets, device_ids, config):
    """Split aligned arrays using the paper's PCE stratification."""
    # Use all rows for cross-validation unless a test set is requested.
    features_cv, targets_cv, device_ids_cv = features, targets, device_ids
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

    return (
        features_cv,
        features_test,
        targets_cv,
        targets_test,
        device_ids_cv,
        device_ids_test,
    )
