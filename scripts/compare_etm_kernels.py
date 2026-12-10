"""Compare ETM kernels with molecule-grouped validation on a local workbook.

From the repository root, install the package and optional reader/fingerprint tools:
    python -m pip install -e . openpyxl rdkit
    python scripts/compare_etm_kernels.py /path/to/AI_ETM_Database.xlsx

The workbook is supplied locally at run time.
"""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, rdBase
from rdkit.Chem import rdFingerprintGenerator
from sklearn.dummy import DummyRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from psc_transport_ml.kernels import build_krr_kernel
from psc_transport_ml.models import FEATURE_BLOCKS

SHEET = "Devices_Standalone_ETM"
JUNCTION = "Junction type (single/tandem)"
GROUP = "Molecule_ID"
TARGET = "PCE (%)"
SMILES = "SMILES"
DESCRIPTORS = ["A_FractionCSP3", "A_aromatic_ring_count", "A_TPSA_A2"]


def load_etm_subset(workbook: Path) -> tuple[pd.DataFrame, int]:
    """Read complete cases from one device-architecture and absorber-family subset."""
    columns = [
        JUNCTION,
        "Architecture",
        "Perovskite family",
        GROUP,
        TARGET,
        SMILES,
        *DESCRIPTORS,
    ]
    data = pd.read_excel(workbook, sheet_name=SHEET, usecols=columns)
    junction = data[JUNCTION].str.strip().str.lower().str.startswith("single", na=False)
    subset = data.loc[
        junction
        & data["Architecture"].eq("p-i-n")
        & data["Perovskite family"].eq("MAPbX3"),
        [GROUP, TARGET, SMILES, *DESCRIPTORS],
    ].copy()
    eligible = len(subset)
    subset[GROUP] = subset[GROUP].astype("string").str.strip().replace("", pd.NA)
    for column in [TARGET, *DESCRIPTORS]:
        subset[column] = pd.to_numeric(subset[column], errors="coerce")
    subset = subset.replace([np.inf, -np.inf], np.nan).dropna(
        subset=[GROUP, TARGET, *DESCRIPTORS]
    )
    return subset, eligible


def morgan_fingerprints(smiles: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Return original row positions and fingerprints for parseable structures."""
    generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=2, fpSize=2048, includeChirality=True
    )
    cache = {}
    positions, fingerprints = [], []
    with rdBase.BlockLogs():
        for position, value in enumerate(smiles):
            if not isinstance(value, str) or not value.strip():
                continue
            key = value.strip()
            if key not in cache:
                molecule = Chem.MolFromSmiles(key)
                cache[key] = (
                    generator.GetFingerprintAsNumPy(molecule)
                    if molecule is not None and molecule.GetNumAtoms() > 0
                    else None
                )
            if cache[key] is not None:
                positions.append(position)
                fingerprints.append(cache[key])
    return np.asarray(positions, dtype=int), np.asarray(fingerprints, dtype=float)


def fingerprint_gram(fingerprints: np.ndarray) -> np.ndarray:
    """Evaluate the package's PSD fingerprint block at fixed gamma = 1."""
    kernel = build_krr_kernel(psd=True)
    settings = {f"xcols_{block}": [] for block in FEATURE_BLOCKS}
    settings.update(
        {f"gamma_{block}": float(block == "fp") for block in FEATURE_BLOCKS}
    )
    # The kernel computes dot products, so use float fingerprints to avoid overflow.
    return np.array(
        [[kernel(x, y, **settings) for y in fingerprints] for x in fingerprints]
    )


def main() -> None:
    """Compare fixed baselines on identical records and original fold assignments."""
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("workbook", type=Path)
    args = parser.parse_args()
    data, eligible = load_etm_subset(args.workbook)
    if data[GROUP].nunique() < 5:
        parser.error(
            "Five-fold validation requires at least five distinct Molecule_ID values."
        )

    # Recreate the descriptor-only split before dropping rows with unusable SMILES.
    splits = list(GroupKFold(n_splits=5).split(data, groups=data[GROUP]))
    positions, fingerprints = morgan_fingerprints(data[SMILES])
    index = np.full(len(data), -1)
    index[positions] = np.arange(len(positions))
    folds = [
        (index[train][index[train] >= 0], index[test][index[test] >= 0])
        for train, test in splits
    ]
    if any(len(train) == 0 or len(test) == 0 for train, test in folds):
        parser.error("A prior molecule fold has no usable fingerprint rows.")

    common = data.iloc[positions]
    features, targets = common[DESCRIPTORS], common[TARGET]
    gram = fingerprint_gram(fingerprints)
    min_eigenvalue = np.linalg.eigvalsh(gram)[0]
    if min_eigenvalue < -1e-8:
        raise ValueError(f"Tanimoto Gram matrix is indefinite: {min_eigenvalue:.3g}")
    models = [
        ("Training-fold mean", DummyRegressor(), features),
        (
            "Descriptor RBF KRR",
            make_pipeline(
                StandardScaler(),
                KernelRidge(kernel="rbf", gamma=1 / (2 * len(DESCRIPTORS)), alpha=0.1),
            ),
            features,
        ),
        ("Morgan-Tanimoto KRR", KernelRidge(kernel="precomputed", alpha=0.1), gram),
    ]
    print(f"{len(data)} of {eligible} subset rows usable for the descriptor baseline")
    print(f"{len(common)} shared rows, {common[GROUP].nunique()} molecule IDs")
    print(f"Test rows by fold: {[len(test) for _, test in folds]}")
    print(f"Minimum Tanimoto Gram eigenvalue: {min_eigenvalue:.3g}")
    print("Fivefold CV grouped by molecule, errors in PCE percentage points")
    for label, model, inputs in models:
        prediction = cross_val_predict(model, inputs, targets, cv=folds)
        mae = mean_absolute_error(targets, prediction)
        rmse = root_mean_squared_error(targets, prediction)
        print(f"{label:22s} MAE {mae:.2f}  RMSE {rmse:.2f}")


if __name__ == "__main__":
    main()
