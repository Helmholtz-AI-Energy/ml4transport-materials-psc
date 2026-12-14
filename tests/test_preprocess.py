"""Check feature assembly independently of model fitting."""

import numpy as np
import pandas as pd
import pytest

from psc_transport_ml.htms_pce_predictor import (
    build_krr_kernel,
    prepare_features_and_targets,
    total_dist,
)


@pytest.mark.parametrize("fingerprint_length", [4, 2048])
def test_preprocess_feature_order_and_scaling(fingerprint_length: int) -> None:
    """Scale continuous features, retain binary values, and preserve the source."""
    data = pd.DataFrame(
        {
            "fingerprint": [
                str([1] + [0] * (fingerprint_length - 1)),
                str([0, 1] + [0] * (fingerprint_length - 2)),
            ],
            "structure": [1.0, 3.0],
            "family": [0, 1],
            "architecture": [1, 0],
            "electronic": [10.0, 14.0],
            "additive": [1, 1],
            "PCE (%)": ["'10.0'", "'12.0'"],
        }
    )
    original = data.copy(deep=True)
    features, targets = prepare_features_and_targets(
        data,
        fingerprint_columns=["fingerprint"],
        structural_columns=["structure"],
        perovskite_family_columns=["family"],
        architecture_columns=["architecture"],
        electronic_columns=["electronic"],
        additive_columns=["additive"],
        target_columns=["PCE (%)"],
        fingerprint_length=fingerprint_length,
    )
    expected = np.zeros((2, fingerprint_length + 5))
    expected[0, 0] = 1
    expected[1, 1] = 1
    expected[:, fingerprint_length:] = [[-1, 0, 1, -1, 1], [1, 1, 0, 1, 1]]
    np.testing.assert_array_equal(features, expected)
    np.testing.assert_array_equal(targets, [10.0, 12.0])
    pd.testing.assert_frame_equal(data, original)


def test_preprocess_rejects_wrong_fingerprint_length() -> None:
    """An invalid fingerprint raises an exception identifying the row."""
    data = pd.DataFrame({"fingerprint": [str([0] * 2047)], "PCE (%)": ["'10.0'"]})
    with pytest.raises(ValueError, match="Row 0: expected 2048 fingerprint bits"):
        prepare_features_and_targets(
            data, ["fingerprint"], [], [], [], [], [], ["PCE (%)"]
        )


@pytest.mark.parametrize("bit", ["2", "-1", "0.5", "1.5", "nan", "inf"])
def test_preprocess_rejects_nonbinary_fingerprints(bit: str) -> None:
    """Reject nonbinary entries before an integer conversion can truncate them."""
    data = pd.DataFrame({"fingerprint": [f"[0, {bit}, 1, 0]"], "PCE (%)": ["'10.0'"]})
    with pytest.raises(ValueError, match="Row 0: fingerprint values must be 0 or 1"):
        prepare_features_and_targets(
            data, ["fingerprint"], [], [], [], [], [], ["PCE (%)"], fingerprint_length=4
        )


@pytest.mark.parametrize(
    ("value", "message"),
    [
        ("[0, oops, 1, 0]", "fingerprint contains a non-numeric entry"),
        ("01,0,10", "fingerprint must be enclosed in square brackets"),
        (None, "fingerprint must be a bracketed string"),
    ],
)
def test_preprocess_rejects_malformed_fingerprints(
    value: str | None, message: str
) -> None:
    """
    Reject malformed fingerprint cells and identify the affected row.
    """
    data = pd.DataFrame({"fingerprint": [value], "PCE (%)": [10.0]})
    with pytest.raises(ValueError, match=f"Row 0: {message}"):
        prepare_features_and_targets(
            data, ["fingerprint"], [], [], [], [], [], ["PCE (%)"], fingerprint_length=4
        )


@pytest.mark.parametrize("target_columns", [[], ["PCE (%)", "other"]])
def test_preprocess_requires_one_target(target_columns: list[str]) -> None:
    """
    Require one PCE target per device.
    """
    data = pd.DataFrame({"fingerprint": ["[0, 1]"], "PCE (%)": [10.0], "other": [5.0]})
    with pytest.raises(ValueError, match="target_columns must contain exactly one"):
        prepare_features_and_targets(
            data,
            ["fingerprint"],
            [],
            [],
            [],
            [],
            [],
            target_columns,
            fingerprint_length=2,
        )


def test_preprocess_rejects_nonpositive_fingerprint_length() -> None:
    """The configured fingerprint length must be positive."""
    with pytest.raises(ValueError, match="fingerprint_length must be positive"):
        prepare_features_and_targets(
            pd.DataFrame(), [], [], [], [], [], [], [], fingerprint_length=0
        )


def test_distances_with_short_fingerprints() -> None:
    """Both models must locate all feature blocks after a four-bit fingerprint."""
    first = np.array([1, 0, 1, 0, 1, 0, 1, 2, 1], dtype=float)
    second = np.array([1, 1, 0, 0, 3, 1, 0, 5, 0], dtype=float)
    settings: dict = {
        "gamma_fp": 0.1,
        "gamma_mol": 0.2,
        "gamma_type": 0.3,
        "gamma_arch": 0.4,
        "gamma_dft": 0.5,
        "gamma_dope": 0.6,
        "xcols_fp": ["fingerprint"],
        "xcols_mol": ["structure"],
        "xcols_type": ["family"],
        "xcols_arch": ["architecture"],
        "xcols_dft": ["electronic"],
        "xcols_dope": ["additive"],
    }
    # Tanimoto distance is 2/3; the five descriptor distances are 2, 1, 1, 3, 1.
    distance = 0.1 * (2 / 3) + 0.2 * 2 + 0.3 + 0.4 + 0.5 * 3 + 0.6
    exponent = 0.1 * (2 / 3) ** 2 + 0.2 * 4 + 0.3 + 0.4 + 0.5 * 9 + 0.6
    assert total_dist(first, second, **settings) == pytest.approx(distance)
    assert build_krr_kernel()(first, second, **settings) == pytest.approx(
        np.exp(-exponent)
    )
