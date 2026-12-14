"""
Regression coverage for the PSD fingerprint term.
"""

import numpy as np

from psc_transport_ml.kernels import build_krr_kernel
from psc_transport_ml.models import FEATURE_BLOCKS


def test_psd_kernel_on_legacy_counterexample() -> None:
    """
    Retain fingerprint similarity and handle empty fingerprints.
    """
    fingerprints = np.array(
        [[1, 0, 0], [1, 1, 0], [1, 0, 1], [1, 1, 1], [0, 0, 0], [0, 0, 0]]
    )
    settings: dict[str, float | list[str]] = {
        f"xcols_{block}": [] for block in FEATURE_BLOCKS
    }
    settings.update(
        {f"gamma_{block}": float(block == "fp") for block in FEATURE_BLOCKS}
    )
    kernel = build_krr_kernel(psd=True)
    gram = np.array(
        [[kernel(x, y, **settings) for y in fingerprints] for x in fingerprints]
    )
    np.testing.assert_allclose(np.diag(gram), 1)
    np.testing.assert_allclose(gram[0, 1], np.exp(-0.5))
    np.testing.assert_allclose(gram[4, 5], 1)
    assert np.linalg.eigvalsh(gram)[0] >= -1e-12
