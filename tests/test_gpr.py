"""
Check the TOML-driven GPR baseline and uncertainty output.
"""

from pathlib import Path

import numpy as np
import pytest

from psc_transport_ml.htms_pce_predictor import main

ROOT = Path(__file__).resolve().parents[1]


def test_gpr_baseline(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Return finite predictions and measurement uncertainty for the held-out rows.
    """
    monkeypatch.chdir(ROOT)
    result = main(ROOT / "examples/gpr_baseline/input.toml")
    test = result["test"]
    assert test is not None
    assert len(result["cv"]["predicted"]) == 90
    assert len(test["predicted"]) == len(test["predictive_std"]) == 10
    assert np.isfinite(test["predicted"]).all()
    assert np.isfinite(test["latent_std"]).all()
    assert (test["latent_std"] > 0).all()
    np.testing.assert_allclose(
        test["predictive_std"] ** 2 - test["latent_std"] ** 2,
        result["hyperparameters"]["noise_variance"],
    )
