"""
Check the TOML-driven GPR baseline and uncertainty output.
"""

from pathlib import Path

import numpy as np
import pytest

from psc_transport_ml.htms_pce_predictor import main
from psc_transport_ml.kernels import HTMCovariance
from psc_transport_ml.models import FEATURE_BLOCKS, build_estimator

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("filename", ["input.toml", "input_psd.toml"])
def test_gpr_baseline(monkeypatch: pytest.MonkeyPatch, filename: str) -> None:
    """
    Return finite predictions and measurement uncertainty for the held-out rows.
    """
    monkeypatch.chdir(ROOT)
    config = ROOT / "examples" / "gpr_baseline" / filename
    result = main(config, print_plots=False)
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


def test_psd_gpr_preserves_feature_block_order() -> None:
    """
    Keep the fingerprint and discrete columns in place when scaling descriptors.
    """
    columns: tuple[list[str], ...] = (
        ["fingerprint"],
        ["structure"],
        ["family"],
        [],
        ["electronic"],
        [],
    )
    settings = {f"gamma_{block}": 1.0 for block in FEATURE_BLOCKS}
    settings["noise_variance"] = 0.1
    model = build_estimator("GPR", settings, columns, gpr_kernel="htm_psd")
    raw = np.array([[1, 0, 10, 0, 20], [0, 1, 16, 1, 30]])
    model.fit(raw, np.array([10.0, 15.0]))
    assert isinstance(
        model.named_steps["gaussianprocessregressor"].kernel_, HTMCovariance
    )
    np.testing.assert_array_equal(
        model.named_steps["columntransformer"].transform(raw),
        [[1, 0, -1, 0, -1], [0, 1, 1, 1, 1]],
    )
