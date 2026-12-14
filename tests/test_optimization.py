"""
Regression coverage for continuous hyperparameter search.
"""

import numpy as np
import pytest

from psc_transport_ml.models import FEATURE_BLOCKS
from psc_transport_ml.optimization import optimize_hyperparameters


def test_continuous_search_returns_selected_settings() -> None:
    """
    Read SciPy's selected vector and preserve fixed parameter values.
    """
    settings = dict.fromkeys((f"gamma_{block}" for block in FEATURE_BLOCKS), 0.0)
    settings.update(gamma_mol=0.1, gamma_dft=-0.2, alpha=0.3)
    config = {
        "ml": "KRR",
        "gamma_mol_lim": [0.2, 0.2],
        "alpha_lim": [0.4, 0.4],
        "diff_popsize": 1,
        "diff_tol": 0.01,
        "ncpu": 1,
    }

    def objective(values: np.ndarray, candidate: dict) -> float:
        assert candidate["gamma_dft"] == -0.2
        return float(np.sum(values**2))

    best = optimize_hyperparameters(config, settings, objective)
    assert best["gamma_mol"] == pytest.approx(0.2)
    assert best["alpha"] == pytest.approx(0.4)
    assert best["gamma_dft"] == -0.2
    assert settings["alpha"] == 0.3
