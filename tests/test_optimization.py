"""Check parameter ordering through the real optimization workflow."""

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import OptimizeResult

from psc_transport_ml import htms_pce_predictor as predictor

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def optimization_config(tmp_path: Path) -> dict:
    """Use six real devices and a small search for fast integration tests."""
    config = predictor.read_config(
        ROOT / "examples/plot_fig6/input_htms_PCE_predictor.toml"
    )
    data = tmp_path / "devices.csv"
    pd.read_csv(ROOT / config["inp_csv_file"], nrows=6).to_csv(data, index=False)
    config.update(
        inp_csv_file=str(data),
        optimize_hyperparams=True,
        cv="kf",
        kfold=2,
        test_proportion=0.0,
        neighbors=[1, 2],
        gamma_fp=0.0,
        gamma_mol=0.015,
        gamma_type=0.0,
        gamma_arch=0.0,
        gamma_dft=-0.1,
        gamma_dope=0.15,
        alpha=0.35,
        gamma_mol_lim=[0.01, 0.02],
        gamma_dope_lim=[0.1, 0.2],
        alpha_lim=[0.3, 0.4],
        diff_popsize=1,
        diff_tol=1e6,
        ncpu=1,
    )
    return config


@pytest.mark.parametrize("model_name, ncpu", [("KRR", 2), ("kNN", 1)])
def test_optimization_preserves_parameter_order(
    optimization_config: dict,
    model_name: str,
    ncpu: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Map bounds and selected values consistently, including across kNN trials."""
    config = optimization_config
    # Parallel KRR also checks that the bound objective can be pickled.
    config.update(ml=model_name, ncpu=ncpu)
    parameter_names = ["gamma_mol", "gamma_dope"]
    if model_name == "KRR":
        parameter_names.append("alpha")
    searches = []
    original_search = predictor.differential_evolution

    def record_search(objective: Callable, bounds: list, **options) -> OptimizeResult:
        assert bounds == [config[f"{name}_lim"] for name in parameter_names]
        result = original_search(objective, bounds, seed=2022, **options)
        searches.append(result)
        return result

    monkeypatch.setattr(predictor, "differential_evolution", record_search)
    path = tmp_path / "search.toml"
    path.write_text(
        "\n".join(f"{name} = {json.dumps(value)}" for name, value in config.items())
    )
    result = predictor.main(path, print_plots=False)

    assert len(searches) == (1 if model_name == "KRR" else 2)
    best = min(searches, key=lambda search: search.fun)
    for name, value in zip(parameter_names, best.x, strict=True):
        assert result["hyperparameters"][name] == pytest.approx(value)
    assert result["hyperparameters"]["gamma_fp"] == 0.0
    assert result["hyperparameters"]["gamma_dft"] == -0.1
    assert result["cv"]["metrics"]["rmse"] == pytest.approx(best.fun)
    if model_name == "kNN":
        assert (
            result["hyperparameters"]["neighbor_value"]
            == np.argmin([search.fun for search in searches]) + 1
        )


def test_fixed_parameters_skip_search(
    optimization_config: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fixed weights and regularization need neither bounds nor a search."""
    config = {
        name: value
        for name, value in optimization_config.items()
        if not name.endswith("_lim")
    }
    config.update(gamma_mol=-0.015, gamma_dope=-0.15, alpha=-0.35)

    def unexpected_search(*args: object, **kwargs: object) -> None:
        pytest.fail("No search is needed when every parameter is fixed")

    monkeypatch.setattr(predictor, "differential_evolution", unexpected_search)
    path = tmp_path / "fixed.toml"
    path.write_text(
        "\n".join(f"{name} = {json.dumps(value)}" for name, value in config.items())
    )
    result = predictor.main(path, print_plots=False)
    for name in ("gamma_mol", "gamma_dft", "gamma_dope", "alpha"):
        assert result["hyperparameters"][name] == config[name]
