"""Compare the two KRR optimizers on the same HTM folds and budget."""

from pathlib import Path

import numpy as np
import pytest

from psc_transport_ml import htms_pce_predictor as predictor

ROOT = Path(__file__).resolve().parents[1]
BUDGET = 20


def test_htm_optimizers_share_folds_and_evaluation_budget(monkeypatch):
    """Run both optimizers on the Figure 6 data and count scored candidates."""
    pytest.importorskip("propulate")
    monkeypatch.chdir(ROOT)
    config = predictor.read_config(
        ROOT / "examples/plot_fig6/input_htms_PCE_predictor.toml"
    )
    config.update(
        optimize_hyperparams=True,
        cv="kf",
        kfold=5,
        optimizer_seed=2020,
        gamma_fp_lim=[0.05, 2.0],
        alpha_lim=[0.01, 1.0],
        # Negative weights retain their magnitude and are held fixed in search.
        gamma_mol=-config["gamma_mol"],
        gamma_dft=-config["gamma_dft"],
        gamma_dope=-config["gamma_dope"],
        # Ten DE population members across initialization and one generation.
        ncpu=1,
        diff_popsize=5,
        diff_maxiter=1,
        diff_tol=0.0,
        propulate_population=10,
        propulate_evaluations=BUDGET,
    )
    original = predictor.cv_objective
    scores = []

    def count_objective(evaluation, values, settings):
        score = original(evaluation, values, settings)
        scores.append(score)
        return score

    monkeypatch.setattr(predictor, "cv_objective", count_objective)
    outputs = []
    for backend in ("differential_evolution", "propulate"):
        # An omitted optimizer key exercises the existing default.
        run_config = (
            config
            if backend == "differential_evolution"
            else dict(config, optimizer=backend)
        )
        monkeypatch.setattr(predictor, "read_config", lambda _: run_config)
        scores.clear()
        result = predictor.main("figure6.toml", print_plots=False)
        assert len(scores) == BUDGET
        assert np.isfinite(scores).all()
        assert result["cv"]["metrics"]["rmse"] == pytest.approx(min(scores))
        assert result["test"] is not None
        outputs.append(result)
        print(
            f"{backend} | {len(scores)} evaluations | "
            f"CV RMSE {min(scores):.4f} | test RMSE {result['test']['metrics']['rmse']:.4f} | "
            f"test median absolute error {result['test']['metrics']['median_absolute_error']:.4f}"
        )

    for split in ("cv", "test"):
        np.testing.assert_array_equal(
            outputs[0][split]["device_ids"], outputs[1][split]["device_ids"]
        )
