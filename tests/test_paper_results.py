"""Compare returned predictions with Tables 1–2 and Figures 4 and 6."""

import csv
from functools import partial
from pathlib import Path

import numpy as np
import pytest

from psc_transport_ml import htms_pce_predictor as predictor

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("test_proportion", [-0.1, 1.0])
def test_invalid_test_proportion(tmp_path: Path, test_proportion: float) -> None:
    """Reject invalid test fractions before loading data or fitting a model."""
    config = tmp_path / "invalid.toml"
    config.write_text(f"test_proportion = {test_proportion}\n")
    with pytest.raises(ValueError, match="0 <= test_proportion < 1"):
        predictor.main(config, print_plots=False)


# Define the two reproduction cases from the del Cueto paper.
@pytest.mark.parametrize(
    "figure, table, cv_count, cv_rmse, test_rmse, cv_r, test_r",
    [(4, 1, 242, 3.0, 3.0, 0.68, 0.72), (6, 2, 90, 2.8, 2.7, 0.59, 0.57)],
    ids=["figure4", "figure6"],
)
def test_paper_results(
    figure: int,
    table: int,
    cv_count: int,
    cv_rmse: float,
    test_rmse: float,
    cv_r: float,
    test_r: float,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reproduce the published device predictions and aggregate metrics."""
    # CSV paths are relative to the repository root.
    monkeypatch.chdir(ROOT)
    # Saved hyperparameters skip optimization; fitting and CV still run.
    result = predictor.main(
        ROOT / f"examples/plot_fig{figure}/input_htms_PCE_predictor.toml",
        print_plots=False,
    )
    assert len(result["cv"]["predicted"]) == cv_count
    assert result["test"] is not None
    test = result["test"]
    assert len(test["device_ids"]) == len(set(test["device_ids"])), (
        "Duplicate test device IDs"
    )
    assert len(test["device_ids"]) == len(test["observed"]) == len(test["predicted"])
    actual = {
        int(device_id): (observed, predicted)
        for device_id, observed, predicted in zip(
            test["device_ids"], test["observed"], test["predicted"], strict=True
        )
    }
    # Reference values are transcribed from the original publication.
    with (ROOT / f"tests/data/table{table}.csv").open(newline="") as source:
        expected = {
            int(row["device_id"]): (
                float(row["experimental_pce"]),
                float(row["predicted_pce"]),
            )
            for row in csv.DictReader(source)
        }
    if table == 2:
        # Table 2 says 134; the homogeneous CSV has 133 (HTM-40) instead.
        # Preserve the published ID in the fixture; see README for evidence.
        expected[133] = expected.pop(134)
    assert actual.keys() == expected.keys(), "Test split differs from paper"
    for device_id, (observed, predicted) in expected.items():
        assert actual[device_id][0] == pytest.approx(observed, abs=0.005, rel=0), (
            device_id
        )
        assert actual[device_id][1] == pytest.approx(predicted, abs=0.010001, rel=0), (
            device_id
        )

    for predictions, expected_rmse, expected_r in (
        (result["cv"], cv_rmse, cv_r),
        (test, test_rmse, test_r),
    ):
        assert predictions["metrics"]["pearson_r"] == pytest.approx(
            expected_r, abs=0.010001, rel=0
        )
        assert predictions["metrics"]["rmse"] == pytest.approx(
            expected_rmse, abs=0.055001, rel=0
        )
        # Returned metrics must agree with the full-precision returned arrays.
        errors = predictions["observed"] - predictions["predicted"]
        assert predictions["metrics"]["rmse"] == pytest.approx(
            np.sqrt(np.mean(errors**2))
        )
        assert predictions["metrics"]["median_absolute_error"] == pytest.approx(
            np.median(np.abs(errors))
        )
        assert predictions["metrics"]["pearson_r"] == pytest.approx(
            np.corrcoef(predictions["observed"], predictions["predicted"])[0, 1]
        )


def test_evaluation_without_test_set() -> None:
    """A final call returns CV data; an optimizer call still returns a scalar."""
    features = np.zeros((6, 2049))
    features[:, -1] = np.arange(6)
    targets = np.array([8.0, 10.0, 9.0, 14.0, 12.0, 16.0])
    settings = {
        "gamma_fp": 0.0,
        "gamma_mol": 0.1,
        "gamma_type": 0.0,
        "gamma_arch": 0.0,
        "gamma_dft": 0.0,
        "gamma_dope": 0.0,
        "alpha": 0.1,
    }
    evaluate = partial(
        predictor.evaluate_model,
        features_cv=features,
        features_test=None,
        targets_cv=targets,
        targets_test=None,
        model_name="KRR",
        all_hyperparams=settings,
        cv_method="kf",
        kfold=3,
        xcols_fp=["fingerprint"],
        xcols_mol=["structure"],
        xcols_type=[],
        xcols_arch=[],
        xcols_dft=[],
        xcols_dope=[],
        ycols=["PCE (%)"],
        print_plots=False,
        device_ids_cv=np.arange(6),
        device_ids_test=None,
    )
    result = evaluate(None, final_call=True)
    score = evaluate(np.array([0.1, 0.1]), final_call=False)
    assert isinstance(result, dict)
    assert result["test"] is None
    np.testing.assert_array_equal(result["cv"]["device_ids"], np.arange(6))
    np.testing.assert_array_equal(result["cv"]["observed"], targets)
    assert isinstance(score, float)
    assert score == pytest.approx(result["cv"]["metrics"]["rmse"])
    settings["alpha"] = 1.0
    assert result["hyperparameters"]["alpha"] == 0.1, (
        "Results must snapshot the settings"
    )


def test_knn_single_feature_optimization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Selecting k with one active feature block must retain its weight."""
    monkeypatch.chdir(ROOT)
    source = ROOT / "examples/plot_fig6/input_htms_PCE_predictor.toml"
    overrides = {
        "ml": "'kNN'",
        "neighbors": "[1, 2]",
        "optimize_hyperparams": "true",
        "cv": "'kf'",
        "kfold": "2",
        "test_proportion": "0.0",
        "gamma_fp": "0.0",
        "gamma_mol": "0.1",
        "gamma_dft": "0.0",
        "gamma_dope": "0.0",
    }
    config = tmp_path / "knn.toml"
    lines = []
    for line in source.read_text().splitlines():
        key = line.split("=", 1)[0].strip()
        lines.append(f"{key} = {overrides[key]}" if key in overrides else line)
    config.write_text("\n".join(lines) + "\n")
    result = predictor.main(config, print_plots=False)
    assert result["hyperparameters"]["neighbor_value"] in (1, 2)
    assert result["hyperparameters"]["gamma_mol"] == 0.1
    assert result["test"] is None
    assert len(result["cv"]["predicted"]) == 100
