"""Compare the original predictor with Tables 1–2 and Figures 4 and 6."""

import csv
import importlib.util
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "predictor", ROOT / "htms_PCE_predictor.py"
)
assert SPEC is not None and SPEC.loader is not None
predictor = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(predictor)


# Define two test cases from the del Cueto paper to run.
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
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Temporarily change the working dir to repo root to make original relative CSV paths work.
    monkeypatch.chdir(ROOT)
    # Replace `do_plots` with a function that does nothing to avoid plotting.
    monkeypatch.setattr(predictor, "do_plots", lambda *args: None)
    # Run the original workflow with corresponding figure 4 or figure 6 config.
    # This performs the original preprocessing, train/test split, leave-one-out cross validation, and test prediction.
    # As the configurations contain saved hyperparameters, so optimization is not rerun.
    predictor.main(str(ROOT / f"plot_fig{figure}/input_htms_PCE_predictor.inp"))

    # Capture what the predictor prints and split its output.
    cv_output, test_output = capsys.readouterr().out.split("Test predictions", 1)
    # Extract devide ID, experimental PCE, and predicted PCE.
    pattern = r"PSC No.:\s*(\d+)\. Real PCE:\s*([\d.]+)\. Predicted PCE:\s*([-\d.]+)"
    # Check that CV section contains expected number of predictions.
    assert len(re.findall(pattern, cv_output)) == cv_count
    # Check that no test-device ID appears twice.
    rows = re.findall(pattern, test_output)
    actual = {int(key): (float(y), float(pred)) for key, y, pred in rows}
    assert len(rows) == len(actual), "Duplicate test device IDs"
    # Read reference values from original publication.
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
    # Require exactly the expected set of test-device IDs. Catch potential changes to the split, independent of actual
    # prediction acc.
    assert actual.keys() == expected.keys(), "Test split differs from paper"
    # Compare experimental PCE values and predicted PCE values for each device.
    for device_id, (observed, predicted) in expected.items():
        assert actual[device_id][0] == pytest.approx(observed, abs=0.005, rel=0), (
            device_id
        )
        assert actual[device_id][1] == pytest.approx(predicted, abs=0.010001, rel=0), (
            device_id
        )

    # Compare aggregate metrics.
    for split, expected_rmse, expected_r in (
        ("cv", cv_rmse, cv_r),
        ("test", test_rmse, test_r),
    ):
        # Extract printed CV/test Pearson correlations and RMSE values.
        match = re.search(
            rf"r_{split}\s*:\s*([-\d.]+), rho_{split}:\s*[-\d.]+, "
            rf"rmse_{split}:\s*([\d.]+)",
            test_output,
        )
        assert match is not None, f"Missing {split} metrics"
        assert float(match[1]) == pytest.approx(expected_r, abs=0.010001, rel=0), split
        assert float(match[2]) == pytest.approx(expected_rmse, abs=0.055001, rel=0), (
            split
        )
