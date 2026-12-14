from collections.abc import Callable, Mapping
from typing import Any, cast

import numpy as np
from scipy.optimize import differential_evolution

from .models import FEATURE_BLOCKS


def search_parameters(model_name: str, settings: Mapping[str, float]) -> list[str]:
    """
    Identify parameters to tune in the order used by the CV objective.

    Parameters
    ----------
    model_name : str
        Model selector for the search, normally "KRR" or "kNN".
    settings : dict
        Initial model settings. Positive feature weights are tunable.
        Zero weights disable blocks and negative weights stay fixed.
        KRR also tunes a nonnegative `alpha`.

    Returns
    -------
    list[str]
        Tunable parameter names in feature-block order, followed by
        `alpha` when it is tunable.
    """
    names = [
        f"gamma_{block}" for block in FEATURE_BLOCKS if settings[f"gamma_{block}"] > 0
    ]
    if model_name == "KRR" and settings["alpha"] >= 0:
        names.append("alpha")
    return names


def optimize_hyperparameters(
    config: Mapping[str, Any],
    settings: dict[str, float],
    objective: Callable[[np.ndarray | None, dict[str, float]], float],
) -> dict[str, float]:
    """
    Select KRR or kNN settings by minimizing training CV RMSE.

    Parameters
    ----------
    config : Mapping[str, Any]
        Experiment settings with the model name, bounds for tunable
        parameters, and differential evolution options. For kNN,
        `neighbors` lists the neighbor counts to compare.
    settings : dict
        Initial settings, including any fixed parameters.
    objective : Callable[[np.ndarray | None, dict], float]
        Score a vector of candidate values with the supplied settings.
        A None vector scores the settings directly.

    Returns
    -------
    dict
        Settings for the lowest-scoring candidate, including fixed values.

    Raises
    ------
    ValueError
        If tuning is requested for the fixed-setting GPR baseline.
    """
    model_name = config["ml"]
    if model_name == "GPR":
        raise ValueError("GPR uses fixed length_scale and noise_variance settings")
    names = search_parameters(model_name, settings)
    # A single weighted distance block leaves kNN distance weights unchanged
    # after normalization, so only the number of neighbors needs a search.
    active_blocks = sum(settings[f"gamma_{block}"] != 0 for block in FEATURE_BLOCKS)
    if model_name == "kNN" and active_blocks == 1:
        names = []
    bounds = [config[f"{name}_lim"] for name in names]
    candidates = (
        (dict(settings, neighbor_value=k) for k in config["neighbors"])
        if model_name == "kNN"
        else (settings,)
    )

    best_settings = settings
    best_score = float("inf")
    for candidate in candidates:
        if bounds:
            result = differential_evolution(
                objective,
                bounds,
                args=(candidate,),
                popsize=config["diff_popsize"],
                tol=config["diff_tol"],
                polish=False,
                workers=config["ncpu"],
                updating="deferred",
            )
            score = result.fun
            candidate = candidate | dict(zip(names, result.x, strict=True))
        else:
            score = objective(None, candidate)
        if score < best_score:
            best_settings, best_score = candidate, score
    return best_settings


def cv_objective(
    evaluation: Callable[..., float | dict[str, Any]],
    values: np.ndarray | None,
    settings: dict[str, float],
) -> float:
    """
    Pass optimizer candidates to the evaluator in CV-only mode.

    Parameters
    ----------
    evaluation : Callable
        Evaluator with the data, model, and fold settings already bound.
    values : np.ndarray | None
        Candidate values in search order, or None to score `settings` as is.
    settings : dict
        Model settings used as the base for the candidate.

    Returns
    -------
    float
        Cross-validation RMSE in PCE percentage points.
    """
    return cast(float, evaluation(values, all_hyperparams=settings, final_call=False))
