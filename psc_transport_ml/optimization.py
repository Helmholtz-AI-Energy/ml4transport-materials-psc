from scipy.optimize import differential_evolution

from .models import FEATURE_BLOCKS


def search_parameters(model_name, settings):
    """Return parameter names in the order expected by the objective."""
    names = [
        f"gamma_{block}" for block in FEATURE_BLOCKS if settings[f"gamma_{block}"] > 0
    ]
    if model_name == "KRR" and settings["alpha"] >= 0:
        names.append("alpha")
    return names


def optimize_hyperparameters(config, settings, objective):
    """Select settings by minimizing a training-only CV objective."""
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


def cv_objective(evaluation, values, settings):
    """Adapt the evaluator to the optimizer's positional calling convention."""
    return evaluation(values, all_hyperparams=settings, final_call=False)
