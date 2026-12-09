import random
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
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
    backend = config.get("optimizer", "differential_evolution")
    if backend not in {"differential_evolution", "propulate"}:
        raise ValueError(f"Unknown optimizer: {backend}")
    if backend == "propulate" and model_name != "KRR":
        raise ValueError("The Propulate backend currently supports HTM KRR only")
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
        if bounds and backend == "propulate":
            score, values = _propulate_search(
                config, names, bounds, candidate, objective
            )
            candidate = candidate | dict(zip(names, values, strict=True))
        elif bounds:
            result = differential_evolution(
                objective,
                bounds,
                args=(candidate,),
                popsize=config["diff_popsize"],
                tol=config["diff_tol"],
                polish=False,
                workers=config["ncpu"],
                updating="deferred",
                maxiter=config.get("diff_maxiter", 1000),
                seed=config.get("optimizer_seed"),
            )
            score = result.fun
            candidate = candidate | dict(zip(names, result.x, strict=True))
        else:
            score = objective(None, candidate)
        if score < best_score:
            best_settings, best_score = candidate, score
    return best_settings


def _propulate_search(config, names, bounds, settings, objective):
    """Run an isolated serial Propulate search over the active KRR parameters."""
    try:
        from mpi4py import MPI
        from propulate import Propulator
        from propulate.utils import get_default_propagator
    except (ImportError, RuntimeError) as error:
        raise RuntimeError(
            "Propulate requires the propulate extra and a working MPI installation"
        ) from error

    if MPI.COMM_WORLD.Get_size() != 1:
        raise ValueError("Run the HTM Propulate backend with one MPI rank")

    budget = config.get("propulate_evaluations")
    population = config.get("propulate_population", 10)
    if type(budget) is not int or budget < 1:
        raise ValueError("propulate_evaluations must be a positive integer")
    if type(population) is not int or population < 2:
        raise ValueError("propulate_population must be an integer of at least two")

    bounds_by_name = {
        name: (float(lower), float(upper))
        for name, (lower, upper) in zip(names, bounds, strict=True)
    }
    limits = {
        name: bound for name, bound in bounds_by_name.items() if bound[0] != bound[1]
    }
    if not limits:
        values = np.array([bounds_by_name[name][0] for name in names])
        return objective(values, settings), values

    rng = random.Random(config.get("optimizer_seed"))
    best_score = float("inf")
    best_values = None

    def loss(individual):
        nonlocal best_score, best_values
        values = np.array(
            [
                individual[name] if name in limits else bounds_by_name[name][0]
                for name in names
            ]
        )
        score = float(objective(values, settings))
        if score < best_score:
            best_score, best_values = score, values
        return score

    propagator = get_default_propagator(pop_size=population, limits=limits, rng=rng)
    with TemporaryDirectory(prefix="psc-propulate-") as directory:
        optimizer = Propulator(
            loss_fn=loss,
            propagator=propagator,
            rng=rng,
            generations=budget,
            checkpoint_path=Path(directory),
        )
        optimizer.propulate()
    if best_values is None:
        raise RuntimeError("Propulate did not find a finite CV score")
    return best_score, best_values


def cv_objective(evaluation, values, settings):
    """Adapt the evaluator to the optimizer's positional calling convention."""
    return evaluation(values, all_hyperparams=settings, final_call=False)
