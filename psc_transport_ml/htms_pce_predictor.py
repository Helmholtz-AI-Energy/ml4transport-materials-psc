"""
Predict perovskite device power conversion efficiency (PCE).

Use the HTM Kernel Ridge Regression or k-Nearest-Neighbors workflow published in:

Del Cueto, M., Rawski-Furman, C., Arago, J., Orti, E., & Troisi, A. (2022).
Data-driven analysis of hole-transporting materials for perovskite solar cells
performance. The Journal of Physical Chemistry. C, Nanomaterials and Interfaces,
126(31), 13053. https://doi.org/10.1021/acs.jpcc.2c04725

Feature blocks are ordered as fingerprints, structural descriptors, perovskite
family, architecture, electronic descriptors, and additives. The KRR and kNN workflows retain the paper-reproduction
preprocessing and splitting. GPR is available as a separate baseline.
"""

import math
import sys
from functools import partial
from pathlib import Path
from time import time

from .config import read_config
from .data import (
    DEFAULT_FINGERPRINT_LENGTH,
    load_htm_dataset,
    prepare_features_and_targets,
    split_devices,
)
from .evaluation import evaluate_model
from .evaluation import get_pred_errors as get_pred_errors
from .evaluation import kf_loo_cv as kf_loo_cv
from .evaluation import test_set as test_set
from .kernels import build_krr_kernel as build_krr_kernel
from .kernels import tanimoto_dist as tanimoto_dist
from .kernels import total_dist as total_dist
from .models import FEATURE_BLOCKS
from .optimization import cv_objective, optimize_hyperparameters
from .plotting import plot as plot


def main(input_config: str | Path, *, print_plots: bool | None = None) -> dict:
    """
    Run an HTM experiment from its TOML configuration.

    Parameters
    ----------
    input_config : str | Path
        Path to the TOML input configuration.
    print_plots : bool | None
        Override plot generation; None uses the configuration value.

    Returns
    -------
    dict
        Keys are "hyperparameters", "cv", and "test". Each prediction set contains
        "device_ids", "observed", "predicted", and "metrics". The test set is None
        when `test_proportion` is zero. Held-out GPR results include
        `latent_std` and `predictive_std` in PCE percentage points.
    """
    config = read_config(input_config)
    if not 0 <= config["test_proportion"] < 1:
        raise ValueError("test_proportion must satisfy 0 <= test_proportion < 1")

    model_name = config["ml"]
    if model_name not in {"KRR", "kNN", "GPR"}:
        raise ValueError(f"Unknown model: {model_name}")
    feature_columns = (
        config["xcols_fp"],
        config["xcols_mol"],
        config["xcols_type"],
        config["xcols_arch"],
        config["xcols_dft"],
        config["xcols_dope"],
    )
    target_columns = config["ycols"]
    if print_plots is None:
        print_plots = config["print_plots"]

    df = load_htm_dataset(config["inp_csv_file"])
    features, targets = prepare_features_and_targets(
        df,
        *feature_columns,
        target_columns,
        fingerprint_length=config.get("fingerprint_length", DEFAULT_FINGERPRINT_LENGTH),
        scale_continuous=model_name != "GPR",
    )
    (
        features_cv,
        features_test,
        targets_cv,
        targets_test,
        device_ids_cv,
        device_ids_test,
    ) = split_devices(features, targets, df["No."].to_numpy(), config)

    # GPR uses fixed noise and covariance settings. KRR and kNN can tune their settings.
    gpr_kernel = "rbf"
    if model_name == "GPR":
        gpr_kernel = config.get("gpr_kernel", gpr_kernel)
        settings = {"noise_variance": config.get("noise_variance", 0.1)}
        noise = settings["noise_variance"]
        if not math.isfinite(noise) or noise <= 0:
            raise ValueError("GPR noise_variance must be positive and finite")
        if gpr_kernel == "rbf":
            length_scale = config.get("length_scale", 1.0)
            if not math.isfinite(length_scale) or length_scale <= 0:
                raise ValueError("GPR length_scale must be positive and finite")
            settings["length_scale"] = length_scale
        elif gpr_kernel == "htm_psd":
            for block in FEATURE_BLOCKS:
                name = f"gamma_{block}"
                weight = config[name]
                if not math.isfinite(weight) or weight < 0:
                    raise ValueError(f"GPR {name} must be nonnegative and finite")
                settings[name] = weight
        else:
            raise ValueError(f"Unknown GPR kernel: {gpr_kernel}")
    else:
        settings = {
            f"gamma_{block}": config[f"gamma_{block}"] for block in FEATURE_BLOCKS
        }
        if model_name == "KRR":
            settings["alpha"] = config["alpha"]
        else:
            settings["neighbor_value"] = config["neighbors"][0]

    evaluation = partial(
        evaluate_model,
        features_cv=features_cv,
        features_test=features_test,
        targets_cv=targets_cv,
        targets_test=targets_test,
        model_name=model_name,
        cv_method=config["cv"],
        kfold=config["kfold"],
        xcols_fp=feature_columns[0],
        xcols_mol=feature_columns[1],
        xcols_type=feature_columns[2],
        xcols_arch=feature_columns[3],
        xcols_dft=feature_columns[4],
        xcols_dope=feature_columns[5],
        ycols=target_columns,
        print_plots=print_plots,
        device_ids_cv=device_ids_cv,
        device_ids_test=device_ids_test,
        gpr_kernel=gpr_kernel,
    )
    if config["optimize_hyperparams"]:
        objective = partial(cv_objective, evaluation)
        settings = optimize_hyperparameters(config, settings, objective)
    result = evaluation(None, all_hyperparams=settings, final_call=True)
    assert isinstance(result, dict)
    return result


if __name__ == "__main__":
    inp = "input_htms_PCE_predictor.toml"
    if len(sys.argv) == 2:
        print("Overriding input by argument")
        inp = sys.argv[1]
    elif len(sys.argv) > 2:
        print("ERROR: no more than one argument accepted")
        sys.exit()
    start = time()
    main(inp)
    finish = time() - start
    print(f"Process took {finish:0.4f} seconds")
