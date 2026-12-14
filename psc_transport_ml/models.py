from collections.abc import Mapping

from sklearn.compose import ColumnTransformer
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF
from sklearn.kernel_ridge import KernelRidge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from .kernels import build_krr_kernel, total_dist

FEATURE_BLOCKS = ("fp", "mol", "type", "arch", "dft", "dope")


def build_estimator(
    model_name: str,
    settings: Mapping[str, float],
    feature_columns: tuple[list[str], ...],
) -> KernelRidge | KNeighborsRegressor | GaussianProcessRegressor | Pipeline:
    """
    Build an unfitted HTM regressor for training or cross-validation.

    Parameters
    ----------
    model_name : str
        Model selector: "KRR", "kNN", or "GPR".
    settings : Mapping[str, float]
        Model settings. KRR and kNN use feature-block weights plus `alpha`
        or `neighbor_value`, respectively. GPR uses `length_scale` and
        `noise_variance` for its fixed RBF covariance.
    feature_columns : tuple[list[str], ...]
        Column lists in `FEATURE_BLOCKS` order, matching the feature matrix.

    Returns
    -------
    KernelRidge | KNeighborsRegressor | GaussianProcessRegressor | Pipeline
        Configured estimator. GPR uses a pipeline when continuous descriptors
        are present, fitting their scaler separately in each fit.

    Raises
    ------
    ValueError
        If the model name is unsupported.
    """
    if model_name == "GPR":
        regressor = GaussianProcessRegressor(
            kernel=RBF(length_scale=settings["length_scale"]),
            alpha=settings["noise_variance"],
            optimizer=None,
        )
        # Locate the continuous blocks relative to the end of each row,
        # independent of the number of fingerprint bits.
        offset = -sum(map(len, feature_columns[1:]))
        continuous: list[int] = []
        for block, columns in zip(FEATURE_BLOCKS[1:], feature_columns[1:], strict=True):
            end = offset + len(columns)
            if block in {"mol", "dft"}:
                continuous.extend(range(offset, end))
            offset = end
        if not continuous:
            return regressor
        scale = ColumnTransformer(
            [("continuous", StandardScaler(), continuous)], remainder="passthrough"
        )
        return make_pipeline(scale, regressor)

    similarity: dict[str, float | list[str]] = {
        f"gamma_{block}": abs(settings[f"gamma_{block}"]) for block in FEATURE_BLOCKS
    }
    similarity.update(
        {
            f"xcols_{block}": columns
            for block, columns in zip(FEATURE_BLOCKS, feature_columns, strict=True)
        }
    )
    if model_name == "kNN":
        return KNeighborsRegressor(
            n_neighbors=settings["neighbor_value"],
            weights="distance",
            metric=total_dist,
            algorithm="brute",
            metric_params=similarity,
        )
    if model_name == "KRR":
        return KernelRidge(
            alpha=abs(settings["alpha"]),
            kernel=build_krr_kernel(),
            kernel_params=similarity,
        )
    raise ValueError(f"Unknown model: {model_name}")
