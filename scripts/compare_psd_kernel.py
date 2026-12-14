from argparse import ArgumentParser
from pathlib import Path
from typing import Literal, overload

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy.spatial.distance import cdist
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Kernel
from sklearn.kernel_ridge import KernelRidge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.preprocessing import StandardScaler

from psc_transport_ml.config import read_config
from psc_transport_ml.data import (
    load_htm_dataset,
    prepare_features_and_targets,
    split_devices,
)
from psc_transport_ml.kernels import build_krr_kernel
from psc_transport_ml.models import FEATURE_BLOCKS, build_estimator

parser = ArgumentParser(
    description="Compare matched KRR and GPR on the Figure 6 split from the repository root."
)
parser.add_argument("output", type=Path, help="directory for the PNG and PDF plots")
output = parser.parse_args().output
output.mkdir(parents=True, exist_ok=True)
config = read_config("examples/plot_fig6/input_htms_PCE_predictor.toml")
df = load_htm_dataset(config["inp_csv_file"])
columns = (
    config["xcols_fp"],
    config["xcols_mol"],
    config["xcols_type"],
    config["xcols_arch"],
    config["xcols_dft"],
    config["xcols_dope"],
)
raw, target = prepare_features_and_targets(
    df,
    *columns,
    config["ycols"],
    fingerprint_length=config["fingerprint_length"],
    scale_continuous=False,
)
train, test, y_train, y_test, train_ids, test_ids = split_devices(
    raw, target, df["No."].to_numpy(), config
)
assert test is not None and y_test is not None and test_ids is not None
settings = {
    name: config[name]
    for name in ("alpha", *(f"gamma_{block}" for block in FEATURE_BLOCKS))
}
krr_train, krr_test = train.copy(), test.copy()
offset = config["fingerprint_length"]
for block, names in zip(FEATURE_BLOCKS[1:], columns[1:], strict=True):
    end = offset + len(names)
    if block in {"mol", "dft"} and end > offset:
        features = slice(offset, end)
        scaler = StandardScaler().fit(train[:, features])
        krr_train[:, features] = scaler.transform(train[:, features])
        krr_test[:, features] = scaler.transform(test[:, features])
    offset = end

pairwise = build_krr_kernel(psd=True)
parameters = build_estimator("KRR", settings, columns).kernel_params


class HTMCovariance(Kernel):
    """
    Expose the fixed HTM pairwise covariance through the GP kernel API.
    """

    def __init__(self) -> None:
        pass

    @overload
    def __call__(
        self,
        x: np.ndarray,
        y: np.ndarray | None = None,
        eval_gradient: Literal[False] = False,
    ) -> np.ndarray: ...

    @overload
    def __call__(
        self,
        x: np.ndarray,
        y: np.ndarray | None = None,
        eval_gradient: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]: ...

    def __call__(
        self,
        x: np.ndarray,
        y: np.ndarray | None = None,
        eval_gradient: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """
        Evaluate the fixed PSD kernel between two device matrices.

        Parameters
        ----------
        x : np.ndarray
            Device features with one row per device.
        y : np.ndarray | None, optional
            Second feature matrix. None uses `x` on both axes.
        eval_gradient : bool, optional
            Include a gradient array for scikit-learn's kernel interface.

        Returns
        -------
        np.ndarray | tuple[np.ndarray, np.ndarray]
            Kernel matrix with one row per device in `x`. When requested,
            the gradient has an empty final axis because the kernel is fixed.
        """
        gram = np.array(
            [[pairwise(a, b, **parameters) for b in (x if y is None else y)] for a in x]
        )
        if eval_gradient:
            return gram, np.empty((*gram.shape, 0))
        return gram

    def diag(self, x: np.ndarray) -> np.ndarray:
        """
        Return self-covariances for the given devices.

        Parameters
        ----------
        x : np.ndarray
            Device features with one row per device.

        Returns
        -------
        np.ndarray
            One unit self-covariance per device.
        """
        return np.ones(len(x))

    def is_stationary(self) -> bool:
        """
        Indicate that Tanimoto similarity depends on the absolute inputs.
        """
        return False


covariance = HTMCovariance()
train_gram = covariance(krr_train)
test_gram = covariance(krr_test, krr_train)
combined_gram = covariance(np.vstack((krr_train, krr_test)))
print(
    "PSD eigenvalues, train and combined",
    np.linalg.eigvalsh(train_gram)[0],
    np.linalg.eigvalsh(combined_gram)[0],
)

# Score a noise grid by leave-one-out Gaussian log loss with fold-local scaling.
fp_length = config["fingerprint_length"]
fp = train[:, :fp_length]
counts = fp.sum(axis=1)
intersection = fp @ fp.T
union = counts[:, None] + counts - intersection
tanimoto = np.divide(intersection, union, out=np.ones_like(union), where=union > 0)
fixed_exponent = settings["gamma_fp"] * (1 - tanimoto)
continuous = []
offset = fp_length
for block, names in zip(FEATURE_BLOCKS[1:], columns[1:], strict=True):
    end = offset + len(names)
    weight = settings[f"gamma_{block}"]
    if weight:
        if block in {"mol", "dft"}:
            continuous.append((weight, train[:, offset:end]))
        else:
            fixed_exponent += weight * cdist(
                train[:, offset:end], train[:, offset:end], "sqeuclidean"
            )
    offset = end


def scaled_gram(mask: np.ndarray | slice) -> np.ndarray:
    """
    Build the training-cohort kernel matrix with fold-local scaling.

    Parameters
    ----------
    mask : np.ndarray | slice
        Boolean mask or slice selecting the rows used to fit the scalers.

    Returns
    -------
    np.ndarray
        Kernel matrix for all devices in the training cohort, including
        rows excluded from the scaler fit.
    """
    exponent = fixed_exponent.copy()
    for weight, values in continuous:
        scaled = StandardScaler().fit(values[mask]).transform(values)
        exponent += weight * cdist(scaled, scaled, "sqeuclidean")
    return np.exp(-exponent)


np.testing.assert_allclose(scaled_gram(slice(None)), train_gram, atol=1e-12)
noise_grid = np.unique(np.r_[np.geomspace(0.01, 100, 161), settings["alpha"]])
loss = np.zeros_like(noise_grid)
for held_out in range(len(train)):
    mask = np.arange(len(train)) != held_out
    fold_gram = scaled_gram(mask)
    eigenvalues, vectors = np.linalg.eigh(fold_gram[np.ix_(mask, mask)])
    cross = vectors.T @ fold_gram[mask, held_out]
    means = y_train[mask].mean()
    target = vectors.T @ (y_train[mask] - means)
    inverse = 1 / (eigenvalues[:, None] + noise_grid)
    pred_cv = means + (cross * target) @ inverse
    var = 1 + noise_grid - cross**2 @ inverse
    loss += 0.5 * (np.log(2 * np.pi * var) + (y_train[held_out] - pred_cv) ** 2 / var)
loss /= len(train)
selected = noise_grid[loss.argmin()]
for setting, noise in [
    ("matched paper alpha", settings["alpha"]),
    ("train-LOO-selected noise", selected),
]:
    center = y_train.mean()
    krr = KernelRidge(alpha=noise, kernel="precomputed").fit(
        train_gram, y_train - center
    )
    pred_krr = krr.predict(test_gram) + center
    gp = GaussianProcessRegressor(kernel=covariance, alpha=noise, optimizer=None)
    gp.fit(krr_train, y_train - center)
    pred, latent_std = gp.predict(krr_test, return_std=True)
    pred += center
    half_width = 1.959963984540054 * np.sqrt(latent_std**2 + noise)
    inside = np.abs(pred - y_test) <= half_width
    np.testing.assert_allclose(pred, pred_krr, rtol=0, atol=1e-10)
    print(
        setting,
        "noise",
        noise,
        "MAE",
        mean_absolute_error(y_test, pred),
        "RMSE",
        root_mean_squared_error(y_test, pred),
        "max mean difference",
        abs(pred - pred_krr).max(),
        "coverage",
        inside.sum(),
        len(inside),
        "width",
        (2 * half_width).mean(),
        "LOO log loss",
        loss[noise_grid == noise].item(),
    )

order = np.argsort(pred)
rows = np.arange(len(order))[::-1]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "pdf.fonttype": 42})
fig, ax = plt.subplots(figsize=(10.8, 6.4))
fig.subplots_adjust(left=0.145, right=0.95, top=0.77, bottom=0.22)
fig.text(
    0.145,
    0.925,
    "GPR uncertainty with the PSD HTM kernel",
    fontsize=22,
    weight="bold",
    color="#142C40",
)
fig.text(
    0.145,
    0.874,
    "Figure 6 split  ·  90 training devices  ·  10 held-out devices",
    fontsize=13,
    color="#415769",
)
for y in rows[::2]:
    ax.axhspan(y - 0.5, y + 0.5, color="#F2F6F8", zorder=0)
ax.errorbar(
    pred[order],
    rows,
    xerr=half_width[order],
    fmt="o",
    color="#06756F",
    ecolor="#419B94",
    elinewidth=2.3,
    capsize=4,
    markersize=7,
    zorder=3,
)
ax.scatter(
    y_test[order],
    rows + 0.14,
    marker="D",
    s=39,
    color="#263450",
    edgecolors="white",
    linewidths=0.6,
    zorder=4,
)
ax.set_yticks(rows, [str(d) for d in test_ids[order]])
ax.set_ylabel("Device ID", labelpad=12)
ax.set_xlabel("PCE (%)", labelpad=9)
ax.set_ylim(-0.6, len(rows) - 0.4)
ax.grid(axis="x", color="#DBE5EB", linewidth=0.8)
ax.set_axisbelow(True)
ax.spines[["left", "right", "top"]].set_visible(False)
ax.spines["bottom"].set_color("#A3B4BE")
ax.tick_params(length=0, pad=6)
legend = [
    Line2D(
        [0],
        [0],
        marker="o",
        color="#06756F",
        label="GPR prediction and nominal 95% interval",
    ),
    Line2D(
        [0], [0], marker="D", linestyle="none", color="#263450", label="Measured PCE"
    ),
]
ax.legend(
    handles=legend,
    loc="lower left",
    bbox_to_anchor=(-0.01, 1.015),
    frameon=False,
    ncol=2,
    fontsize=11,
    columnspacing=1.6,
)
fig.text(
    0.145,
    0.083,
    f"{inside.sum()} of {len(inside)} measurements fell inside their intervals. Intervals include modeled measurement noise.",
    fontsize=11,
    color="#415769",
)
fig.text(
    0.145,
    0.051,
    "Noise variance selected by leave-one-out validation on the training devices.",
    fontsize=10,
    color="#556A78",
)
for ext in ("png", "pdf"):
    fig.savefig(output / f"htm-psd-gpr-uncertainty.{ext}", dpi=220, facecolor="white")
