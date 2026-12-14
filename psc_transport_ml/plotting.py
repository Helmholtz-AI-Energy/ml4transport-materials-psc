import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import gridspec, ticker
from scipy.stats import pearsonr
from sklearn.metrics import mean_squared_error


def plot(
    x: np.ndarray,
    y: np.ndarray,
    x2: np.ndarray | None,
    y2: np.ndarray | None,
    plot_name: str | Path,
    labels_plot: list[str],
) -> None:
    """
    Save an experimental-versus-predicted PCE parity plot.

    Parameters
    ----------
    x : np.ndarray
        Observed CV PCE values in percentage points.
    y : np.ndarray
        Predicted CV PCE values in percentage points.
    x2 : np.ndarray | None
        Observed held-out PCE values, if present.
    y2 : np.ndarray | None
        Predicted held-out PCE values, if present.
    plot_name : str | Path
        Destination PNG path.
    labels_plot : list[str]
        Labels for the CV and optional test series.
    """
    # set up figure
    plt.figure()
    gs = gridspec.GridSpec(1, 1)
    ax = plt.subplot(gs[0])
    ax.tick_params(
        axis="both", which="major", direction="in", labelsize=8, pad=2, length=5
    )
    # calculate metrics of train set
    r, _ = pearsonr(x, y)
    rmse = math.sqrt(mean_squared_error(x, y))
    # set up max and min values of plot
    ma = np.max([x.max(), y.max()]) + 0.5
    mi = np.min([x.min(), y.min()]) - 0.5
    # options for plot_target_predictions
    ax.set_xlabel(r"Experimental PCE (%)", size=12, labelpad=2)
    ax.set_ylabel(r"Predicted PCE  (%)", size=12, labelpad=2)
    ax.set_xlim(mi, ma)
    ax.set_ylim(mi, ma)
    ax.set_aspect("equal")
    ax.annotate(
        f"{labels_plot[0]:>5s}: $r$ = {r:.2f}. $rmse$ = {rmse:.1f}%",
        xy=(0.03, 0.93),
        xycoords="axes fraction",
        size=12,
        color="C0",
    )
    # plot train data
    ax.plot(
        np.arange(mi, ma + 0.5, 0.5), np.arange(mi, ma + 0.5, 0.5), color="k", ls="--"
    )
    ax.scatter(x, y, color="C0")
    # plot test set data, if any
    if x2 is not None:
        assert y2 is not None
        r2, _ = pearsonr(x2, y2)
        rmse2 = math.sqrt(mean_squared_error(x2, y2))
        ax.scatter(x2, y2, color="C1")
        ax.annotate(
            f"{labels_plot[1]:>5s}: $r$ = {r2:.2f}. $rmse$ = {rmse2:.1f}%",
            xy=(0.03, 0.87),
            xycoords="axes fraction",
            size=12,
            color="C1",
        )
    # set up tick options
    xtickmaj = ticker.MaxNLocator(10)
    xtickmin = ticker.AutoMinorLocator(5)
    ytickmaj = ticker.MaxNLocator(10)
    ytickmin = ticker.AutoMinorLocator(5)
    ax.xaxis.set_major_locator(xtickmaj)
    ax.xaxis.set_minor_locator(xtickmin)
    ax.yaxis.set_major_locator(ytickmaj)
    ax.yaxis.set_minor_locator(ytickmin)
    ax.xaxis.set_ticks_position("both")
    ax.yaxis.set_ticks_position("both")
    ax.tick_params(
        axis="both", which="minor", direction="in", labelsize=20, pad=10, length=2
    )
    plt.savefig(plot_name, dpi=600, bbox_inches="tight")
    plt.close()
