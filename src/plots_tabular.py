"""Figures for the tabular data (Participant 1).

Sizes follow a two-column paper: one column is about 3.4 in wide, the full
page width about 7.0 in. Figures are saved as vector PDF (fonts embedded as
TrueType, ``pdf.fonttype = 42``).

Course links
------------
* PW1 Lab B / PW3 task 2: matplotlib subplots, histograms, titles and axis
  labels with units, ``savefig``.
* PW3 task 3: Q-Q plot as the graphical normality check.
* PW3 task 4: show uncertainty on the plot (errorbar).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no window needed; works on any machine
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from .io_tabular import MAGIC_CLASS, MAGIC_FEATURES  # noqa: E402

try:  # one shared style for the whole team, if the file exists
    from .plot_style import apply_style  # type: ignore
except ImportError:  # fallback so this module also works alone
    def apply_style() -> None:
        plt.rcParams.update({
            "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
            "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
            "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
            "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False,
        })

# Okabe-Ito colours (readable for colour-blind readers) + line styles (readable in grey)
COLORS = {"g": "#0072B2", "h": "#D55E00"}
LINESTYLES = {"g": "-", "h": "--"}
LABELS = {"g": "gamma", "h": "hadron"}

AXIS_LABELS = {
    "fLength": "fLength [mm]",
    "fWidth": "fWidth [mm]",
    "fSize": r"fSize [$\log_{10}$ photoelectrons]",
    "fConc": "fConc [ratio]",
    "fConc1": "fConc1 [ratio]",
    "fAsym": "fAsym [mm]",
    "fM3Long": "fM3Long [mm]",
    "fM3Trans": "fM3Trans [mm]",
    "fAlpha": r"fAlpha [deg]",
    "fDist": "fDist [mm]",
}


def _save(fig, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_magic_distributions(
    df: pd.DataFrame,
    path: str | Path,
    features: tuple[str, ...] = ("fAlpha", "fLength", "fWidth", "fSize"),
) -> Path:
    """Figure 1: normalised histograms gamma vs hadron (one column wide).

    Each panel uses the same bins for both classes; the range is the 1st to
    99th percentile of the data, so extreme tail values do not squeeze the
    picture (say this in the caption). Dotted vertical lines mark the class
    medians.
    """
    apply_style()
    ncols = 2
    nrows = int(np.ceil(len(features) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.45, 1.55 * nrows), squeeze=False)
    for ax, feat in zip(axes.ravel(), features):
        lo, hi = np.percentile(df[feat], [1, 99])
        bins = np.linspace(lo, hi, 51)
        for cls in ("g", "h"):
            x = df.loc[df[MAGIC_CLASS] == cls, feat].to_numpy(dtype=float)
            ax.hist(x, bins=bins, density=True, histtype="stepfilled",
                    color=COLORS[cls], alpha=0.30, linewidth=0)
            ax.hist(x, bins=bins, density=True, histtype="step",
                    color=COLORS[cls], linestyle=LINESTYLES[cls], linewidth=1.0,
                    label=LABELS[cls])
            ax.axvline(np.median(x), color=COLORS[cls], linestyle=":", linewidth=0.9)
        ax.set_xlabel(AXIS_LABELS.get(feat, feat))
        ax.set_yticks([])
    for ax in axes[:, 0]:
        ax.set_ylabel("density")
    axes.ravel()[0].legend(frameon=False, loc="best")
    for ax in axes.ravel()[len(features):]:
        ax.axis("off")
    fig.tight_layout()
    return _save(fig, path)


def plot_magic_qq(
    df: pd.DataFrame,
    path: str | Path,
    features: tuple[str, ...] = ("fAlpha", "fLength", "fWidth", "fSize"),
) -> Path:
    """Supplementary figure: normal Q-Q plots (rows: classes, columns: features).

    If the data were normal the points would lie on the straight line. A
    curved, S-shaped or tail-bending pattern means skewness or heavy tails.
    """
    apply_style()
    fig, axes = plt.subplots(2, len(features), figsize=(7.0, 3.0), squeeze=False)
    for i, cls in enumerate(("g", "h")):
        for j, feat in enumerate(features):
            ax = axes[i, j]
            x = df.loc[df[MAGIC_CLASS] == cls, feat].to_numpy(dtype=float)
            stats.probplot(x, dist="norm", plot=ax)
            ax.set_title(f"{feat} ({LABELS[cls]})")
            pts, line = ax.get_lines()[0], ax.get_lines()[1]
            pts.set_markersize(1.5)
            pts.set_color(COLORS[cls])
            line.set_color("0.3")
            line.set_linewidth(0.8)
            ax.set_xlabel("theoretical quantiles" if i == 1 else "")
            ax.set_ylabel("ordered values" if j == 0 else "")
    fig.tight_layout()
    return _save(fig, path)


def plot_magic_correlation(
    corr: pd.DataFrame,
    path: str | Path,
) -> Path:
    """Supplementary figure: Spearman correlation matrix of the 10 features."""
    apply_style()
    fig, ax = plt.subplots(figsize=(3.45, 3.0))
    im = ax.imshow(corr.to_numpy(), vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set_xticks(range(len(corr)))
    ax.set_yticks(range(len(corr)))
    ax.set_xticklabels(corr.columns, rotation=90)
    ax.set_yticklabels(corr.index)
    fig.colorbar(im, ax=ax, label=r"Spearman $\rho$", shrink=0.85)
    fig.tight_layout()
    return _save(fig, path)


def plot_gwtc1_masses(
    summary: pd.DataFrame,
    path: str | Path,
    rho_text: str | None = None,
    label_events: tuple[str, ...] = ("GW150914", "GW170817", "GW170729"),
) -> Path:
    """Figure 2 (full width): (a) m1 vs m2, (b) distance vs chirp mass.

    Error bars are the 68 % limits from the catalogue (a) and from the Monte
    Carlo propagation (b). Colour is the network SNR, the same scale in both
    panels. The dashed line in (a) is m1 = m2 (mass ratio q = 1).
    ``rho_text`` is printed in (b), e.g. the Spearman coefficient. Only the
    events in ``label_events`` are named; with 11 points close together,
    labelling all of them makes the plot unreadable.
    """
    apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.9), constrained_layout=True)
    snr = summary["network_matched_filter_snr"].to_numpy(dtype=float)
    vmin, vmax = float(np.min(snr)), float(np.max(snr))

    # (a) component masses
    m1, m2 = summary["mass_1_source"].to_numpy(), summary["mass_2_source"].to_numpy()
    ax1.errorbar(
        m1, m2,
        xerr=[summary["mass_1_source_err_lo"].fillna(0), summary["mass_1_source_err_hi"].fillna(0)],
        yerr=[summary["mass_2_source_err_lo"].fillna(0), summary["mass_2_source_err_hi"].fillna(0)],
        fmt="none", ecolor="0.6", elinewidth=0.8, zorder=1,
    )
    lim = [min(m1.min(), m2.min()) * 0.8, m1.max() * 1.3]
    ax1.plot(lim, lim, color="0.5", linestyle="--", linewidth=0.8, zorder=0)
    sc = ax1.scatter(m1, m2, c=snr, cmap="viridis", vmin=vmin, vmax=vmax, s=26,
                     edgecolor="k", linewidth=0.4, zorder=3)
    for name, x, y in zip(summary["name"], m1, m2):
        if name in label_events:
            ax1.annotate(name, (x, y), xytext=(3, 3), textcoords="offset points", fontsize=6)
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlabel(r"$m_1$ (source frame) [$M_\odot$]")
    ax1.set_ylabel(r"$m_2$ (source frame) [$M_\odot$]")
    ax1.set_title("(a) component masses")

    # (b) distance vs chirp mass
    mc = summary["chirp_mass_med"].to_numpy()
    d = summary["luminosity_distance"].to_numpy()
    ax2.errorbar(
        mc, d,
        xerr=[summary["chirp_mass_err_lo"].fillna(0), summary["chirp_mass_err_hi"].fillna(0)],
        yerr=[summary["luminosity_distance_err_lo"].fillna(0), summary["luminosity_distance_err_hi"].fillna(0)],
        fmt="none", ecolor="0.6", elinewidth=0.8, zorder=1,
    )
    ax2.scatter(mc, d, c=snr, cmap="viridis", vmin=vmin, vmax=vmax, s=26,
                edgecolor="k", linewidth=0.4, zorder=3)
    for name, x, y in zip(summary["name"], mc, d):
        if name in label_events:
            ax2.annotate(name, (x, y), xytext=(3, 3), textcoords="offset points", fontsize=6)
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlabel(r"chirp mass (source frame) [$M_\odot$]")
    ax2.set_ylabel("luminosity distance [Mpc]")
    ax2.set_title("(b) distance vs chirp mass")
    if rho_text:
        ax2.text(0.04, 0.95, rho_text, transform=ax2.transAxes, va="top", fontsize=7)

    fig.colorbar(sc, ax=[ax1, ax2], label="network SNR", pad=0.02, shrink=0.9)
    return _save(fig, path)
