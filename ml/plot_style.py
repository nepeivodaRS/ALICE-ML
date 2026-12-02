"""Common figure style of the embedding-surrogate plots, sized for the analysis note.

Figures are drawn at their printed size (TEXTWIDTH wide, included with width=\\textwidth), so the font sizes below are
the sizes on paper. The text font is Libertinus Serif, as in the note, when TeX Live provides it; otherwise STIX.
"""
from pathlib import Path

import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

TEXTWIDTH = 6.5  # inches: A4 with 2.2 cm margins

COLOR = {"embedding": "k", "rc": "0.55", "binned": "#56B4E9", "gauss": "#E69F00", "mdn": "#009E73", "flow": "#0072B2",
         "flow_pt": "#CC79A7", "diffusion": "#D55E00"}
NAME = {"embedding": "embedding (test)", "rc": r"random-cone $\delta p_\mathrm{T}$", "binned": "binned embedding",
        "gauss": "Gaussian MLP", "mdn": "MDN", "flow": "normalising flow",
        "flow_pt": r"flow, $p_\mathrm{T}^\mathrm{pp}$ + event only", "diffusion": "diffusion model"}
GEV = r"(GeV/$c$)"
PTLAB = r"$p_\mathrm{T}^\mathrm{pp}$ " + GEV
PTAALAB = r"$p_\mathrm{T}^\mathrm{PbPb}$ " + GEV
YLAB = r"$y = p_\mathrm{T}^\mathrm{PbPb} - p_\mathrm{T}^\mathrm{pp}$ " + GEV
WIDTHLAB = r"$(q_{84}-q_{16})/2$ of $y$ " + GEV

_LIBERTINUS = Path("/usr/local/texlive/2026/texmf-dist/fonts/opentype/public/libertinus-fonts")


def apply():
    font = "STIXGeneral"
    math = {"mathtext.fontset": "stix"}
    files = [_LIBERTINUS / f"LibertinusSerif-{s}.otf" for s in ("Regular", "Italic", "Bold")]
    if all(f.exists() for f in files):
        for f in files:
            fm.fontManager.addfont(str(f))
        font = "Libertinus Serif"
        math = {"mathtext.fontset": "custom", "mathtext.rm": font, "mathtext.it": f"{font}:italic",
                "mathtext.bf": f"{font}:bold"}
    plt.rcParams.update({
        "font.family": font, **math, "pdf.fonttype": 3,
        "font.size": 8.5, "axes.labelsize": 8.5, "axes.titlesize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
        "legend.fontsize": 8, "legend.frameon": False, "legend.handlelength": 1.8, "legend.columnspacing": 1.0,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.minor.width": 0.4,
        "ytick.minor.width": 0.4, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True,
        "ytick.right": True, "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.4,
        "lines.linewidth": 1.1, "lines.markersize": 3, "savefig.dpi": 200,
        "figure.constrained_layout.use": True, "figure.constrained_layout.h_pad": 0.03,
        "figure.constrained_layout.w_pad": 0.03})


def figure(nrows, ncols, height, **kw):
    """a TEXTWIDTH-wide figure; constrained layout keeps labels and the legend inside it"""
    return plt.subplots(nrows, ncols, figsize=(TEXTWIDTH, height), **kw)


def legend_below(fig, handles=None, labels=None, ncol=None, axes=None):
    """one legend for the whole figure, below the panels, so that it never covers data; by default in as few rows as
    fit the width (at most 5 columns), with the entries spread evenly over the rows"""
    if handles is None:
        handles, labels = (axes or fig.axes)[0].get_legend_handles_labels()
    if ncol is None:
        n = len(labels)
        rows = -(-n // 5)
        ncol = -(-n // rows)
    fig.legend(handles, labels, loc="outside lower center", ncol=ncol)


def line(color, ls="-", marker=None, lw=1.1, label=""):
    return Line2D([], [], color=color, ls=ls, marker=marker, lw=lw, label=label)


def corner_text(ax, text, loc="upper left", **kw):
    x, ha = (0.04, "left") if "left" in loc else (0.96, "right")
    y, va = (0.95, "top") if "upper" in loc else (0.05, "bottom")
    ax.text(x, y, text, transform=ax.transAxes, ha=ha, va=va, fontsize=8,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1.0), **kw)


def pt_log_axis(ax, ticks=(5, 10, 20, 30, 50, 100, 200)):
    """Logarithmic jet-pT x axis labelled with plain numbers (30, 50, 100, ...) instead of 3x10^1 etc."""
    from matplotlib.ticker import FixedLocator, FormatStrFormatter, NullFormatter
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FormatStrFormatter("%g"))
    ax.xaxis.set_minor_formatter(NullFormatter())
