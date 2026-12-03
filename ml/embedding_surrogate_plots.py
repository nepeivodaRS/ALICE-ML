"""Figures of the embedding surrogate for one dataset, from the saved results (no training).

ml/embedding_surrogate.py writes results.json and test_samples.npz to output/embedding_surrogate/<tag>/ and calls
make_all() at the end; run this script to redraw the figures after a change of style.

Usage: python ml/embedding_surrogate_plots.py --tag response_dataset_N100
"""
import json
from pathlib import Path

import config
import numpy as np
import plot_style as ps
from plot_style import COLOR, NAME, PTAALAB, PTLAB, WIDTHLAB, YLAB

FEAT_PLOTS = [("z_lead_pp", r"leading-particle fraction $z_\mathrm{lead}$"), ("n_const_pp", "pp-jet multiplicity"),
              ("girth_pp", "pp-jet girth"), ("rho_bkg", r"$\rho_\mathrm{bkg}$ (GeV/$c$ per unit area)")]


def width(a):
    q16, q84 = np.percentile(a, [16, 84])
    return 0.5 * (q84 - q16)


def make_all(outdir, show=False):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    ps.apply()
    outdir = Path(outdir)
    with open(outdir / "results.json") as f:
        res = json.load(f)
    S = np.load(outdir / "test_samples.npz")
    info, met = res["info"], res["metrics"]
    MODELS = [m for m in NAME if m != "embedding" and f"gen_{m}" in S]
    # a figure shows only the models its text discusses, so that the lines stay distinguishable
    def pick(*names):
        return [m for m in names if m in MODELS]
    HIST_M = pick("rc", "gauss", "mdn", "flow", "diffusion")  # y distributions: shape of the response
    COL_M = pick("rc", "binned", "mdn", "flow", "diffusion")  # response-matrix columns and folded spectrum
    LINE_M = [m for m in MODELS if m != "flow_pt"]  # moments and distances against pT_pp and N
    FEAT_M = pick("rc", "binned", "mdn", "flow", "flow_pt")  # dependence on the jet and event properties
    PT_BINS = np.array(info["pt_bins"])
    MEAS = np.array(info["meas_bins"])
    R = {k: np.array(v) for k, v in res["response"].items()}
    y_te, pt_te, gen = S["y"], S["pt"], {m: S[f"gen_{m}"] for m in MODELS}
    nb = len(PT_BINS) - 1
    ptc = 0.5 * (PT_BINS[1:] + PT_BINS[:-1])
    args = type("A", (), {"outdir": str(outdir), "show": show})()

    def save(fig, name):
        fig.savefig(outdir / f"{name}.pdf")
        config.save_figure(fig, args, name)

    def bin_label(i):
        return rf"${PT_BINS[i]:.0f} \leq p_\mathrm{{T}}^\mathrm{{pp}} < {PT_BINS[i + 1]:.0f}$ GeV/$c$"

    # 1. y distributions in pT_pp bins, each with the ratio of every model to the embedding below it
    ncol = (nb + 1) // 2
    fig = plt.figure(figsize=(ps.TEXTWIDTH, 5.6))
    outer = fig.add_gridspec(2, ncol)
    # y range from the embedded tails, in steps of 5 GeV/c
    lo = 5 * np.floor(np.quantile(y_te, 0.0005) / 5) - 5
    hi = 5 * np.ceil(np.quantile(y_te, 0.9995) / 5) + 5
    for i in range(2 * ncol):
        sub = outer[i // ncol, i % ncol].subgridspec(2, 1, height_ratios=[2.6, 1], hspace=0.05)
        ax = fig.add_subplot(sub[0])
        axr = fig.add_subplot(sub[1], sharex=ax)
        if i >= nb:
            ax.axis("off")
            axr.axis("off")
            continue
        s = (pt_te >= PT_BINS[i]) & (pt_te < PT_BINS[i + 1])
        # ratio in bins of 3 to 7.5 GeV/c (wider for fewer jets), shown where the embedding has at least 15 jets;
        # the distributions above use half that bin width
        w = 1.5 * np.clip(np.round(120 / np.sqrt(s.sum())), 2, 5)
        edges = np.arange(lo, hi + w / 4, w / 2)
        ax.hist(y_te[s], edges, density=True, histtype="stepfilled", color="0.82", label=NAME["embedding"])
        r_edges = np.arange(lo, hi + w / 2, w)
        n_emb = np.histogram(y_te[s], r_edges)[0].astype(float)
        ok = n_emb >= 15
        n_div = np.where(ok, n_emb, np.nan)
        # band: expected +-1 sigma spread of the ratio for a model equal to the embedding (one sample per test jet)
        rel = np.sqrt(2 / n_div)
        axr.stairs(1 + rel, r_edges, baseline=1 - rel, fill=True, color="0.82", lw=0)
        axr.axhline(1, color="k", lw=0.6)
        for m in HIST_M:
            ax.hist(gen[m][s], edges, density=True, histtype="step", color=COLOR[m], lw=0.9, label=NAME[m])
            axr.stairs(np.histogram(gen[m][s], r_edges)[0] / n_div, r_edges, color=COLOR[m], lw=0.9)
        ax.set_yscale("log")
        ax.set_ylim(2e-5, 0.6)
        ax.set_xlim(lo, hi)
        ax.xaxis.set_major_locator(plt.MultipleLocator(20))
        axr.set_ylim(0.4, 1.6)
        axr.set_yticks([0.5, 1, 1.5])
        ax.tick_params(labelbottom=False)
        ps.corner_text(ax, f"{PT_BINS[i]:.0f}\u2013{PT_BINS[i + 1]:.0f} GeV/$c$\n{s.sum()} jets", "upper right")
        if i % ncol == 0:
            ax.set_ylabel("probability density")
            axr.set_ylabel("model / emb.")
        if i >= ncol or i + ncol >= nb:
            axr.set_xlabel(r"$y$ " + ps.GEV)
    ps.legend_below(fig, *fig.axes[0].get_legend_handles_labels())
    save(fig, "y_in_pt_bins")

    # 2. moments and distances against pT_pp
    fig, axs = ps.figure(2, 3, 4.3, sharex=True)
    panels = [("median", r"median of $y$ " + ps.GEV), ("width", WIDTHLAB),
              ("q025", r"$q_{2.5}$ of $y$ " + ps.GEV), ("q975", r"$q_{97.5}$ of $y$ " + ps.GEV)]
    for ax, (k, lab) in zip(axs.flat[:4], panels):
        ax.plot(ptc, [v[k] for v in met["embedding"]["vs_pt"]], "k-o", lw=1.6, label=NAME["embedding"])
        for m in LINE_M:
            ax.plot(ptc, [v[k] for v in met[m]["vs_pt"]], "--o", ms=2.5, color=COLOR[m], label=NAME[m])
        ax.set_ylabel(lab)
    for m in LINE_M:
        axs.flat[4].plot(ptc, met[m]["w1_vs_pt"], "-o", ms=2.5, color=COLOR[m])
        axs.flat[5].plot(ptc, met[m]["tv_vs_pt"], "-o", ms=2.5, color=COLOR[m])
    axs.flat[4].plot(ptc, met["embedding"]["w1_floor_vs_pt"], "k:", lw=1.4, label="statistical floor")
    axs.flat[5].plot(ptc, met["embedding"]["tv_floor_vs_pt"], "k:", lw=1.4)
    axs.flat[4].set_ylabel(r"$W_1$ to the embedding " + ps.GEV)
    axs.flat[5].set_ylabel("total variation of the column")
    for ax in axs.flat[4:]:
        ax.set_yscale("log")
    for ax in axs.flat:
        ps.pt_log_axis(ax)
    for ax in axs[1]:
        ax.set_xlabel(PTLAB)
    h, l = axs.flat[0].get_legend_handles_labels()
    h2, l2 = axs.flat[4].get_legend_handles_labels()
    ps.legend_below(fig, h + h2, l + l2)
    save(fig, "moments_vs_pt")

    # 3. response matrices
    show_m = ["embedding"] + MODELS
    ncol = (len(show_m) + 1) // 2
    fig, axs = ps.figure(2, ncol, 3.7, sharex=True, sharey=True)
    for i, (ax, m) in enumerate(zip(axs.flat, show_m)):
        M = R[m][1:]
        im = ax.pcolormesh(PT_BINS, MEAS, np.where(M > 0, M, np.nan), norm=LogNorm(1e-4, 1), cmap="viridis",
                           shading="flat", rasterized=True)
        ax.plot(PT_BINS[[0, -1]], PT_BINS[[0, -1]], "w-", lw=0.6)
        ps.pt_log_axis(ax)
        ax.grid(False)
        ax.set_title(NAME[m], fontsize=8.5)
        if i % ncol == 0:
            ax.set_ylabel(PTAALAB)
        if i >= ncol:
            ax.set_xlabel(PTLAB)
    for ax in list(axs.flat)[len(show_m):]:
        ax.axis("off")
    fig.colorbar(im, ax=axs, shrink=0.8, aspect=30, pad=0.01,
                 label=r"P($p_\mathrm{T}^\mathrm{PbPb}$ bin | $p_\mathrm{T}^\mathrm{pp}$ bin)")
    save(fig, "response_matrices")

    # 4. response-matrix columns
    mc = 0.5 * (MEAS[1:] + MEAS[:-1])
    if PT_BINS[0] >= 30 and nb >= 6:
        cols = [0, 2, 4, 5]
    elif nb > 6:
        cols = [1, 2, 4, 6]
    else:
        cols = list(range(min(4, nb)))
    fig, axs = ps.figure(2, 2, 4.2)
    for ax, i in zip(axs.flat, cols):
        ax.step(mc, R["embedding"][1:, i], where="mid", color="k", lw=1.6, label=NAME["embedding"])
        for m in COL_M:
            ax.step(mc, R[m][1:, i], where="mid", color=COLOR[m], lw=0.9, label=NAME[m])
        ax.set_yscale("log")
        ax.set_ylim(1e-4, 1)
        ax.set_xlim(max(MEAS[0], PT_BINS[i] - 50), min(MEAS[-1], PT_BINS[i + 1] + 60))
        ps.corner_text(ax, bin_label(i) + f"\nnot found: {R['embedding'][0, i]:.3f}", "upper right")
        ax.set_xlabel(PTAALAB)
        ax.set_ylabel(r"fraction per 5 GeV/$c$")
    ps.legend_below(fig)
    save(fig, "response_columns")

    # 5. PIT (the binned embedding is calibrated by construction and left out)
    PIT_M = [m for m in MODELS if m != "binned"]
    ncol = (len(PIT_M) + 1) // 2
    fig, axs = ps.figure(2, ncol, 3.0, sharex=True, sharey=True)
    for i, ax in enumerate(axs.flat):
        if i >= len(PIT_M):
            ax.axis("off")
            continue
        m = PIT_M[i]
        ax.hist(S[f"pit_{m}"], np.linspace(0, 1, 21), density=True, color=COLOR[m], alpha=0.85)
        ax.axhline(1, color="k", lw=0.7)
        ax.set_ylim(0, 2.6)
        ax.set_title(NAME[m], fontsize=8.5)
        ps.corner_text(ax, f"KS {met[m]['pit_ks']:.3f}\ncov. 68%: {met[m]['cover68']:.2f}", "upper right")
        if i % ncol == 0:
            ax.set_ylabel("density")
        if i >= ncol:
            ax.set_xlabel(r"PIT $= F(y_\mathrm{true}\mid\boldsymbol{x})$")
        elif i + ncol >= len(PIT_M):
            ax.xaxis.set_tick_params(labelbottom=True)
    save(fig, "pit")

    # 6. dependence on jet and event features, 20 (or the lowest pT_pp) <= pT_pp < 60 GeV/c
    window = (pt_te >= max(20, PT_BINS[0])) & (pt_te < 60)
    fig, axs = ps.figure(2, 4, 3.9, sharey="row")
    for j, (feat, lab) in enumerate(FEAT_PLOTS):
        v = S[f"feat_{feat}"]
        qe = np.unique(np.quantile(v[window], np.linspace(0, 1, 9)))
        c = 0.5 * (qe[1:] + qe[:-1])
        for k, q in enumerate(("median", "width")):
            ax = axs[k, j]
            f = np.median if q == "median" else width
            for m, arr in [("embedding", y_te)] + [(n, gen[n]) for n in FEAT_M]:
                vals = [f(arr[window & (v >= a) & (v <= b)]) if (window & (v >= a) & (v <= b)).sum() > 30 else np.nan
                        for a, b in zip(qe[:-1], qe[1:])]
                ax.plot(c, vals, "-o" if m == "embedding" else "--o", ms=2.5, color=COLOR[m],
                        lw=1.6 if m == "embedding" else 0.9, label=NAME[m])
            if k == 1:
                ax.set_xlabel(lab)
            if j == 0:
                ax.set_ylabel(r"median of $y$ " + ps.GEV if q == "median" else WIDTHLAB)
    ps.legend_below(fig)
    save(fig, "feature_dependence")

    # 6b. decomposition of the embedded response
    fig, axs = ps.figure(1, 2, 2.6)
    CC = {"bkg": ("#0072B2", r"background in the jet $\Sigma_\mathrm{soft}-\rho_\mathrm{bkg}A$"),
          "vecsum": ("#CC79A7", r"vector sum $p_\mathrm{T}^\mathrm{raw}-\Sigma_\mathrm{soft}-\Sigma_\mathrm{pp}$"),
          "rhoshift": ("#E69F00", r"$\rho$ shift $-(\rho-\rho_\mathrm{bkg})A$"),
          "lost": ("#009E73", r"lost pp-jet $p_\mathrm{T}$: $\Sigma_\mathrm{pp}-p_\mathrm{T}^\mathrm{pp}$")}
    CC = {c: v for c, v in CC.items() if c in met["decomposition"]}
    for k, key in enumerate(("median", "width")):
        axs[k].plot(ptc, [v[key] for v in met["embedding"]["vs_pt"]], "k-o", lw=1.6, label=r"total $y$ (embedding)")
        for c, (col, lab) in CC.items():
            axs[k].plot(ptc, [v[key] for v in met["decomposition"][c]], "-o", color=col, label=lab)
        axs[k].axhline(met["dpt_rc"][key], color="0.5", ls=":", lw=1.4, label=r"random cone $\delta p_\mathrm{T}$")
        ps.pt_log_axis(axs[k])
        axs[k].set_xlabel(PTLAB)
        axs[k].set_ylabel((r"median " if key == "median" else r"$(q_{84}-q_{16})/2$ ") + ps.GEV)
    ps.legend_below(fig, ncol=3)
    save(fig, "decomposition")

    # 7. efficiency and folded spectrum
    fold = met["fold"]
    spec_edges = np.array(fold["edges"])
    h_emb = np.array(fold["embedding"])
    tbin_all = S["tbin_all"]
    fig, axs = ps.figure(1, 3, 2.7)
    ax = axs[0]
    ax.plot(ptc, met["embedding"]["eff_vs_pt"], "k-o", lw=1.6)
    for lab, key, col in [("binned (train)", "eff_binned", COLOR["binned"]), ("MLP classifier", "eff_mlp", COLOR["flow"])]:
        ax.plot(ptc, [S[key][tbin_all == i].mean() for i in range(nb)], "--o", ms=2.5, color=col, label=lab)
    ps.pt_log_axis(ax)
    ax.set_xlabel(PTLAB)
    ax.set_ylabel("matching efficiency")
    ax.legend(loc="lower right")
    axs[1].stairs(h_emb, spec_edges, color="k", lw=1.6, label=NAME["embedding"])
    # ratio in merged bins of at least 200 embedded jets (the sparse tail is left out); band: statistical uncertainty
    # of the test embedding
    groups, acc = [0], 0
    for j, n in enumerate(h_emb):
        acc += n
        if acc >= 200:
            groups.append(j + 1)
            acc = 0
    r_edges = spec_edges[groups]
    r_emb = np.add.reduceat(h_emb, groups[:-1])
    err = 1 / np.sqrt(np.maximum(r_emb, 1))
    axs[2].stairs(1 + err, r_edges, baseline=1 - err, fill=True, color="0.85", lw=0, label="test statistics")
    for m in COL_M:
        h = np.array(fold[m])
        axs[1].stairs(h, spec_edges, color=COLOR[m], lw=0.9, label=NAME[m])
        axs[2].stairs(np.add.reduceat(h, groups[:-1]) / np.maximum(r_emb, 1), r_edges, color=COLOR[m], lw=0.9)
    axs[1].set_yscale("log")
    axs[1].set_xlabel(PTAALAB)
    axs[1].set_ylabel(r"jets per 5 GeV/$c$")
    axs[2].axhline(1, color="k", lw=0.7)
    axs[2].set_xlim(r_edges[0], r_edges[-1])
    axs[2].set_ylim(0.7, 1.3)
    axs[2].set_xlabel(PTAALAB)
    axs[2].set_ylabel("model / embedding")
    h, l = axs[1].get_legend_handles_labels()
    h2, l2 = axs[2].get_legend_handles_labels()
    ps.legend_below(fig, h + h2, l + l2)
    save(fig, "efficiency_spectrum")

    # 7b. mixed background levels: median, width and W1 against the number of soft events
    if "vs_nsoft" in met["embedding"]:
        nsc = [0.5 * (a + b) for a, b in info["nsoft_slices"]]
        fig, axs = ps.figure(1, 3, 2.7)
        for k, (q, lab) in enumerate([("median", r"median of $y$ " + ps.GEV), ("width", WIDTHLAB)]):
            axs[k].plot(nsc, [v[q] for v in met["embedding"]["vs_nsoft"]], "k-o", lw=1.6, label=NAME["embedding"])
            for m in LINE_M:
                axs[k].plot(nsc, [v[q] for v in met[m]["vs_nsoft"]], "--o", ms=2.5, color=COLOR[m], label=NAME[m])
            axs[k].set_ylabel(lab)
        for m in LINE_M:
            axs[2].plot(nsc, met[m]["w1_vs_nsoft"], "-o", ms=2.5, color=COLOR[m])
        axs[2].set_yscale("log")
        axs[2].set_ylabel(r"$W_1$ to the embedding " + ps.GEV)
        for ax in axs:
            ax.set_xlabel(r"number of soft events $N$")
        ps.legend_below(fig)
        save(fig, "vs_nsoft")

    # 8. learning curves
    hist = res["histories"]
    keys = list(hist)
    ncol = (len(keys) + 1) // 2
    fig, axs = ps.figure(2, ncol, 3.2)
    for i, ax in enumerate(axs.flat):
        if i >= len(keys):
            ax.axis("off")
            continue
        k = keys[i]
        h = hist[k]
        ax.plot(h["train"], "--", color=COLOR.get(k, "0.3"), label="training")
        ax.plot(h["val"], "-", color=COLOR.get(k, "0.3"), label="validation")
        ax.axvline(h["best"], color="0.6", lw=0.7)
        ax.set_title(NAME.get(k, "efficiency classifier"), fontsize=8.5)
        if i >= ncol:
            ax.set_xlabel("epoch")
        if i % ncol == 0:
            ax.set_ylabel("loss")
    ps.legend_below(fig, *axs.flat[0].get_legend_handles_labels(), ncol=2)
    save(fig, "learning_curves")


if __name__ == "__main__":
    parser = config.make_parser(__doc__.splitlines()[0], default_input="response_dataset")
    parser.add_argument("--tag", default="response_dataset_N100")
    a = parser.parse_args()
    make_all(Path(a.outdir).expanduser() / "embedding_surrogate" / a.tag, a.show)
