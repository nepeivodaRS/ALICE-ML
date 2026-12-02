"""Embedding surrogate: comparison of the background levels and cost of the embedding itself.

Reads output/embedding_surrogate/response_dataset_<tag>/results.json written by ml/embedding_surrogate.py and the
production logs of sim/run_response_dataset.sh (CPU time of the embedding). Writes to
output/embedding_surrogate/summary/: vs_nsoft.pdf (distance to the embedding against the number of soft events, fixed-N
models and the one model trained on the mixed sample), y_vs_pt_all_N.pdf (median and width of the response against
the pp-jet pT for every background level), vs_train_size.pdf (N = 100 trained on a fraction of the embedded
events) and summary.json (also the embedding cost per jet). Figure style: ml/plot_style.py.

Usage: python ml/embedding_surrogate_summary.py
"""
import json
import re

import config
import numpy as np

parser = config.make_parser(__doc__.splitlines()[0], default_input="response_dataset")
args = parser.parse_args()
base = config.prepare_outdir(args) / "embedding_surrogate"
args.outdir = str(base / "summary")
outdir = config.prepare_outdir(args)
TAGS = {"N20": 20, "N60": 60, "N100": 100, "Nmix120": None}
res = {}
for t in TAGS:
    p = base / f"response_dataset_{t}" / "results.json"
    if p.exists():
        with open(p) as f:
            res[t] = json.load(f)
print("results:", ", ".join(res) or "none")

# embedding cost from the production logs: rows and wall time at the last progress line of every chunk
cost = {}
logdir = config.resolve_input(args.input) / "logs"
for t in TAGS:
    rows, secs, events = 0, 0., 0
    for log in sorted(logdir.glob(f"{t}_*.log")):
        txt = log.read_text(errors="ignore")
        load = re.search(r"loaded in (\d+) s", txt)
        prog = re.findall(r"^event (\d+), (\d+) pp jets, (\d+) s$", txt, re.M)
        if not load or len(prog) < 2:
            continue
        (e0, _, _), (e1, r1, s1) = prog[0], prog[-1]
        rows += int(r1)
        secs += float(s1) - float(load.group(1))
        events += int(e1) - int(e0)
    if rows:
        cost[t] = {"ms_per_pp_jet": 1e3 * secs / rows, "ms_per_event": 1e3 * secs / events, "cpu_s": secs,
                   "events": events, "pp_jets": rows}
print("embedding cost (one CPU core):", {t: f"{c['ms_per_pp_jet']:.2f} ms per pp jet" for t, c in cost.items()})

import plot_style as ps  # noqa: E402
from matplotlib.ticker import FormatStrFormatter, LogLocator, NullFormatter  # noqa: E402
from plot_style import COLOR, NAME, PTLAB, WIDTHLAB  # noqa: E402

ps.apply()
fixed = [t for t in TAGS if TAGS[t] and t in res]
models = [m for m in NAME if m != "embedding" and any(m in res[t]["metrics"] for t in res)]
summary = {"cost": cost, "per_tag": {}}
for t, r in res.items():
    summary["per_tag"][t] = {"rho_mean": r["info"]["rho_mean"],
                             **{m: {k: r["metrics"][m].get(k) for k in ("w1", "ks", "tv", "nll", "pit_ks", "cover68",
                                                                         "us_per_jet")}
                                for m in models if m in r["metrics"]}}
with open(outdir / "summary.json", "w") as f:
    json.dump(summary, f, indent=1)

MEDLAB = r"median of $y$ " + ps.GEV
if fixed or "Nmix120" in res:
    # median, width and W1 against N: markers for the models trained at one fixed N (slightly shifted in N so that
    # they do not hide each other), dashed lines for the one model trained on the mixed sample, in slices of N
    mix = res.get("Nmix120", {}).get("metrics", {})
    nsc = [0.5 * (a + b) for a, b in res["Nmix120"]["info"]["nsoft_slices"]] if mix else []
    fig, axs = ps.figure(1, 3, 2.9)
    for k, (key, lab) in enumerate([("median", MEDLAB), ("width", WIDTHLAB),
                                    ("w1", r"$W_1$ to the embedding " + ps.GEV)]):
        ax = axs[k]
        if key != "w1":
            ax.plot([TAGS[t] for t in fixed], [res[t]["metrics"]["embedding"]["all"][key] for t in fixed], "ks", ms=4)
            if "vs_nsoft" in mix.get("embedding", {}):
                ax.plot(nsc, [v[key] for v in mix["embedding"]["vs_nsoft"]], "k-", lw=1.6)
        for j, m in enumerate(models):
            dx = 1.2 * (j - (len(models) - 1) / 2)
            pts = [(TAGS[t] + dx, res[t]["metrics"][m]["w1"] if key == "w1" else res[t]["metrics"][m]["all"][key])
                   for t in fixed if m in res[t]["metrics"]]
            if pts:
                ax.plot(*zip(*pts), "o", color=COLOR[m], ms=3.5)
            if "vs_nsoft" in mix.get(m, {}):
                ys = mix[m]["w1_vs_nsoft"] if key == "w1" else [v[key] for v in mix[m]["vs_nsoft"]]
                ax.plot(nsc, ys, "--", color=COLOR[m], lw=1.0)
        if key == "w1":
            ax.set_yscale("log")
        ax.set_xlabel(r"number of soft events $N$")
        ax.set_ylabel(lab)
    handles = [ps.line("k", "-", "s", 1.6, NAME["embedding"])] + [ps.line(COLOR[m], "--", "o", 1.0, NAME[m])
                                                                   for m in models]
    handles += [ps.line("0.4", "none", "o", label="one model per fixed $N$"),
                ps.line("0.4", "--", None, 1.0, "one model, mixed sample")]
    ps.legend_below(fig, handles, [h.get_label() for h in handles])
    fig.savefig(outdir / "vs_nsoft.pdf")
    config.save_figure(fig, args, "vs_nsoft")

if fixed:
    # median and width against pT_pp for every fixed N: colour for N, line style for embedding / flow / random cone
    NCOL = {"N20": "#35B779", "N60": "#31688E", "N100": "#440154"}
    STY = {"embedding": ("-", "o", 1.4), "flow": ("--", None, 1.1), "rc": (":", None, 1.1)}
    fig, axs = ps.figure(1, 2, 2.7)
    for t in fixed:
        r = res[t]
        b = np.array(r["info"]["pt_bins"])
        c = 0.5 * (b[1:] + b[:-1])
        for k, key in enumerate(("median", "width")):
            for m, (ls, mk, lw) in STY.items():
                if m in r["metrics"]:
                    axs[k].plot(c, [v[key] for v in r["metrics"][m]["vs_pt"]], ls=ls, marker=mk, ms=2.5, lw=lw,
                                color=NCOL[t])
    for ax, lab in zip(axs, (MEDLAB, WIDTHLAB)):
        ax.set_xscale("log")
        ax.set_xlabel(PTLAB)
        ax.set_ylabel(lab)
    handles = [ps.line(NCOL[t], "-", None, 2.0, f"$N = {TAGS[t]}$") for t in fixed]
    handles += [ps.line("0.3", ls, mk, lw, NAME[m]) for m, (ls, mk, lw) in STY.items()]
    ps.legend_below(fig, handles, [h.get_label() for h in handles], ncol=len(handles))
    fig.savefig(outdir / "y_vs_pt_all_N.pdf")
    config.save_figure(fig, args, "y_vs_pt_all_N")

# how much embedding the surrogate needs: N = 100 trained on a fraction of the embedded events, several seeds (the
# seed changes the subsample and the initialisation); points: mean over seeds, bars: standard deviation
fr = {}
for p in sorted(base.glob("response_dataset_N100_frac*/results.json")) + sorted(base.glob("response_dataset_N100_s*/results.json")):
    with open(p) as f:
        r = json.load(f)
    fr.setdefault(r["info"]["train_frac"], []).append(r)
if "N100" in res:
    fr.setdefault(1.0, []).append(res["N100"])
if len(fr) > 1:
    fracs = sorted(fr)
    ntr = [float(np.mean([r["info"]["n_matched"]["train"] for r in fr[f]])) for f in fracs]
    keys = ("w1", "ks", "tv", "pit_ks", "nll")

    def agg(f, m, k):
        v = [r["metrics"][m].get(k) for r in fr[f] if m in r["metrics"] and r["metrics"][m].get(k) is not None]
        return (float(np.mean(v)), float(np.std(v)), len(v)) if v else (None, None, 0)
    summary["vs_train_frac"] = {str(f): {"n_matched_train": n, **{m: {k: agg(f, m, k) for k in keys} for m in models}}
                                for f, n in zip(fracs, ntr)}
    with open(outdir / "summary.json", "w") as fo:
        json.dump(summary, fo, indent=1)
    full = res.get("N100", fr[1.0][0])["metrics"]["embedding"]
    fig, axs = ps.figure(2, 2, 4.2, sharex=True)
    TR_M = [m for m in ("binned", "gauss", "mdn", "flow", "flow_pt", "diffusion") if m in models]
    for ax, (key, lab) in zip(axs.flat, [("w1", r"$W_1$ to the embedding " + ps.GEV), ("ks", "KS distance"),
                                         ("tv", "total variation of the columns"), ("pit_ks", "PIT KS distance")]):
        for j, m in enumerate(TR_M):
            pts = [(n, *agg(f, m, key)[:2]) for f, n in zip(fracs, ntr) if agg(f, m, key)[2]]
            if len(pts) > 1:
                x, y, e = map(np.array, zip(*pts))
                ax.errorbar(x * (1 + 0.05 * (j - (len(TR_M) - 1) / 2)), y, yerr=e, fmt="-o", ms=2.5, lw=0.9,
                            capsize=1.5, elinewidth=0.7, color=COLOR[m], label=NAME[m])
        floor = {"w1": full.get("w1_floor"), "ks": full.get("ks_floor"),
                 "tv": float(np.mean(full["tv_floor_vs_pt"][1:]))}.get(key)
        if floor:
            ax.axhline(floor, color="k", ls=":", lw=1.2, label="statistical floor")
        ax.set_xscale("log")
        ax.set_xlim(min(ntr) / 1.6, max(ntr) * 1.6)
        if key != "tv":  # the TV spans less than a factor of two: linear
            ax.set_yscale("log")
            ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
            ax.yaxis.set_major_formatter(FormatStrFormatter("%g"))
            ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_ylabel(lab)
    for ax in axs[1]:
        ax.set_xlabel("matched embedded jets used for training")
    h, l = axs[0, 0].get_legend_handles_labels()
    ps.legend_below(fig, h[1:] + h[:1], l[1:] + l[:1])
    fig.savefig(outdir / "vs_train_size.pdf")
    config.save_figure(fig, args, "vs_train_size")
print(f"wrote {outdir}")
