"""Embedding surrogate: comparison of the background levels and cost of the embedding itself.

Reads output/embedding_surrogate/response_dataset_<tag>/results.json written by ml/embedding_surrogate.py and the
production logs of sim/run_response_dataset.sh (CPU time of the embedding). Writes to
output/embedding_surrogate/summary/: vs_nsoft.pdf (distance to the embedding against the number of soft events, fixed-N
models and the one model trained on the mixed sample), y_vs_pt_all_N.pdf (median and width of the response against
the pp-jet pT for every background level) and summary.json (also the embedding cost per jet).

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

import matplotlib.pyplot as plt  # noqa: E402

COLOR = {"embedding": "k", "rc": "0.55", "binned": "#56B4E9", "gauss": "#E69F00", "mdn": "#009E73", "flow": "#0072B2",
         "flow_pt": "#CC79A7", "diffusion": "#D55E00"}
NAME = {"embedding": "embedding (test)", "rc": r"random-cone $\delta p_\mathrm{T}$", "binned": "binned embedding (train)",
        "gauss": "Gaussian MLP", "mdn": "mixture density net", "flow": "normalising flow", "flow_pt": "flow, pT + event only",
        "diffusion": "diffusion model"}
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

if fixed or "Nmix120" in res:
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.3))
    for k, (key, lab) in enumerate([("w1", "Wasserstein-1 distance to embedding (GeV/c)"),
                                    ("width", r"$(q_{84}-q_{16})/2$ of y (GeV/c)"), ("median", "median of y (GeV/c)")]):
        ax = axs[k]
        if key != "w1":
            ax.plot([TAGS[t] for t in fixed], [res[t]["metrics"]["embedding"]["all"][key] for t in fixed], "ks", ms=8,
                    label="embedding, fixed N")
        for m in models:
            xs = [TAGS[t] for t in fixed if m in res[t]["metrics"]]
            ys = [res[t]["metrics"][m]["w1"] if key == "w1" else res[t]["metrics"][m]["all"][key] for t in fixed
                  if m in res[t]["metrics"]]
            ax.plot(xs, ys, "o", color=COLOR[m], ms=6, label=f"{NAME[m]}, fixed N")
            if "Nmix120" in res and m in res["Nmix120"]["metrics"] and "vs_nsoft" in res["Nmix120"]["metrics"][m]:
                sl = res["Nmix120"]["info"]["nsoft_slices"]
                c = [0.5 * (a + b) for a, b in sl]
                mm = res["Nmix120"]["metrics"][m]
                ys = mm["w1_vs_nsoft"] if key == "w1" else [v[key] for v in mm["vs_nsoft"]]
                ax.plot(c, ys, "--", color=COLOR[m], lw=1.2)
        if key != "w1" and "Nmix120" in res and "vs_nsoft" in res["Nmix120"]["metrics"]["embedding"]:
            sl = res["Nmix120"]["info"]["nsoft_slices"]
            ax.plot([0.5 * (a + b) for a, b in sl], [v[key] for v in res["Nmix120"]["metrics"]["embedding"]["vs_nsoft"]],
                    "k-", lw=2, label="embedding, mixed N")
        ax.set_xlabel(r"number of soft events $N_\mathrm{soft}$")
        ax.set_ylabel(lab)
        ax.grid(alpha=0.3)
    axs[1].legend(fontsize=7, frameon=False, ncol=1)
    fig.suptitle("markers: one model per fixed N; dashed: one model trained on the mixed sample, in slices of N", fontsize=10)
    fig.tight_layout()
    fig.savefig(outdir / "vs_nsoft.pdf")
    config.save_figure(fig, args, "vs_nsoft")

if fixed:
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.3))
    shades = {"N20": 0.35, "N60": 0.65, "N100": 1.0}
    for t in fixed:
        r = res[t]
        b = np.array(r["info"]["pt_bins"])
        c = 0.5 * (b[1:] + b[:-1])
        for k, key in enumerate(("median", "width")):
            for m, ls in (("embedding", "-"), ("flow", "--"), ("rc", ":")):
                if m not in r["metrics"]:
                    continue
                axs[k].plot(c, [v[key] for v in r["metrics"][m]["vs_pt"]], ls, marker="o", ms=3, color=COLOR[m],
                            alpha=shades[t], label=f"{NAME[m]}, N = {TAGS[t]}")
    for ax, lab in zip(axs, ("median of y (GeV/c)", r"$(q_{84}-q_{16})/2$ of y (GeV/c)")):
        ax.set_xscale("log")
        ax.set_xlabel(r"$p_\mathrm{T}^\mathrm{pp}$ (GeV/c)")
        ax.set_ylabel(lab)
        ax.grid(alpha=0.3)
    axs[1].legend(fontsize=7, frameon=False, ncol=3)
    fig.tight_layout()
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
    fig, axs = plt.subplots(1, 4, figsize=(19, 4.2))
    for ax, (key, lab) in zip(axs, [("w1", "Wasserstein-1 distance to embedding (GeV/c)"), ("ks", "KS distance"),
                                    ("tv", "total variation, response-matrix columns"), ("pit_ks", "PIT KS distance")]):
        for m in ("binned", "gauss", "mdn", "flow", "flow_pt", "diffusion"):
            pts = [(n, *agg(f, m, key)[:2]) for f, n in zip(fracs, ntr) if agg(f, m, key)[2]]
            if len(pts) > 1:
                x, y, e = map(np.array, zip(*pts))
                ax.errorbar(x * (1 + 0.04 * (list(NAME).index(m) - 4)), y, yerr=e, fmt="-o", ms=4, capsize=2,
                            color=COLOR[m], label=NAME[m])
        floor = {"w1": full.get("w1_floor"), "ks": full.get("ks_floor"),
                 "tv": float(np.mean(full["tv_floor_vs_pt"][1:]))}.get(key)
        if floor:
            ax.axhline(floor, color="k", ls=":", label="statistical floor (test)")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("embedded jets used for training")
        ax.set_ylabel(lab)
        ax.grid(alpha=0.3, which="both")
    axs[0].legend(fontsize=7, frameon=False)
    fig.suptitle(r"$N_\mathrm{soft}$ = 100: models trained on a fraction of the embedded events, same test set; "
                 "mean and spread over seeds", fontsize=10)
    fig.tight_layout()
    fig.savefig(outdir / "vs_train_size.pdf")
    config.save_figure(fig, args, "vs_train_size")
print(f"wrote {outdir}")
