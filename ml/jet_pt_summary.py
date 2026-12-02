"""Compares jet_pt_regression.py results across background levels (one results.json per dataset).

Usage: python ml/jet_pt_summary.py [--tags jet_dataset_N20,jet_dataset_N60,jet_dataset_N100] [--loss huber]
Reads <outdir>/jet_pt_regression/<tag>/results.json and writes, in <outdir>/jet_pt_regression/summary/:
  table.md                every model, loss and weighting for every dataset (test jets, pT_true >= eval cut)
  vs_rho.png/pdf          resolution and median bias against <rho>, one line per model
  vs_pt_all_N.png/pdf     resolution against pT_true for every dataset, area method vs the best model
"""
import json

import config
import numpy as np

import matplotlib.pyplot as plt

parser = config.make_parser(__doc__.splitlines()[0], default_input="unused")
parser.add_argument("--tags", default="jet_dataset_N20,jet_dataset_N60,jet_dataset_N100,jet_dataset_Nmix120")
parser.add_argument("--loss", default="huber", help="loss shown in the plots")
args = parser.parse_args()
base = config.prepare_outdir(args) / "jet_pt_regression"
args.outdir = str(base / "summary")
outdir = config.prepare_outdir(args)

res = {}
for tag in args.tags.split(","):
    p = base / tag / "results.json"
    if p.exists():
        with open(p) as f:
            res[tag] = json.load(f)
    else:
        print(f"missing {p}")
EVAL = next(iter(res.values()))["info"].get("eval_pt_min", 20) if res else 20
fixed = sorted([t for t in res if len(res[t]["info"]["n_soft"]) == 1], key=lambda t: res[t]["info"]["rho_mean"])

COLOR = {"area": "0.4", "xgb": "#E69F00", "mlp": "#0072B2", "vae": "#009E73", "pfn": "#CC79A7"}
NAME = {"area": r"$p_\mathrm{T}-\rho A$", "xgb": "XGBoost", "mlp": "MLP", "vae": "VAE + MLP", "pfn": "PFN (Deep Sets)"}

# table
keys = sorted({k for r in res.values() for k in r["metrics"]}, key=lambda k: (k != "area", k))
lines = [f"Test jets with pT_true >= {EVAL:.0f} GeV/c. Each cell: resolution (q84 - q16)/2 / median bias / RMSE, in GeV/c.", "",
         "| model | " + " | ".join(f"{t.replace('jet_dataset_', '')} (<rho> = {res[t]['info']['rho_mean']:.0f})"
                                   for t in res) + " |",
         "|---|" + "---|" * len(res)]
for k in keys:
    cells = []
    for t in res:
        m = res[t]["metrics"].get(k)
        cells.append(f"{m['width']:.2f} / {m['median']:+.2f} / {m['rmse']:.2f}" if m else "-")
    lines.append(f"| {k} | " + " | ".join(cells) + " |")
(outdir / "table.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))

# resolution and bias against rho
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
rho = [res[t]["info"]["rho_mean"] for t in fixed]
for m in ["area", "xgb", "mlp", "vae", "pfn"]:
    k = "area" if m == "area" else f"{m}_{args.loss}_natural"
    if not all(k in res[t]["metrics"] for t in fixed):
        continue
    for a, q in zip(ax, ["width", "median", "rmse"]):
        a.plot(rho, [res[t]["metrics"][k][q] for t in fixed], marker="o", color=COLOR[m], lw=2 if m == "area" else 1.6,
               label=NAME[m])
ax[0].set_ylabel(r"resolution $(q_{84}-q_{16})/2$ (GeV/c)")
ax[1].set_ylabel("median bias (GeV/c)")
ax[1].axhline(0, color="k", lw=0.8)
ax[2].set_ylabel("RMSE (GeV/c)")
for a in ax:
    a.set_xlabel(r"$\langle\rho\rangle$ (GeV/c per unit area)")
    a.grid(alpha=0.3)
    for t, r in zip(fixed, rho):
        a.annotate(f"N = {res[t]['info']['n_soft'][0]}", (r, a.get_ylim()[0]), fontsize=8, ha="center", va="bottom")
ax[0].legend(frameon=False, fontsize=8)
fig.suptitle(f"Test jets with " + r"$p_\mathrm{T}^\mathrm{true}$" + f" >= {EVAL:.0f} GeV/c, {args.loss} loss, natural weights")
fig.tight_layout()
fig.savefig(outdir / "vs_rho.pdf")
config.save_figure(fig, args, "vs_rho")

# resolution against pT_true for all datasets
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for t in res:
    info, met = res[t]["info"], res[t]["metrics"]
    bins = np.array(info["pt_bins"])
    c = 0.5 * (bins[1:] + bins[:-1])
    best = min([k for k in met if k.endswith("_natural")], key=lambda k: met[k]["width"])
    ns = info["n_soft"]
    lab = f"N = {ns[0]}" if len(ns) == 1 else f"N = {ns[0]}-{ns[-1]}"
    for a, q in zip(ax, ["width", "median"]):
        line, = a.plot(c, [np.nan if v is None else v for v in met["area"]["vs_pt"][q]], ls="--", marker="o", ms=3,
                       label=f"{lab}: " + NAME["area"])
        a.plot(c, [np.nan if v is None else v for v in met[best]["vs_pt"][q]], color=line.get_color(), marker="s",
               ms=3, label=f"{lab}: {best}")
ax[0].set_ylabel(r"resolution $(q_{84}-q_{16})/2$ (GeV/c)")
ax[1].set_ylabel("median bias (GeV/c)")
ax[1].axhline(0, color="k", lw=0.8)
for a in ax:
    a.set_xlabel(r"$p_\mathrm{T}^\mathrm{true}$ (GeV/c)")
    a.grid(alpha=0.3)
ax[0].legend(frameon=False, fontsize=7)
fig.tight_layout()
fig.savefig(outdir / "vs_pt_all_N.pdf")
config.save_figure(fig, args, "vs_pt_all_N")
