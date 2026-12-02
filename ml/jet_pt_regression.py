"""Jet pT regression in a soft-QCD background: reco-level inputs -> true pp jet pT.

Reads one jet_dataset file (sim/jet_dataset.cc: one analysis jet per event, the reco jet with the highest leading
constituent pT among jets with total pT >= 30 GeV/c), keeps analysis jets matched to a pp jet with
pt_min <= pT_true < pt_max and uses its train / validation / test split (disjoint soft-event pools). Summary numbers use
test jets with pT_true >= eval_pt_min (30 GeV/c, the truth analysis cut). Models:
  area : pT_sub = pT_raw - rho*A, no training (baseline)
  xgb  : XGBoost on jet-level features
  mlp  : MLP on jet-level features
  vae  : VAE + MLP in two stages. 1: VAE that reconstructs the standardised jet features (mean MSE + beta*KL),
         trained without the target. 2: MLP regressor on the VAE latent means.
  pfn  : Deep Sets / Particle Flow Network on the jet constituents, plus pT_raw, rho, A, pT_sub, n_const
Every model predicts the residual r = pT_true - pT_sub, standardised by its train mean and RMS, and
pT_pred = pT_sub + r_pred. Inputs are reco level only: the soft/hard origin of a constituent and the soft pT in
the jet are never inputs.

Losses on the standardised residual: mse, huber (delta = 1 RMS), mae, and gnll (Gaussian negative log-likelihood
with a predicted per-jet sigma, networks only). Weights: natural pT_true spectrum, or flat in pT_true.

XGBoost and torch bring different OpenMP runtimes that deadlock in one macOS process, so XGBoost runs in a child
process. Every run writes its models to <outdir>/jet_pt_regression/<tag>/parts/, and the plots use all parts there.

Usage: python ml/jet_pt_regression.py --input jet_dataset/jet_dataset_N60.root
          [--models xgb,mlp,vae,pfn] [--losses mse,huber,mae,gnll] [--weights natural,flat]
       python ml/jet_pt_regression.py --input jet_dataset/jet_dataset_N60.root --plot-only
"""
import json
import subprocess
import sys
import time

import config
import numpy as np

parser = config.make_parser(__doc__.splitlines()[0], default_input="jet_dataset/jet_dataset_N60.root",
                            default_tree="jets")
parser.add_argument("--models", default="xgb,mlp,vae,pfn")
parser.add_argument("--losses", default="mse,huber,mae,gnll")
parser.add_argument("--weights", default="natural,flat")
parser.add_argument("--pfn-losses", default="huber,gnll", help="losses for the PFN, the slowest model")
parser.add_argument("--pt-min", type=float, default=5.0, help="pT_true range used for training and tests")
parser.add_argument("--pt-max", type=float, default=200.0)
parser.add_argument("--eval-pt-min", type=float, default=30.0, help="pT_true cut for the summary numbers")
parser.add_argument("--epochs", type=int, default=60)
parser.add_argument("--pfn-epochs", type=int, default=30)
parser.add_argument("--batch", type=int, default=1024)
parser.add_argument("--lr", type=float, default=1e-3)
parser.add_argument("--vae-beta", type=float, default=0.05, help="KL weight; reconstruction is a mean over features")
parser.add_argument("--vae-latent", type=int, default=8)
parser.add_argument("--xgb-threads", type=int, default=6)
parser.add_argument("--compare-loss", default="huber", help="loss used in the model comparison plots")
parser.add_argument("--device", default="auto", help="torch device: auto (mps if available), cpu or mps")
parser.add_argument("--tag", default=None, help="output subfolder (default: input file stem)")
parser.add_argument("--plot-only", action="store_true", help="only merge the saved parts and plot")
parser.add_argument("--no-plot", action="store_true")
args = parser.parse_args()
np.random.seed(args.seed)

infile = config.resolve_input(args.input)
tag = args.tag or infile.stem
base_outdir = args.outdir
args.outdir = str(config.prepare_outdir(args) / "jet_pt_regression" / tag)
outdir = config.prepare_outdir(args)
partdir = outdir / "parts"
partdir.mkdir(exist_ok=True)

FEATURES = ["pt_raw", "rho", "area", "pt_sub", "n_const", "mean_pt", "girth", "ptd"] + [f"lead{k}" for k in range(10)]
PFN_GLOBALS = ["pt_raw", "rho", "area", "pt_sub", "n_const"]
SCALARS = ["split", "matched", "n_soft", "rho", "pt_raw", "area", "pt_sub", "n_const", "mean_pt", "girth", "ptd",
           "lead", "pt_true"]
LOSSES = [l for l in args.losses.split(",") if l]
WEIGHTS = [w for w in args.weights.split(",") if w]
MODELS = [m for m in args.models.split(",") if m and m != "area"]
TORCH_MODELS = [m for m in MODELS if m in ("mlp", "vae", "pfn")]

# ============================================================================= data


def load_data(with_constituents):
    import uproot
    t0 = time.time()
    with uproot.open(infile) as f:
        tree = f[args.tree]
        s = tree.arrays(SCALARS + [b for b in ["has_reco"] if b in tree.keys()], library="np",
                        entry_stop=args.max_entries)
        sel = (s["matched"] == 1) & (s["pt_true"] >= args.pt_min) & (s["pt_true"] < args.pt_max)
        # test-split analysis jets without a pp jet: the models are applied to them too (selection study)
        fk = (s["matched"] == 0) & (s["split"] == 2) & (s["has_reco"] == 1 if "has_reco" in s else False)
        cons = tree.arrays(["c_pt", "c_deta", "c_dphi"], entry_stop=args.max_entries) if with_constituents else None
    for k in range(10):
        s[f"lead{k}"] = s["lead"][:, k]
    d = {k: v[sel] for k, v in s.items() if k != "lead"}
    dfk = {k: v[fk] for k, v in s.items() if k != "lead"}
    D = {"idx": {name: np.where(d["split"] == i)[0] for i, name in enumerate(["train", "val", "test"])}}
    tr = D["idx"]["train"]
    X = np.column_stack([d[k] for k in FEATURES]).astype(np.float64)
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
    D["X"] = ((X - mu) / sd).astype(np.float32)
    D["fake"] = {"X": ((np.column_stack([dfk[k] for k in FEATURES]) - mu) / sd).astype(np.float32),
                 "pt_sub": dfk["pt_sub"].astype(np.float64)}
    D["pt_true"], D["pt_sub"] = d["pt_true"].astype(np.float64), d["pt_sub"].astype(np.float64)
    resid = D["pt_true"] - D["pt_sub"]
    D["r_mean"], D["r_std"] = float(resid[tr].mean()), float(resid[tr].std())
    D["y"] = ((resid - D["r_mean"]) / D["r_std"]).astype(np.float32)
    D["w"] = {"natural": np.ones(len(resid), np.float32), "flat": flat_weights(D["pt_true"], tr)}
    n_soft = np.unique(d["n_soft"])
    D["info"] = {"input": str(infile), "tag": tag,
                 "n_soft": n_soft.tolist() if len(n_soft) < 5 else [int(n_soft.min()), int(n_soft.max())],
                 "rho_mean": float(d["rho"].mean()), "r_mean": D["r_mean"], "r_std": D["r_std"],
                 "n_train": len(tr), "n_val": len(D["idx"]["val"]), "n_test": len(D["idx"]["test"]),
                 "pt_range": [args.pt_min, args.pt_max], "features": FEATURES}
    print(f"{infile.name}: {sel.sum()} matched jets, {args.pt_min} <= pT_true < {args.pt_max} (train {len(tr)}, "
          f"val {len(D['idx']['val'])}, test {len(D['idx']['test'])}), r = {D['r_mean']:.2f} +- {D['r_std']:.2f} GeV")
    if cons is not None:
        import awkward as ak
        n_max = int(min(160, np.quantile(d["n_const"], 0.999)))

        def pad(a, rows):
            return ak.to_numpy(ak.fill_none(ak.pad_none(a[rows], n_max, clip=True), 0.0)).astype(np.float32)

        def particles(rows):
            cpt, ceta, cphi = pad(cons["c_pt"], rows), pad(cons["c_deta"], rows), pad(cons["c_dphi"], rows)
            mask = cpt > 0
            C = np.stack([np.where(mask, np.log(np.maximum(cpt, 1e-3)), 0.0), cpt / 10.0, ceta / 0.4, cphi / 0.4], -1)
            return C.astype(np.float32), mask.astype(np.float32)
        D["C"], D["mask"] = particles(sel)
        D["fake"]["C"], D["fake"]["mask"] = particles(fk)
        G = np.column_stack([d[k] for k in PFN_GLOBALS]).astype(np.float64)
        gmu, gsd = G[tr].mean(0), G[tr].std(0) + 1e-9
        D["G"] = ((G - gmu) / gsd).astype(np.float32)
        D["fake"]["G"] = ((np.column_stack([dfk[k] for k in PFN_GLOBALS]) - gmu) / gsd).astype(np.float32)
        print(f"constituents padded to {n_max} (sorted by pT, {100 * (d['n_const'] > n_max).mean():.2f}% of jets clipped)")
    print(f"data ready in {time.time() - t0:.0f} s", flush=True)
    return D


def flat_weights(pt, tr):
    edges = np.arange(args.pt_min, args.pt_max + 5, 5.0)
    h = np.maximum(np.histogram(pt[tr], edges)[0], 1)
    w = 1.0 / h[np.clip(np.digitize(pt, edges) - 1, 0, len(h) - 1)]
    w = np.minimum(w / w[tr].mean(), 20.0)  # sparse high-pT bins would otherwise dominate
    return (w / w[tr].mean()).astype(np.float32)


def save_part(name, D, histories, preds, sigmas, timing, fake_preds):
    te = D["idx"]["test"]
    np.savez_compressed(partdir / f"{name}.npz", pt_true=D["pt_true"][te], pt_sub=D["pt_sub"][te],
                        fake_pt_sub=D["fake"]["pt_sub"], **{f"pred__{k}": v for k, v in preds.items()},
                        **{f"sigma__{k}": v for k, v in sigmas.items()},
                        **{f"fakepred__{k}": v for k, v in fake_preds.items()})
    with open(partdir / f"{name}.json", "w") as fo:
        json.dump({"info": D["info"], "histories": histories, "timing": timing}, fo)
    print(f"saved part {name}: {sorted(preds)}", flush=True)

# ============================================================================= XGBoost (child process)


def run_xgb(D):
    from xgboost import XGBRegressor
    obj = {"mse": "reg:squarederror", "huber": "reg:pseudohubererror", "mae": "reg:absoluteerror"}
    metrics = {"mse": ["mae", "rmse"], "huber": ["rmse", "mae", "mphe"], "mae": ["rmse", "mae"]}  # last: early stop
    native = {"mse": "rmse", "huber": "mphe", "mae": "mae"}
    tr, va, te = D["idx"]["train"], D["idx"]["val"], D["idx"]["test"]
    tr_eval = np.random.default_rng(args.seed).choice(tr, min(len(tr), 100000), replace=False)
    X, y = D["X"], D["y"]
    hist, preds, timing, fake_preds = {}, {}, {}, {}
    for wname in WEIGHTS:
        w = D["w"][wname]
        for loss in [l for l in LOSSES if l in obj]:
            key, t1 = f"xgb_{loss}_{wname}", time.time()
            model = XGBRegressor(n_estimators=2000, learning_rate=0.1, max_depth=6, min_child_weight=20,
                                 subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0, tree_method="hist",
                                 objective=obj[loss], huber_slope=1.0, eval_metric=metrics[loss],
                                 early_stopping_rounds=50, random_state=args.seed, n_jobs=args.xgb_threads)
            model.fit(X[tr], y[tr], sample_weight=w[tr], eval_set=[(X[tr_eval], y[tr_eval]), (X[va], y[va])],
                      sample_weight_eval_set=[w[tr_eval], w[va]], verbose=False)
            ev = model.evals_result()
            tc, vc = np.array(ev["validation_0"][native[loss]]), np.array(ev["validation_1"][native[loss]])
            if loss == "mse":  # report the MSE itself
                tc, vc = tc ** 2, vc ** 2
            hist[key] = {"train": tc.tolist(), "val": vc.tolist(),
                         "val_rmse_gev": (np.array(ev["validation_1"]["rmse"]) * D["r_std"]).tolist(),
                         "val_mae_gev": (np.array(ev["validation_1"]["mae"]) * D["r_std"]).tolist(),
                         "best": int(model.best_iteration), "unit": "boosting round"}
            preds[key] = (D["pt_sub"][te] + D["r_mean"] + D["r_std"] * model.predict(X[te])).astype(np.float32)
            if len(D["fake"]["X"]):
                fake_preds[key] = (D["fake"]["pt_sub"] + D["r_mean"]
                                   + D["r_std"] * model.predict(D["fake"]["X"])).astype(np.float32)
            timing[key] = time.time() - t1
            print(f"{key}: best round {model.best_iteration}, {timing[key]:.0f} s", flush=True)
            imp = model.get_booster().get_score(importance_type="gain")
            hist[key]["importance"] = {FEATURES[int(k[1:])]: v for k, v in imp.items()}
    save_part("xgb", D, hist, preds, {}, timing, fake_preds)

# ============================================================================= torch models


def run_torch(D):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    torch.manual_seed(args.seed)
    dev = torch.device("mps" if args.device == "auto" and torch.backends.mps.is_available()
                       else ("cpu" if args.device == "auto" else args.device))
    print(f"torch device: {dev}")
    tr_np, va_np, te_np = D["idx"]["train"], D["idx"]["val"], D["idx"]["test"]
    yt = torch.from_numpy(D["y"]).to(dev)
    va_t = torch.from_numpy(va_np).to(dev)

    def mlp(n_in, hidden, n_out):
        layers, last = [], n_in
        for h in hidden:
            layers += [nn.Linear(last, h), nn.SiLU()]
            last = h
        layers.append(nn.Linear(last, n_out))
        return nn.Sequential(*layers)

    class Regressor(nn.Module):
        def __init__(self, n_in, n_out):
            super().__init__()
            self.net = mlp(n_in, (128, 128, 64), n_out)

        def forward(self, x):
            return self.net(x)

    class PFN(nn.Module):
        """Deep Sets / Particle Flow Network: F(sum_i Phi(constituent_i), jet globals)."""

        def __init__(self, n_part, n_glob, n_out, latent=64):
            super().__init__()
            self.phi = mlp(n_part, (64, 64), latent)
            self.F = mlp(latent + n_glob, (128, 128, 64), n_out)

        def forward(self, c, m, g):
            return self.F(torch.cat([(self.phi(c) * m.unsqueeze(-1)).sum(1), g], 1))

    class VAE(nn.Module):
        def __init__(self, n_in, latent, hidden=64):
            super().__init__()
            self.enc = mlp(n_in, (hidden, hidden), 2 * latent)
            self.dec = mlp(latent, (hidden, hidden), n_in)

        def encode(self, x):
            mu, logvar = self.enc(x).chunk(2, dim=1)
            return mu, logvar.clamp(-10, 10)

        def forward(self, x):
            mu, logvar = self.encode(x)
            z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar) if self.training else mu
            recon = ((self.dec(z) - x) ** 2).mean(1)
            kl = -0.5 * (1 + logvar - mu ** 2 - logvar.exp())  # per latent dimension
            return recon, kl

    def loss_fn(out, target, name):
        """Per-jet loss on the standardised residual; gnll models output (mu, log sigma^2)."""
        mu = out[:, 0]
        if name == "mse":
            return (mu - target) ** 2
        if name == "huber":
            return F.huber_loss(mu, target, reduction="none", delta=1.0)
        if name == "mae":
            return (mu - target).abs()
        if name == "gnll":
            logvar = out[:, 1].clamp(-9, 5)
            return 0.5 * (logvar + (mu - target) ** 2 * torch.exp(-logvar))
        raise ValueError(name)

    @torch.no_grad()
    def predict(model, T, rows, batch=16384):
        model.eval()
        return torch.cat([model(*[t[rows[i:i + batch]] for t in T]) for i in range(0, len(rows), batch)])

    def fit(model, T, loss, wname, epochs, patience):
        model.to(dev)
        wt = torch.from_numpy(D["w"][wname]).to(dev)
        opt = torch.optim.Adam(model.parameters(), lr=args.lr)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3)
        h = {"train": [], "val": [], "val_rmse_gev": [], "val_mae_gev": [], "unit": "epoch"}
        best, state, wait = np.inf, None, 0
        for ep in range(epochs):
            model.train()
            perm = torch.from_numpy(np.random.permutation(tr_np)).to(dev)
            tot = torch.zeros((), device=dev)
            for i in range(0, len(perm), args.batch):
                ii = perm[i:i + args.batch]
                wb = wt[ii]
                l = (loss_fn(model(*[t[ii] for t in T]), yt[ii], loss) * wb).sum() / wb.sum()
                opt.zero_grad()
                l.backward()
                opt.step()
                tot += l.detach() * wb.sum()
            out = predict(model, T, va_t)
            wv = wt[va_t]
            vloss = ((loss_fn(out, yt[va_t], loss) * wv).sum() / wv.sum()).item()
            err = (out[:, 0] - yt[va_t]) * D["r_std"]
            h["train"].append(tot.item() / wt[perm].sum().item())
            h["val"].append(vloss)
            h["val_rmse_gev"].append(err.pow(2).mean().sqrt().item())
            h["val_mae_gev"].append(err.abs().mean().item())
            sched.step(vloss)
            if vloss < best - 1e-5:
                best, state, wait = vloss, {k: v.detach().clone() for k, v in model.state_dict().items()}, 0
            else:
                wait += 1
                if wait >= patience:
                    break
        model.load_state_dict(state)
        h["best"] = int(np.argmin(h["val"]))
        return h

    for m in TORCH_MODELS:
        hist, preds, sigmas, timing, fake_preds = {}, {}, {}, {}, {}
        if m == "mlp":
            T, losses = [torch.from_numpy(D["X"]).to(dev)], LOSSES
            TF = [torch.from_numpy(D["fake"]["X"]).to(dev)]
        elif m == "vae":
            torch.manual_seed(args.seed)
            t1 = time.time()
            vae = VAE(D["X"].shape[1], args.vae_latent).to(dev)
            Xt = torch.from_numpy(D["X"]).to(dev)
            opt = torch.optim.Adam(vae.parameters(), lr=args.lr)
            h = {"train_recon": [], "train_kl": [], "val_recon": [], "val_kl": []}
            best, state, wait = np.inf, None, 0
            for ep in range(args.epochs):
                vae.train()
                perm = torch.from_numpy(np.random.permutation(tr_np)).to(dev)
                rs, ks = torch.zeros((), device=dev), torch.zeros((), device=dev)
                for i in range(0, len(perm), args.batch):
                    recon, kl = vae(Xt[perm[i:i + args.batch]])
                    l = (recon + args.vae_beta * kl.sum(1)).mean()
                    opt.zero_grad()
                    l.backward()
                    opt.step()
                    rs += recon.detach().sum()
                    ks += kl.detach().sum()
                vae.eval()
                with torch.no_grad():
                    recon, kl = vae(Xt[va_t])
                h["train_recon"].append(rs.item() / len(perm))
                h["train_kl"].append(ks.item() / len(perm))
                h["val_recon"].append(recon.mean().item())
                h["val_kl"].append(kl.sum(1).mean().item())
                vl = h["val_recon"][-1] + args.vae_beta * h["val_kl"][-1]
                if vl < best - 1e-5:
                    best, state, wait = vl, {k: v.detach().clone() for k, v in vae.state_dict().items()}, 0
                else:
                    wait += 1
                    if wait >= 8:
                        break
            vae.load_state_dict(state)
            vae.eval()
            with torch.no_grad():
                Z = torch.cat([vae.encode(Xt[i:i + 65536])[0] for i in range(0, len(Xt), 65536)])
                kl_dim = vae(Xt[va_t])[1].mean(0).cpu().numpy()
                recon_feat = ((vae.dec(vae.encode(Xt[va_t])[0]) - Xt[va_t]) ** 2).mean(0).cpu().numpy()
            h["kl_per_dim"] = kl_dim.tolist()
            h["active_dims"] = int((kl_dim > 0.01).sum())
            h["recon_per_feature"] = dict(zip(FEATURES, recon_feat.tolist()))
            h["beta"], h["latent"] = args.vae_beta, args.vae_latent
            hist["vae_stage1"] = h
            timing["vae_stage1"] = time.time() - t1
            ztr = Z[torch.from_numpy(tr_np).to(dev)]
            T, losses = [(Z - ztr.mean(0)) / (ztr.std(0) + 1e-6)], LOSSES
            with torch.no_grad():
                zf = vae.encode(torch.from_numpy(D["fake"]["X"]).to(dev))[0]
            TF = [(zf - ztr.mean(0)) / (ztr.std(0) + 1e-6)]
            print(f"vae stage 1: {len(h['val_recon'])} epochs, val recon {h['val_recon'][-1]:.3f}, "
                  f"{h['active_dims']}/{args.vae_latent} active latent dims, {timing['vae_stage1']:.0f} s", flush=True)
        else:
            T = [torch.from_numpy(D[k]).to(dev) for k in ("C", "mask", "G")]
            TF = [torch.from_numpy(D["fake"][k]).to(dev) for k in ("C", "mask", "G")]
            losses = [l for l in args.pfn_losses.split(",") if l]
        for wname in WEIGHTS:
            for loss in losses:
                key, t1 = f"{m}_{loss}_{wname}", time.time()
                torch.manual_seed(args.seed)
                n_out = 2 if loss == "gnll" else 1
                model = PFN(D["C"].shape[2], D["G"].shape[1], n_out) if m == "pfn" else Regressor(T[0].shape[1], n_out)
                hist[key] = fit(model, T, loss, wname, args.pfn_epochs if m == "pfn" else args.epochs,
                                5 if m == "pfn" else 8)
                out = predict(model, T, torch.from_numpy(te_np).to(dev)).cpu().numpy().astype(np.float64)
                preds[key] = (D["pt_sub"][te_np] + D["r_mean"] + D["r_std"] * out[:, 0]).astype(np.float32)
                if loss == "gnll":
                    sigmas[key] = (D["r_std"] * np.exp(0.5 * np.clip(out[:, 1], -9, 5))).astype(np.float32)
                if len(D["fake"]["X"]):
                    of = predict(model, TF, torch.arange(len(D["fake"]["X"]), device=dev)).cpu().numpy()
                    fake_preds[key] = (D["fake"]["pt_sub"] + D["r_mean"] + D["r_std"] * of[:, 0]).astype(np.float32)
                timing[key] = time.time() - t1
                print(f"{key}: {len(hist[key]['val'])} epochs (best {hist[key]['best'] + 1}), {timing[key]:.0f} s",
                      flush=True)
        save_part(m, D, hist, preds, sigmas, timing, fake_preds)
        del T, TF
        if dev.type == "mps":
            torch.mps.empty_cache()

# ============================================================================= main


if not args.plot_only:
    if "xgb" in MODELS and TORCH_MODELS:  # separate process, see the docstring
        cmd = [sys.executable] + sys.argv + ["--models", "xgb", "--no-plot", "--outdir", base_outdir]
        child = subprocess.Popen(cmd)
        D = load_data("pfn" in TORCH_MODELS)
        run_torch(D)
        if child.wait() != 0:
            sys.exit("XGBoost child process failed")
    else:
        D = load_data("pfn" in TORCH_MODELS)
        if "xgb" in MODELS:
            run_xgb(D)
        if TORCH_MODELS:
            run_torch(D)
    if args.no_plot:
        sys.exit(0)

# ============================================================================= merge parts and plot

import matplotlib.pyplot as plt  # noqa: E402

preds, sigmas, histories, timing, info, truth, pt_sub = {}, {}, {}, {}, None, None, None
fake_preds, fake_pt_sub = {}, None
for pj in sorted(partdir.glob("*.json")):
    with open(pj) as fi:
        part = json.load(fi)
    z = np.load(pj.with_suffix(".npz"))
    if truth is None:
        truth, pt_sub, info = z["pt_true"].astype(np.float64), z["pt_sub"].astype(np.float64), part["info"]
    elif len(z["pt_true"]) != len(truth) or not np.allclose(z["pt_true"], truth):
        sys.exit(f"{pj.name} was made from a different test sample, rerun it")
    for k in z.files:
        if k.startswith("pred__"):
            preds[k[6:]] = z[k].astype(np.float64)
        elif k.startswith("sigma__"):
            sigmas[k[7:]] = z[k].astype(np.float64)
        elif k.startswith("fakepred__"):
            fake_preds[k[10:]] = z[k].astype(np.float64)
        elif k == "fake_pt_sub":
            fake_pt_sub = z[k].astype(np.float64)
    histories.update(part["histories"])
    timing.update(part["timing"])
if truth is None:
    sys.exit(f"no parts in {partdir}")
preds = {"area": pt_sub, **preds}

PT_BINS = np.array([5, 10, 20, 30, 40, 50, 60, 80, 100, 130, 200], float)
PT_BINS = PT_BINS[PT_BINS >= info["pt_range"][0] - 1e-6]
EVAL = args.eval_pt_min
info["eval_pt_min"] = EVAL
DPT_BINS = np.arange(-30, 32.5, 2.5)
dpt = pt_sub - truth  # what is left of the background after rho*A subtraction, plus jet reconstruction effects
info["dpt_rms"], info["dpt_width"] = float(dpt.std()), float(0.5 * np.subtract(*np.percentile(dpt, [84, 16])))


def width(x):
    q16, q84 = np.percentile(x, [16, 84])
    return 0.5 * (q84 - q16)


def binned(xvar, bins, res, sig=None):
    keys = ["median", "mean", "width", "rms", "mse", "mae", "huber", "n", "coverage"]
    out = {k: [] for k in keys}
    for lo, hi in zip(bins[:-1], bins[1:]):
        s = (xvar >= lo) & (xvar < hi)
        r = res[s]
        if s.sum() < 30:
            for k in keys:
                out[k].append(None)
            continue
        a = np.abs(r) / info["r_std"]
        out["median"].append(float(np.median(r)))
        out["mean"].append(float(r.mean()))
        out["width"].append(float(width(r)))
        out["rms"].append(float(r.std()))
        out["mse"].append(float((r ** 2).mean()))
        out["mae"].append(float(np.abs(r).mean()))
        out["huber"].append(float(np.where(a < 1, 0.5 * a ** 2, a - 0.5).mean() * info["r_std"] ** 2))
        out["n"].append(int(s.sum()))
        out["coverage"].append(float((np.abs(r) < sig[s]).mean()) if sig is not None else None)
    return out


metrics = {}
s20 = truth >= EVAL
for key, p in preds.items():
    res = p - truth
    sig = sigmas.get(key)
    metrics[key] = {"rmse": float(np.sqrt((res[s20] ** 2).mean())), "mae": float(np.abs(res[s20]).mean()),
                    "median": float(np.median(res[s20])), "mean": float(res[s20].mean()),
                    "width": float(width(res[s20])),
                    "coverage": float((np.abs(res[s20]) < sig[s20]).mean()) if sig is not None else None,
                    "vs_pt": binned(truth, PT_BINS, res, sig), "vs_dpt": binned(dpt, DPT_BINS, res, sig),
                    "train_s": timing.get(key, 0.0)}
info["pt_bins"], info["dpt_bins"] = PT_BINS.tolist(), DPT_BINS.tolist()

# leading-track requirement (ALICE-style rejection of UE jets): leading constituent pT > cut on top of the selection
LEAD_CUTS = [0.0, 5.0, 7.0]
import uproot  # noqa: E402
with uproot.open(info["input"]) as f:
    tree = f[args.tree]
    want = ["split", "matched", "pt_true", "pt_sub", "lead", "has_reco", "pt_truth_ana", "is_truth_ana"]
    t = tree.arrays([b for b in want if b in tree.keys()], library="np", entry_stop=args.max_entries)
lo_pt, hi_pt = info["pt_range"]
tsel = (t["matched"] == 1) & (t["pt_true"] >= lo_pt) & (t["pt_true"] < hi_pt) & (t["split"] == 2)
lead0 = t["lead"][tsel, 0].astype(np.float64)
if len(lead0) != len(truth) or not np.allclose(t["pt_true"][tsel], truth):
    sys.exit("could not match the test jets to the input file for the selection study")
# analysis-jet selection on the test events: how often the selected reco jet is UE only, and how often the truth
# analysis jet (pp jet >= 30 GeV/c with the highest leading pT) is the one selected
info["selection"] = []
if "has_reco" in t:
    te_ev = t["split"] == 2
    reco = te_ev & (t["has_reco"] == 1)
    l0 = t["lead"][:, 0]
    truth_ana = te_ev & (t["pt_truth_ana"] > 0)
    variants = [("pT_raw >= 30", reco), ("pT_raw >= 30, pT_sub >= 20", reco & (t["pt_sub"] >= 20)),
                ("pT_raw >= 30, pT_sub >= 30", reco & (t["pt_sub"] >= 30)),
                ("pT_raw >= 30, lead > 5", reco & (l0 > 5)), ("pT_raw >= 30, lead > 7", reco & (l0 > 7)),
                ("pT_raw >= 30, pT_sub >= 30, lead > 5", reco & (t["pt_sub"] >= 30) & (l0 > 5))]
    # cut on the model pT instead of pT_sub: the models are also applied to the UE-only analysis jets
    fk_rows = np.where(te_ev & (t["has_reco"] == 1) & (t["matched"] == 0))[0]
    if fake_pt_sub is not None and len(fake_pt_sub) == len(fk_rows) and np.allclose(fake_pt_sub, t["pt_sub"][fk_rows]):
        m_rows = np.where(tsel)[0]
        for key in sorted(fake_preds):
            if key.split("_")[1] != args.compare_loss:
                continue
            c = np.zeros(len(t["split"]), bool)
            c[m_rows[preds[key] >= 30]] = True
            c[fk_rows[fake_preds[key] >= 30]] = True
            variants.append((f"pT_raw >= 30, {key} pT >= 30", c))
    elif fake_preds:
        print("UE-only predictions do not match the input file, model-pT selection skipped")
    for name, c in variants:
        info["selection"].append({
            "cut": name, "n_events": int(te_ev.sum()), "n_selected": int(c.sum()),
            "ue_only": float((t["matched"][c] == 0).mean()) if c.any() else None,
            "pt_true_ge_eval": float((t["pt_true"][c] >= EVAL).mean()) if c.any() else None,
            "truth_ana_found": float((c & (t["is_truth_ana"] == 1))[truth_ana].mean()) if truth_ana.any() else None})
del t
for key, p in preds.items():
    res = p - truth
    metrics[key]["lead_cut"] = {}
    for cut in LEAD_CUTS:
        c = lead0 > cut
        cc = c & s20
        metrics[key]["lead_cut"][str(cut)] = {
            "eff": float(cc.sum() / s20.sum()), "rmse": float(np.sqrt((res[cc] ** 2).mean())),
            "median": float(np.median(res[cc])), "width": float(width(res[cc])),
            "vs_pt": binned(truth[c], PT_BINS, res[c]),
            "eff_vs_pt": [float(c[(truth >= a) & (truth < b)].mean()) if ((truth >= a) & (truth < b)).sum() >= 30
                          else None for a, b in zip(PT_BINS[:-1], PT_BINS[1:])]}

with open(outdir / "results.json", "w") as fo:
    json.dump({"info": info, "metrics": metrics, "histories": histories}, fo)

lines = [f"{tag}: N_soft = {info['n_soft']}, <rho> = {info['rho_mean']:.1f} GeV/c per unit area, "
         f"test jets with pT_true >= {EVAL:.0f} GeV/c: {int(s20.sum())}",
         f"{'model':22s} {'RMSE':>6s} {'MAE':>6s} {'median':>7s} {'mean':>6s} {'width':>6s} {'cover':>6s} {'train':>7s}"]
for key, m in sorted(metrics.items(), key=lambda kv: kv[1]["rmse"]):
    cov = f"{m['coverage']:.2f}" if m["coverage"] is not None else "-"
    lines.append(f"{key:22s} {m['rmse']:6.2f} {m['mae']:6.2f} {m['median']:7.2f} {m['mean']:6.2f} {m['width']:6.2f} "
                 f"{cov:>6s} {m['train_s']:6.0f}s")
lines.append("")
lines.append(f"extra leading-track cut, test jets with pT_true >= {EVAL:.0f} GeV/c: efficiency / width / median (GeV/c)")
lines.append(f"{'model':22s} " + " ".join(f"{'lead > ' + str(int(c)):>20s}" for c in LEAD_CUTS))
for key, m in sorted(metrics.items(), key=lambda kv: kv[1]["width"]):
    lines.append(f"{key:22s} " + " ".join(f"{v['eff']:6.3f} {v['width']:6.2f} {v['median']:6.2f}"
                                          for v in m["lead_cut"].values()))
if info["selection"]:
    lines.append("")
    lines.append(f"analysis-jet selection, test events ({info['selection'][0]['n_events']}): selected events, UE-only "
                 f"fraction, fraction with pT_true >= {EVAL:.0f}, fraction of truth analysis jets found")
    for e in info["selection"]:
        f3 = [("-" if e[k] is None else f"{e[k]:.3f}") for k in ("ue_only", "pt_true_ge_eval", "truth_ana_found")]
        lines.append(f"  {e['cut']:46s} {e['n_selected']:7d}  " + "  ".join(f3))
lines.append("RMSE, MAE, median, mean, width = (q84 - q16)/2 of pT_pred - pT_true in GeV/c; cover = fraction within the "
             "predicted sigma (gnll only, 0.68 if calibrated)")
(outdir / "summary.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))

# ----------------------------------------------------------------------------- plots

plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3, "legend.frameon": False})
COLOR = {"area": "0.4", "xgb": "#E69F00", "mlp": "#0072B2", "vae": "#009E73", "pfn": "#CC79A7"}
LS = {"mse": "-", "huber": "--", "mae": ":", "gnll": "-."}
NAME = {"area": r"$p_\mathrm{T}-\rho A$", "xgb": "XGBoost", "mlp": "MLP", "vae": "VAE + MLP", "pfn": "PFN (Deep Sets)"}
LOSSNAME = {"mse": "MSE", "huber": "Huber", "mae": "MAE", "gnll": "Gaussian NLL"}
PTT = r"$p_\mathrm{T}^\mathrm{true}$"
RES = r"$p_\mathrm{T}^\mathrm{pred}-p_\mathrm{T}^\mathrm{true}$"
DPT = r"$\delta p_\mathrm{T} = p_\mathrm{T}^\mathrm{raw}-\rho A-p_\mathrm{T}^\mathrm{true}$"
ns = info["n_soft"]
nlabel = f"N_soft = {ns[0]}" if len(ns) == 1 else f"N_soft = {ns[0]}-{ns[-1]}"
title = f"{nlabel}, " + r"$\langle\rho\rangle$" + f" = {info['rho_mean']:.0f} GeV/c, test jets"
FAMILIES = [m for m in ["xgb", "mlp", "vae", "pfn"] if any(k.startswith(m + "_") for k in preds)]


def label(key):
    if key == "area":
        return NAME["area"]
    m, l, w = key.split("_")
    return f"{NAME[m]}, {LOSSNAME[l]}" + (", flat" if w == "flat" else "")


def draw(ax, key, x, yv):
    yv = np.array([np.nan if v is None else v for v in yv], float)
    if key == "area":
        ax.plot(x, yv, color=COLOR["area"], lw=2.2, marker="o", ms=3, label=label(key))
        return
    m, l, w = key.split("_")
    ax.plot(x, yv, color=COLOR[m], ls=LS[l], lw=1.6, marker="s" if w == "flat" else "o", ms=3,
            alpha=0.6 if w == "flat" else 1.0, label=label(key))


def save(fig, name):
    fig.tight_layout()
    fig.savefig(outdir / f"{name}.pdf")
    config.save_figure(fig, args, name)


# 1. learning curves: rows = model, columns = loss; train dashed, validation solid; natural and flat weights
losses_seen = [l for l in ["mse", "huber", "mae", "gnll"] if any(k.split("_")[1:2] == [l] for k in histories)]
if FAMILIES:
    fig, axes = plt.subplots(len(FAMILIES), len(losses_seen), figsize=(3.6 * len(losses_seen), 2.9 * len(FAMILIES)),
                             squeeze=False)
    for i, m in enumerate(FAMILIES):
        for j, loss in enumerate(losses_seen):
            ax = axes[i, j]
            found = False
            for wname, col in [("natural", COLOR[m]), ("flat", "0.35")]:
                h = histories.get(f"{m}_{loss}_{wname}")
                if not h:
                    continue
                found = True
                x = np.arange(1, len(h["val"]) + 1)
                ax.plot(x, h["train"], color=col, ls="--", lw=1.2, label=f"train, {wname}")
                ax.plot(x, h["val"], color=col, ls="-", lw=1.6, label=f"validation, {wname}")
                ax.axvline(h["best"] + 1, color=col, lw=0.8, alpha=0.5)
            if not found:
                ax.set_visible(False)
                continue
            ax.set_title(f"{NAME[m]}: {LOSSNAME[loss]}", fontsize=10)
            ax.set_xlabel("boosting round" if m == "xgb" else "epoch")
            ax.set_ylabel("loss (standardised residual)")
            if m == "xgb":
                ax.set_xscale("log")
            ax.legend(fontsize=7)
    fig.suptitle(title, fontsize=10)
    save(fig, "learning_curves")

if "vae_stage1" in histories:
    h = histories["vae_stage1"]
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    for k, ls in [("train", "--"), ("val", "-")]:
        ax[0].plot(h[f"{k}_recon"], ls=ls, color=COLOR["vae"], label=k)
        ax[1].plot(h[f"{k}_kl"], ls=ls, color=COLOR["vae"], label=k)
    ax[0].set_title("VAE stage 1: reconstruction, mean MSE", fontsize=9)
    ax[1].set_title(rf"VAE stage 1: KL per jet ($\beta$ = {h['beta']}, {h['latent']} latent dims)", fontsize=9)
    for a in ax[:2]:
        a.set_xlabel("epoch")
        a.legend(fontsize=8)
    ax[2].bar(range(len(h["kl_per_dim"])), h["kl_per_dim"], color=COLOR["vae"])
    ax[2].set_xlabel("latent dimension")
    ax[2].set_ylabel("KL (nats)")
    ax[2].set_title(f"{h['active_dims']} of {h['latent']} latent dimensions used", fontsize=9)
    save(fig, "vae_stage1")

# 2. validation RMSE in GeV per epoch: the one metric that is comparable across losses
fig, ax = plt.subplots(figsize=(7.5, 4.6))
for key, h in histories.items():
    if key == "vae_stage1" or key.endswith("_flat") or key.startswith("xgb"):
        continue
    draw(ax, key, np.arange(1, len(h["val_rmse_gev"]) + 1), h["val_rmse_gev"])
ax.axhline(metrics["area"]["rmse"], color=COLOR["area"], lw=2, label=NAME["area"] + " (test)")
for key in [k for k in histories if k.startswith("xgb") and k.endswith("_natural")]:
    ax.axhline(min(histories[key]["val_rmse_gev"]), color=COLOR["xgb"], ls=LS[key.split("_")[1]], lw=1.2,
               label=label(key) + " (best round)")
ax.set_xlabel("epoch")
ax.set_ylabel("validation RMSE of $p_\\mathrm{T}$ (GeV/c)")
ax.set_title(title, fontsize=9)
ax.legend(fontsize=7, ncol=2)
save(fig, "val_rmse_curves")

pt_c = 0.5 * (PT_BINS[1:] + PT_BINS[:-1])
dpt_c = 0.5 * (DPT_BINS[1:] + DPT_BINS[:-1])


def perf_vs_pt(keys, name):
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for key in keys:
        v = metrics[key]["vs_pt"]
        draw(ax[0], key, pt_c, v["median"])
        draw(ax[1], key, pt_c, v["width"])
        draw(ax[2], key, pt_c, v["rms"])
    ax[0].axhline(0, color="k", lw=0.8)
    ax[0].set_ylabel(f"median of {RES} (GeV/c)")
    ax[1].set_ylabel(r"resolution $(q_{84}-q_{16})/2$ (GeV/c)")
    ax[2].set_ylabel("RMS (GeV/c)")
    for a in ax:
        a.set_xlabel(f"{PTT} (GeV/c)")
    ax[2].legend(fontsize=7)
    fig.suptitle(title, fontsize=10)
    save(fig, name)


def perf_vs_dpt(keys, name):
    fig, ax = plt.subplots(2, 3, figsize=(15, 7.6))
    panels = [("mean", f"mean of {RES} (GeV/c)"), ("rms", f"RMS of {RES} (GeV/c)"), ("width", "(q84 - q16)/2 (GeV/c)"),
              ("mse", "MSE per jet (GeV/c)$^2$"), ("huber", "Huber per jet (GeV/c)$^2$"), ("mae", "MAE per jet (GeV/c)")]
    for a, (k, yl) in zip(ax.flat, panels):
        for key in keys:
            draw(a, key, dpt_c, metrics[key]["vs_dpt"][k])
        a.set_ylabel(yl)
        a.set_xlabel(DPT + " (GeV/c)", fontsize=9)
    ax[0, 0].axhline(0, color="k", lw=0.8)
    for a in ax.flat:
        a.set_xlim(DPT_BINS[0], DPT_BINS[-1])
    for a in ax[1]:
        if any(np.any(np.isfinite(l.get_ydata()) & (np.asarray(l.get_ydata()) > 0)) for l in a.get_lines()):
            a.set_yscale("log")
    a2 = ax[0, 1].twinx()
    a2.hist(dpt, DPT_BINS, color="0.88", zorder=0)
    a2.set_ylabel("jets (grey histogram)", color="0.5")
    a2.grid(False)
    ax[0, 1].set_zorder(a2.get_zorder() + 1)
    ax[0, 1].patch.set_visible(False)
    ax[0, 0].legend(fontsize=7)
    fig.suptitle(title, fontsize=10)
    save(fig, name)


def pick(m, w="natural"):
    k = f"{m}_{args.compare_loss}_{w}"
    if k in metrics:
        return k
    cands = [c for c in metrics if c.startswith(m + "_") and c.endswith(w)]
    return cands[0] if cands else None


compare = ["area"] + [k for k in (pick(m) for m in FAMILIES) if k]
perf_vs_pt(compare, "vs_pt_models")
perf_vs_dpt(compare, "vs_dpt_models")
for m in FAMILIES:
    keys = ["area"] + sorted([k for k in metrics if k.startswith(m + "_")], key=lambda k: (k.endswith("flat"), k))
    perf_vs_pt(keys, f"vs_pt_losses_{m}")
    perf_vs_dpt(["area"] + [k for k in keys[1:] if k.endswith("natural")], f"vs_dpt_losses_{m}")

# leading-track cut: efficiency, resolution and bias against pT_true
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
best_ml = min(compare[1:], key=lambda k: metrics[k]["width"]) if len(compare) > 1 else None
for cut, ls in zip(LEAD_CUTS, ["-", "--", ":"]):
    lc = str(cut)
    clab = "no cut" if cut == 0 else f"lead > {cut:.0f} GeV/c"
    if cut > 0:
        ax[0].plot(pt_c, [np.nan if v is None else v for v in metrics["area"]["lead_cut"][lc]["eff_vs_pt"]],
                   color="k", ls=ls, marker="o", ms=3, label=clab)
    for key in ["area", best_ml] if best_ml else ["area"]:
        v = metrics[key]["lead_cut"][lc]["vs_pt"]
        col = COLOR[key.split("_")[0]]
        ax[1].plot(pt_c, [np.nan if x is None else x for x in v["width"]], color=col, ls=ls, marker="o", ms=3,
                   label=f"{label(key)}, {clab}")
        ax[2].plot(pt_c, [np.nan if x is None else x for x in v["median"]], color=col, ls=ls, marker="o", ms=3,
                   label=f"{label(key)}, {clab}")
ax[0].set_ylabel("fraction of matched jets passing")
ax[1].set_ylabel(r"resolution $(q_{84}-q_{16})/2$ (GeV/c)")
ax[2].set_ylabel(f"median of {RES} (GeV/c)")
ax[2].axhline(0, color="k", lw=0.8)
for a in ax:
    a.set_xlabel(f"{PTT} (GeV/c)")
ax[0].legend(fontsize=8)
ax[1].legend(fontsize=7)
fig.suptitle(title + ", leading-track requirement", fontsize=10)
save(fig, "lead_cut")

# residual distributions in two pT_true windows
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
for a, (lo, hi) in zip(ax, [(EVAL, 200), (40, 60)]):
    s = (truth >= lo) & (truth < hi)
    for key in compare:
        r = preds[key][s] - truth[s]
        a.hist(r, np.arange(-40, 41, 1), histtype="step", lw=1.6, color=COLOR[key.split("_")[0]],
               label=f"{label(key)}: w = {width(r):.1f}")
    a.set_yscale("log")
    a.set_xlabel(f"{RES} (GeV/c)")
    a.set_ylabel("jets")
    a.set_title(f"{lo} <= " + PTT + f" < {hi} GeV/c", fontsize=10)
    a.legend(fontsize=7)
fig.suptitle(title, fontsize=10)
save(fig, "residuals")

# response matrices: predicted pT vs true pT
fig, ax = plt.subplots(1, len(compare), figsize=(3.6 * len(compare), 3.6), squeeze=False)
edges = np.arange(0, 151, 2.5)
for a, key in zip(ax[0], compare):
    a.hist2d(truth, preds[key], [edges, edges], cmin=1, norm="log", cmap="viridis")
    a.plot([0, 150], [0, 150], color="w", lw=0.8)
    a.set_xlabel(f"{PTT} (GeV/c)")
    a.set_ylabel("predicted $p_\\mathrm{T}$ (GeV/c)")
    a.set_title(label(key), fontsize=9)
    a.grid(False)
fig.suptitle(title, fontsize=10)
save(fig, "response")
print(f"outputs in {outdir}")
