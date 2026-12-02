"""Embedding surrogate: learn P(pT_PbPb | pT_pp, pp-jet features, background-event features) and build response
matrices without embedding.

Reads one response_dataset file (sim/response_dataset.cc: one row per pp jet, anti-kT R = 0.4, pT_pp > 5 GeV/c,
|eta| < 0.5, matched to the closest jet of the embedded event within DeltaR < 0.2). The target of the generative
models is the response
    y = pT_sub - pT_pp,   pT_sub = pT_raw - rho * A of the matched embedded jet,
so that a generated Pb-Pb jet is pT_PbPb = pT_pp + y. A classifier gives the probability that the pp jet is found
(matched) at all. Conditions: the pp jet (log pT, |eta|, multiplicity, leading-particle fractions, girth, pTD, m/pT)
and the background (host) event alone (rho, its spread sigma, multiplicity, summed pT), i.e. what is known before
embedding. The number of soft events N is never an input.

Models of y given the conditions:
  rc        standard factorised smearing: y = delta-pT of a random cone in a training background event with similar
            rho (deciles); no jet dependence, no embedding needed
  binned    the conventional embedding response: y resampled from training jets in the same pT_pp bin (and rho
            decile); needs the full embedding
  gauss     MLP -> mean and width of a Gaussian (heteroscedastic regression)
  mdn       mixture density network, K Gaussians
  flow      conditional normalising flow: affine (mu, sigma) followed by a monotonic rational-quadratic spline
  flow_pt   the same flow conditioned on pT_pp and the event only (no jet-shape inputs)
  diffusion conditional DDPM on y with an MLP denoiser (sampling only, no density)
Evaluation on the test split (disjoint hard events and background pools): distributions of y in pT_pp bins
(Wasserstein-1, KS, quantiles), response matrices with the efficiency, folded pT_PbPb spectrum, probability integral
transform (PIT) calibration, dependence on jet and event features, negative log-likelihood and generation time.

Usage: python ml/embedding_surrogate.py --input response_dataset/response_dataset_N100.root
          [--models rc,binned,gauss,mdn,flow,flow_pt,diffusion] [--epochs 40]
"""
import json
import time

import config
import numpy as np

parser = config.make_parser(__doc__.splitlines()[0], default_input="response_dataset/response_dataset_N100.root",
                            default_tree="jets")
parser.add_argument("--models", default="rc,binned,gauss,mdn,flow,flow_pt,diffusion")
parser.add_argument("--pt-min", type=float, default=5.0)
parser.add_argument("--pt-max", type=float, default=200.0)
parser.add_argument("--epochs", type=int, default=40)
parser.add_argument("--diff-epochs", type=int, default=80)
parser.add_argument("--batch", type=int, default=4096)
parser.add_argument("--lr", type=float, default=2e-3)
parser.add_argument("--mdn-k", type=int, default=8)
parser.add_argument("--flow-bins", type=int, default=16)
parser.add_argument("--diff-steps", type=int, default=100)
parser.add_argument("--pit-jets", type=int, default=20000, help="test jets used for the sample-based PIT")
parser.add_argument("--pit-samples", type=int, default=64)
parser.add_argument("--device", default="auto")
parser.add_argument("--tag", default=None)
parser.add_argument("--train-frac", type=float, default=1.0,
                    help="use this fraction of the embedded training and validation events (whole events), to study how "
                         "much embedding the surrogate needs; the random cones and the test set always use all events")
args = parser.parse_args()
np.random.seed(args.seed)

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

torch.manual_seed(args.seed)
dev = torch.device("mps" if args.device == "auto" and torch.backends.mps.is_available()
                   else ("cpu" if args.device == "auto" else args.device))
infile = config.resolve_input(args.input)
tag = args.tag or (infile.stem + (f"_frac{args.train_frac:g}" if args.train_frac < 1 else "")
                   + (f"_s{args.seed}" if args.seed != 42 else ""))
args.outdir = str(config.prepare_outdir(args) / "embedding_surrogate" / tag)
outdir = config.prepare_outdir(args)
MODELS = [m for m in args.models.split(",") if m]

# ============================================================================= data
JET = ["log_pt_pp", "abs_eta_pp", "n_const_pp", "z_lead_pp", "z2_pp", "girth_pp", "ptd_pp", "m_pt_pp"]
EVT = ["rho_bkg", "sigma_bkg", "mult_bkg", "sumpt_bkg"]
FEATS = {"full": JET + EVT, "pt": ["log_pt_pp"] + EVT}
BRANCHES = ["event", "split", "n_soft", "pt_pp", "eta_pp", "n_const_pp", "lead_pp", "z_lead_pp", "girth_pp", "ptd_pp",
            "mass_pp", "rho_bkg", "sigma_bkg", "mult_bkg", "sumpt_bkg", "dpt_rc", "matched", "pt_sub", "pt_raw", "rho",
            "area", "eta", "is_analysis_jet", "is_truth_ana", "soft_pt_in_jet", "shared_frac"]
t0 = time.time()
import uproot  # noqa: E402

with uproot.open(infile) as f:
    raw = f[args.tree].arrays(BRANCHES, library="np", entry_stop=args.max_entries)
sel = (raw["pt_pp"] >= args.pt_min) & (raw["pt_pp"] < args.pt_max)
d = {k: v[sel] for k, v in raw.items()}
d["log_pt_pp"] = np.log(d["pt_pp"])
d["abs_eta_pp"] = np.abs(d["eta_pp"])
d["z2_pp"] = d["lead_pp"][:, 1] / d["pt_pp"]
d["m_pt_pp"] = d["mass_pp"] / d["pt_pp"]
del raw
split = d["split"]
IDX = {n: np.where(split == i)[0] for i, n in enumerate(["train", "val", "test"])}
TRAIN_ALL = IDX["train"]  # all training background events, for the random cones (no embedding needed)
if args.train_frac < 1:
    ev_keep = np.random.default_rng(args.seed + 99).uniform(size=d["event"].max() + 1) < args.train_frac
    for k in ("train", "val"):
        IDX[k] = IDX[k][ev_keep[d["event"][IDX[k]]]]
matched = d["matched"] == 1
y_gev = (d["pt_sub"] - d["pt_pp"]).astype(np.float64)
tr_m = IDX["train"][matched[IDX["train"]]]
Y_MU, Y_SD = float(y_gev[tr_m].mean()), float(y_gev[tr_m].std())
y_std = ((y_gev - Y_MU) / Y_SD).astype(np.float32)
X = {}
for fs, cols in FEATS.items():
    A = np.column_stack([d[c] for c in cols]).astype(np.float64)
    mu, sd = A[IDX["train"]].mean(0), A[IDX["train"]].std(0) + 1e-9
    X[fs] = ((A - mu) / sd).astype(np.float32)
n_soft = np.unique(d["n_soft"])
info = {"input": str(infile), "tag": tag, "train_frac": args.train_frac, "seed": args.seed, "n_soft": n_soft.tolist() if len(n_soft) < 5 else [int(n_soft.min()),
        int(n_soft.max())], "rho_mean": float(d["rho"].mean()), "rho_bkg_mean": float(d["rho_bkg"].mean()),
        "y_mean": Y_MU, "y_std": Y_SD, "features": FEATS, "pt_range": [args.pt_min, args.pt_max],
        "n_jets": {k: int(len(v)) for k, v in IDX.items()},
        "n_matched": {k: int(matched[v].sum()) for k, v in IDX.items()}}
print(f"{infile.name}: {len(y_gev)} pp jets ({info['n_jets']}), matched {info['n_matched']}, "
      f"y = {Y_MU:.2f} +- {Y_SD:.2f} GeV, <rho> = {info['rho_mean']:.1f}, {time.time() - t0:.0f} s", flush=True)

# rho deciles of the training background events, for the non-parametric baselines
RHO_EDGES = np.quantile(d["rho_bkg"][IDX["train"]], np.linspace(0, 1, 11))
RHO_EDGES[0], RHO_EDGES[-1] = -np.inf, np.inf
rho_bin = np.clip(np.digitize(d["rho_bkg"], RHO_EDGES) - 1, 0, 9)
if len(n_soft) == 1:
    rho_bin[:] = 0  # fixed N: one background class, as one centrality class in data
PT_FINE = np.array([5, 7.5, 10, 12.5, 15, 17.5, 20, 25, 30, 35, 40, 50, 60, 70, 80, 100, 120, 150, 200], float)
pt_fine_bin = np.clip(np.digitize(d["pt_pp"], PT_FINE) - 1, 0, len(PT_FINE) - 2)


# ============================================================================= torch models
def mlp(n_in, n_out, hidden=(128, 128, 128)):
    layers, last = [], n_in
    for h in hidden:
        layers += [nn.Linear(last, h), nn.SiLU()]
        last = h
    layers.append(nn.Linear(last, n_out))
    return nn.Sequential(*layers)


LOG2PI = float(np.log(2 * np.pi))


def normal_cdf(z):
    return 0.5 * (1 + torch.erf(z / np.sqrt(2)))


class Gauss(nn.Module):
    def __init__(self, n_in):
        super().__init__()
        self.net = mlp(n_in, 2)

    def params(self, x):
        mu, lv = self.net(x).unbind(1)
        return mu, lv.clamp(-9, 5)

    def log_prob(self, x, y):
        mu, lv = self.params(x)
        return -0.5 * (LOG2PI + lv + (y - mu) ** 2 * torch.exp(-lv))

    def cdf(self, x, y):
        mu, lv = self.params(x)
        return normal_cdf((y - mu) * torch.exp(-0.5 * lv))

    def sample(self, x):
        mu, lv = self.params(x)
        return mu + torch.exp(0.5 * lv) * torch.randn_like(mu)


class MDN(nn.Module):
    def __init__(self, n_in, k):
        super().__init__()
        self.k = k
        self.net = mlp(n_in, 3 * k)

    def params(self, x):
        logit, mu, ls = self.net(x).split(self.k, 1)
        return F.log_softmax(logit, 1), mu, ls.clamp(-7, 3)

    def log_prob(self, x, y):
        lw, mu, ls = self.params(x)
        z = (y[:, None] - mu) * torch.exp(-ls)
        return torch.logsumexp(lw - 0.5 * z ** 2 - ls - 0.5 * LOG2PI, 1)

    def cdf(self, x, y):
        lw, mu, ls = self.params(x)
        return (lw.exp() * normal_cdf((y[:, None] - mu) * torch.exp(-ls))).sum(1)

    def sample(self, x):
        lw, mu, ls = self.params(x)
        k = torch.multinomial(lw.exp(), 1).squeeze(1)
        r = torch.arange(len(k), device=k.device)
        return mu[r, k] + torch.exp(ls[r, k]) * torch.randn(len(k), device=k.device)


def rq_spline(x, w, h, dv, inverse=False, bound=5.0, min_bin=1e-3, min_d=1e-3):
    """Monotonic rational-quadratic spline on [-bound, bound], identity outside (Durkan et al. 2019).
    x: (n,), w, h: (n, K) unnormalised bin widths and heights, dv: (n, K - 1) unnormalised inner derivatives.
    Returns the transformed values and log |d out / d in|."""
    K = w.shape[1]
    inside = (x > -bound) & (x < bound)
    out, logdet = x.clone(), torch.zeros_like(x)
    if not inside.any():
        return out, logdet
    xi, w, h, dv = x[inside], w[inside], h[inside], dv[inside]
    w = min_bin + (1 - min_bin * K) * F.softmax(w, 1)
    h = min_bin + (1 - min_bin * K) * F.softmax(h, 1)
    cw = F.pad(torch.cumsum(w, 1), (1, 0)) * 2 * bound - bound
    ch = F.pad(torch.cumsum(h, 1), (1, 0)) * 2 * bound - bound
    cw[:, 0], cw[:, -1], ch[:, 0], ch[:, -1] = -bound, bound, -bound, bound
    w, h = cw[:, 1:] - cw[:, :-1], ch[:, 1:] - ch[:, :-1]
    der = F.pad(min_d + F.softplus(dv), (1, 1), value=1.0)  # slope 1 at the edges: continuous with the identity
    edges = ch if inverse else cw
    b = (torch.searchsorted(edges.contiguous(), xi[:, None].contiguous()) - 1).clamp(0, K - 1)
    g = lambda a: a.gather(1, b).squeeze(1)  # noqa: E731
    cwk, wk, chk, hk = g(cw[:, :-1]), g(w), g(ch[:, :-1]), g(h)
    dk, dk1 = g(der[:, :-1]), g(der[:, 1:])
    delta = hk / wk
    if not inverse:
        th = (xi - cwk) / wk
        tt = th * (1 - th)
        den = delta + (dk + dk1 - 2 * delta) * tt
        yo = chk + hk * (delta * th ** 2 + dk * tt) / den
        dnum = delta ** 2 * (dk1 * th ** 2 + 2 * delta * tt + dk * (1 - th) ** 2)
        ld = torch.log(dnum) - 2 * torch.log(den)
    else:
        s = dk + dk1 - 2 * delta
        a = hk * (delta - dk) + (xi - chk) * s
        bb = hk * dk - (xi - chk) * s
        c = -delta * (xi - chk)
        th = (2 * c) / (-bb - torch.sqrt((bb ** 2 - 4 * a * c).clamp_min(0)))
        yo = th * wk + cwk
        tt = th * (1 - th)
        den = delta + s * tt
        dnum = delta ** 2 * (dk1 * th ** 2 + 2 * delta * tt + dk * (1 - th) ** 2)
        ld = -(torch.log(dnum) - 2 * torch.log(den))
    out[inside], logdet[inside] = yo, ld
    return out, logdet


class Flow(nn.Module):
    """y -> u = (y - mu(x)) / sigma(x) -> z = spline(u; x), z ~ N(0, 1)."""

    def __init__(self, n_in, k):
        super().__init__()
        self.k = k
        self.net = mlp(n_in, 2 + 3 * k - 1)

    def params(self, x):
        p = self.net(x)
        return p[:, 0], p[:, 1].clamp(-5, 3), p[:, 2:2 + self.k], p[:, 2 + self.k:2 + 2 * self.k], p[:, 2 + 2 * self.k:]

    def to_z(self, x, y):
        mu, ls, w, h, dv = self.params(x)
        z, ld = rq_spline((y - mu) * torch.exp(-ls), w, h, dv)
        return z, ld - ls

    def log_prob(self, x, y):
        z, ld = self.to_z(x, y)
        return -0.5 * (LOG2PI + z ** 2) + ld

    def cdf(self, x, y):
        return normal_cdf(self.to_z(x, y)[0])

    def sample(self, x):
        mu, ls, w, h, dv = self.params(x)
        u, _ = rq_spline(torch.randn(len(x), device=x.device), w, h, dv, inverse=True)
        return mu + torch.exp(ls) * u


class Diffusion(nn.Module):
    """DDPM on the standardised y, cosine noise schedule, MLP denoiser eps(y_t, t, x)."""

    def __init__(self, n_in, steps):
        super().__init__()
        self.T = steps
        s = torch.linspace(0, 1, steps + 1)
        abar = torch.cos((s + 0.008) / 1.008 * np.pi / 2) ** 2
        abar = abar / abar[0]
        beta = (1 - abar[1:] / abar[:-1]).clamp(max=0.999)
        self.register_buffer("beta", beta)
        self.register_buffer("abar", torch.cumprod(1 - beta, 0))
        self.register_buffer("freq", torch.arange(1, 9, dtype=torch.float32) * np.pi)
        self.net = mlp(1 + 16 + n_in, 1, hidden=(256, 256, 256))

    def eps(self, yt, t, x):
        tf = (t.float() / self.T)[:, None] * self.freq
        return self.net(torch.cat([yt[:, None], torch.sin(tf), torch.cos(tf), x], 1)).squeeze(1)

    def loss(self, x, y):
        t = torch.randint(0, self.T, (len(y),), device=y.device)
        e = torch.randn_like(y)
        ab = self.abar[t]
        return (self.eps(torch.sqrt(ab) * y + torch.sqrt(1 - ab) * e, t, x) - e) ** 2

    @torch.no_grad()
    def sample(self, x, clip=12.0):
        """ancestral sampling; the predicted clean value is clipped to +-clip standard deviations at every step, which
        removes the rare runaway samples of the unclipped chain without touching the bulk"""
        yt = torch.randn(len(x), device=x.device)
        for t in range(self.T - 1, -1, -1):
            tt = torch.full((len(x),), t, device=x.device, dtype=torch.long)
            b, ab = self.beta[t], self.abar[t]
            ab_prev = self.abar[t - 1] if t > 0 else torch.ones_like(ab)
            y0 = ((yt - torch.sqrt(1 - ab) * self.eps(yt, tt, x)) / torch.sqrt(ab)).clamp(-clip, clip)
            yt = (torch.sqrt(ab_prev) * b * y0 + torch.sqrt(1 - b) * (1 - ab_prev) * yt) / (1 - ab)
            if t > 0:
                yt = yt + torch.sqrt(b * (1 - ab_prev) / (1 - ab)) * torch.randn_like(yt)
        return yt


class Efficiency(nn.Module):
    def __init__(self, n_in):
        super().__init__()
        self.net = mlp(n_in, 1, hidden=(64, 64))

    def forward(self, x):
        return self.net(x).squeeze(1)


def train(model, xs, ys, loss_fn, epochs, patience=6):
    """Adam, halve the learning rate on plateau, early stopping on the validation loss; returns the history.
    Small training sets (--train-frac) get smaller batches and more epochs, so that every model sees at least about
    4000 optimiser steps and the patience covers at least about 300 steps; the full datasets are not affected."""
    model.to(dev)
    batch = min(args.batch, max(256, len(ys["train"]) // 20))
    steps = int(np.ceil(len(ys["train"]) / batch))
    epochs = min(max(epochs, int(np.ceil(4000 / steps))), 2000)
    patience = max(patience, int(np.ceil(300 / steps)))
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=max(2, patience // 3))
    xt, yt = torch.from_numpy(xs["train"]).to(dev), torch.from_numpy(ys["train"]).to(dev)
    xv, yv = torch.from_numpy(xs["val"]).to(dev), torch.from_numpy(ys["val"]).to(dev)
    hist, best, state, wait = {"train": [], "val": []}, np.inf, None, 0
    gen = torch.Generator(device="cpu").manual_seed(args.seed)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(yt), generator=gen).to(dev)
        tot = 0.
        for i in range(0, len(perm), batch):
            ii = perm[i:i + batch]
            l = loss_fn(model, xt[ii], yt[ii]).mean()
            opt.zero_grad()
            l.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += l.item() * len(ii)
        model.eval()
        torch.manual_seed(args.seed)  # same diffusion noise every epoch, comparable validation losses
        with torch.no_grad():
            vl = float(torch.cat([loss_fn(model, xv[i:i + 65536], yv[i:i + 65536])
                                  for i in range(0, len(yv), 65536)]).mean())
        hist["train"].append(tot / len(perm))
        hist["val"].append(vl)
        sched.step(vl)
        if vl < best - 1e-4:
            best, state, wait = vl, {k: v.detach().clone() for k, v in model.state_dict().items()}, 0
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(state)
    model.eval()
    hist["best"] = int(np.argmin(hist["val"]))
    return hist


@torch.no_grad()
def batched(fn, *arrays, size=65536):
    out = []
    for i in range(0, len(arrays[0]), size):
        out.append(fn(*[torch.from_numpy(np.ascontiguousarray(a[i:i + size])).to(dev) for a in arrays]).cpu())
    return torch.cat(out).numpy().astype(np.float64)


# ============================================================================= fit and generate
te = IDX["test"]
te_m = te[matched[te]]
rng = np.random.default_rng(args.seed)
gen, pit, nll, timing, histories, eff_pred = {}, {}, {}, {}, {}, {}

# efficiency: binned in pT_pp (x rho decile) from the training embedding, and an MLP classifier
tr = IDX["train"]
eff_tab = np.zeros((len(PT_FINE) - 1, 10))
for i in range(len(PT_FINE) - 1):
    for r in range(10):
        s = tr[(pt_fine_bin[tr] == i) & (rho_bin[tr] == r)]
        eff_tab[i, r] = matched[s].mean() if len(s) else np.nan
row_mean = np.array([np.nanmean(r) if np.isfinite(r).any() else np.nan for r in eff_tab])
row_mean = np.where(np.isnan(row_mean), np.nanmean(row_mean), row_mean)
eff_tab = np.where(np.isnan(eff_tab), row_mean[:, None], eff_tab)
eff_pred["binned"] = eff_tab[pt_fine_bin[te], rho_bin[te]]
t1 = time.time()
effnet = Efficiency(X["full"].shape[1])
mvals = matched.astype(np.float32)
histories["efficiency"] = train(effnet, {k: X["full"][IDX[k]] for k in ("train", "val")},
                                {k: mvals[IDX[k]] for k in ("train", "val")},
                                lambda m, x, y: F.binary_cross_entropy_with_logits(m(x), y, reduction="none"),
                                args.epochs)
eff_pred["mlp"] = 1 / (1 + np.exp(-batched(effnet, X["full"][te])))
timing["efficiency"] = time.time() - t1
print(f"efficiency classifier: {len(histories['efficiency']['val'])} epochs, {timing['efficiency']:.0f} s", flush=True)


def ecdf_value(sorted_vals, v):
    return np.searchsorted(sorted_vals, v, side="right") / max(len(sorted_vals), 1)


pos_te_m = matched[te]  # rows of te that were found in the embedding
gen_all = {}  # one generated y for every test pp jet, found or not (the efficiency decides which are kept)
for name in MODELS:
    t1 = time.time()
    if name == "rc":
        ev_tr = np.unique(d["event"][TRAIN_ALL], return_index=True)[1]
        rows = TRAIN_ALL[ev_tr]  # one random cone per training event
        pools = [np.sort(d["dpt_rc"][rows][rho_bin[rows] == r]) for r in range(10)]
        g = np.empty(len(te))
        u = np.full(len(te), np.nan)
        for r in range(10):
            s = rho_bin[te] == r
            if not s.any():
                continue
            pool = pools[r] if len(pools[r]) else np.sort(d["dpt_rc"][rows])
            g[s] = rng.choice(pool, s.sum())
            u[s] = ecdf_value(pool, y_gev[te][s])
        gen_all[name], pit[name] = g, u[pos_te_m]
    elif name == "binned":
        g = np.empty(len(te))
        u = np.full(len(te), np.nan)
        for i in range(len(PT_FINE) - 1):
            for r in range(10):
                s = (pt_fine_bin[te] == i) & (rho_bin[te] == r)
                if not s.any():
                    continue
                pool = tr_m[(pt_fine_bin[tr_m] == i) & (rho_bin[tr_m] == r)]
                if len(pool) < 20:
                    pool = tr_m[pt_fine_bin[tr_m] == i]
                w = 1
                while len(pool) < 20 and w < len(PT_FINE):  # small training sets: widen to neighbouring pT bins
                    pool = tr_m[np.abs(pt_fine_bin[tr_m] - i) <= w]
                    w += 1
                pool = np.sort(y_gev[pool])
                g[s] = rng.choice(pool, s.sum())
                u[s] = ecdf_value(pool, y_gev[te][s])
        gen_all[name], pit[name] = g, u[pos_te_m]
    else:
        fs = "pt" if name.endswith("_pt") else "full"
        base = name.replace("_pt", "")
        n_in = X[fs].shape[1]
        model = {"gauss": lambda: Gauss(n_in), "mdn": lambda: MDN(n_in, args.mdn_k),
                 "flow": lambda: Flow(n_in, args.flow_bins), "diffusion": lambda: Diffusion(n_in, args.diff_steps)}[base]()
        xs = {k: X[fs][IDX[k][matched[IDX[k]]]] for k in ("train", "val")}
        ys = {k: y_std[IDX[k][matched[IDX[k]]]] for k in ("train", "val")}
        loss = (lambda m, x, y: m.loss(x, y)) if base == "diffusion" else (lambda m, x, y: -m.log_prob(x, y))
        histories[name] = train(model, xs, ys, loss, args.diff_epochs if base == "diffusion" else args.epochs)
        timing[name + "_train"] = time.time() - t1
        torch.manual_seed(args.seed + 1)
        if dev.type == "mps":
            torch.mps.synchronize()
        t2 = time.time()
        gen_all[name] = Y_MU + Y_SD * batched(model.sample, X[fs][te])
        if dev.type == "mps":
            torch.mps.synchronize()
        timing[name + "_generate"] = time.time() - t2
        if base == "diffusion":  # PIT from the rank of the true value among samples, on a subset
            sub = rng.choice(len(te_m), min(args.pit_jets, len(te_m)), replace=False)
            xs_rep = np.repeat(X[fs][te_m][sub], args.pit_samples, 0)
            smp = batched(model.sample, xs_rep).reshape(len(sub), args.pit_samples)
            yt_sub = y_std[te_m][sub][:, None]
            pit[name] = ((smp < yt_sub).sum(1) + rng.uniform(0, 1, len(sub))) / (args.pit_samples + 1)
        else:
            pit[name] = batched(model.cdf, X[fs][te_m], y_std[te_m])
            nll[name] = float(-batched(model.log_prob, X[fs][te_m], y_std[te_m]).mean() + np.log(Y_SD))
    timing.setdefault(name + "_generate", time.time() - t1)
    gen[name] = gen_all[name][pos_te_m]
    print(f"{name}: done in {time.time() - t1:.0f} s" + (f", {len(histories[name]['val'])} epochs, "
          f"test NLL {nll[name]:.3f}" if name in nll else ""), flush=True)

# ============================================================================= metrics
from scipy.stats import ks_2samp, wasserstein_distance  # noqa: E402

PT_BINS = np.array([5, 10, 20, 30, 40, 60, 80, 120, 200], float)
PT_BINS = PT_BINS[(PT_BINS >= args.pt_min - 1e-6) & (PT_BINS <= args.pt_max + 1e-6)]
pt_te = d["pt_pp"][te_m]
y_te = y_gev[te_m]


def width(a):
    q16, q84 = np.percentile(a, [16, 84])
    return 0.5 * (q84 - q16)


def summary(a):
    if len(a) < 2:
        return {k: float("nan") for k in ("mean", "std", "median", "width", "q025", "q975")}
    q = np.percentile(a, [2.5, 16, 50, 84, 97.5])
    return {"mean": float(a.mean()), "std": float(a.std()), "median": float(q[2]), "width": float(0.5 * (q[3] - q[1])),
            "q025": float(q[0]), "q975": float(q[4])}


metrics = {"embedding": {"vs_pt": [summary(y_te[(pt_te >= a) & (pt_te < b)]) for a, b in zip(PT_BINS[:-1], PT_BINS[1:])],
                         "all": summary(y_te)}}
# statistical floor: the distance between two independent samples of an ideal model, evaluated like the models.
# Every test jet gets a found flag and a y resampled from the test jets in its own fine pT_pp bin (2.5 to 50 GeV/c
# wide) and, for a mixed background level, its own rho_bkg decile, twice; the two samples have the same jets and the
# same one-draw-per-jet noise as a model compared with the embedding, also in sparsely populated bins
rs_floor = np.random.default_rng(args.seed + 1234)
fb_te = pt_fine_bin[te] * 10 + rho_bin[te]
found_te = matched[te]
y_floor = np.zeros((2, len(te)))
f_floor = np.zeros((2, len(te)), bool)
for i in np.unique(fb_te):
    s = fb_te == i
    pool = y_gev[te][s & found_te]
    for k in range(2):
        f_floor[k, s] = rs_floor.uniform(size=s.sum()) < found_te[s].mean()
        if len(pool):
            y_floor[k, s] = rs_floor.choice(pool, s.sum())
ya, yb = y_floor[0][found_te], y_floor[1][found_te]
metrics["embedding"]["w1_floor"] = float(wasserstein_distance(ya, yb))
metrics["embedding"]["ks_floor"] = float(ks_2samp(ya, yb).statistic)
metrics["embedding"]["w1_floor_vs_pt"] = []
for a, b in zip(PT_BINS[:-1], PT_BINS[1:]):
    s = (pt_te >= a) & (pt_te < b)
    metrics["embedding"]["w1_floor_vs_pt"].append(
        float(wasserstein_distance(ya[s], yb[s])) if s.sum() >= 2 else float("nan"))
for name in MODELS:
    g = gen[name]
    m = {"all": summary(g), "w1": float(wasserstein_distance(y_te, g)), "ks": float(ks_2samp(y_te, g).statistic),
         "vs_pt": [], "w1_vs_pt": [], "ks_vs_pt": [], "nll": nll.get(name),
         "pit_ks": float(np.max(np.abs(np.sort(pit[name]) - (np.arange(len(pit[name])) + 0.5) / len(pit[name])))),
         "cover68": float(((pit[name] > 0.16) & (pit[name] < 0.84)).mean()),
         "cover95": float(((pit[name] > 0.025) & (pit[name] < 0.975)).mean())}
    for a, b in zip(PT_BINS[:-1], PT_BINS[1:]):
        s = (pt_te >= a) & (pt_te < b)
        m["vs_pt"].append(summary(g[s]))
        ok = s.sum() >= 2
        m["w1_vs_pt"].append(float(wasserstein_distance(y_te[s], g[s])) if ok else float("nan"))
        m["ks_vs_pt"].append(float(ks_2samp(y_te[s], g[s]).statistic) if ok else float("nan"))
    metrics[name] = m

# what the response is made of (embedding only): y = background in the cone + rho shift + reclustering of the hard event
#   bkg     = soft pT clustered into the jet - rho_bkg * A   (what a random cone measures)
#   rhoshift = -(rho - rho_bkg) * A                          (rho of the combined event also sees the hard event)
#   hard    = pT_raw - soft pT in the jet - pT_pp            (hard-event pT gained or lost by the embedded jet)
area_te = d["area"][te_m]
comp = {"bkg": d["soft_pt_in_jet"][te_m] - d["rho_bkg"][te_m] * area_te,
        "rhoshift": -(d["rho"][te_m] - d["rho_bkg"][te_m]) * area_te,
        "hard": d["pt_raw"][te_m] - d["soft_pt_in_jet"][te_m] - pt_te}
metrics["decomposition"] = {k: [summary(v[(pt_te >= a) & (pt_te < b)]) for a, b in zip(PT_BINS[:-1], PT_BINS[1:])]
                            for k, v in comp.items()}
metrics["decomposition"]["all"] = {k: summary(v) for k, v in comp.items()}
metrics["decomposition"]["shared_frac_median"] = [float(np.median(d["shared_frac"][te_m][(pt_te >= a) & (pt_te < b)]))
                                                  if ((pt_te >= a) & (pt_te < b)).any() else float("nan")
                                                  for a, b in zip(PT_BINS[:-1], PT_BINS[1:])]
metrics["dpt_rc"] = summary(d["dpt_rc"][te][np.unique(d["event"][te], return_index=True)[1]])

# mixed background levels: the same metrics in slices of the number of soft events (one model for all "centralities")
NS_SLICES = [(1, 20), (21, 40), (41, 60), (61, 80), (81, 100), (101, 120)]
ns_te = d["n_soft"][te_m]
if len(n_soft) > 1:
    metrics["embedding"]["vs_nsoft"] = [summary(y_te[(ns_te >= a) & (ns_te <= b)]) for a, b in NS_SLICES]
    for name in MODELS:
        m = metrics[name]
        m["vs_nsoft"], m["w1_vs_nsoft"] = [], []
        for a, b in NS_SLICES:
            s = (ns_te >= a) & (ns_te <= b)
            m["vs_nsoft"].append(summary(gen[name][s]))
            m["w1_vs_nsoft"].append(float(wasserstein_distance(y_te[s], gen[name][s])) if s.sum() >= 2 else float("nan"))
    info["nsoft_slices"] = NS_SLICES

# response matrix P(pT_PbPb bin | pT_pp bin), the miss probability as the first row
MEAS = np.arange(-20, 205, 5.0)  # pT_PbPb bins; under- and overflow are folded into the first and last bin
pt_all_te = d["pt_pp"][te]
tbin_all = np.clip(np.digitize(pt_all_te, PT_BINS) - 1, 0, len(PT_BINS) - 2)


def response(pt_meas, found, tbin=tbin_all):
    """columns: pp-jet pT bins; row 0: not found, rows 1...: pT_PbPb bins"""
    Rm = np.zeros((len(MEAS), len(PT_BINS) - 1))
    mb = np.clip(np.digitize(pt_meas, MEAS) - 1, 0, len(MEAS) - 2) + 1
    np.add.at(Rm, (np.where(found, mb, 0), tbin), 1)
    return Rm / np.maximum(Rm.sum(0, keepdims=True), 1)


def tv_columns(A, B):
    return 0.5 * np.abs(A - B).sum(0)


found_te = matched[te]
meas_te = d["pt_sub"][te]
R = {"embedding": response(meas_te, found_te)}
for name in MODELS:
    eff = eff_pred["binned" if name in ("rc", "binned") else "mlp"]
    f = rng.uniform(size=len(te)) < eff
    R[name] = response(pt_all_te + gen_all[name], f)
    metrics[name]["tv_vs_pt"] = tv_columns(R[name], R["embedding"]).tolist()
    metrics[name]["tv"] = float(np.mean(metrics[name]["tv_vs_pt"][1:]))  # pT_pp >= 10 GeV/c
    metrics[name]["eff_vs_pt"] = [float(f[tbin_all == i].mean()) for i in range(len(PT_BINS) - 1)]
metrics["embedding"]["eff_vs_pt"] = [float(found_te[tbin_all == i].mean()) for i in range(len(PT_BINS) - 1)]
# statistical floor of the response-matrix comparison, with the resampled ideal model above
tv_floor = tv_columns(response(d["pt_pp"][te] + y_floor[0], f_floor[0]),
                      response(d["pt_pp"][te] + y_floor[1], f_floor[1])).tolist()
metrics["embedding"]["tv_floor_vs_pt"] = tv_floor

# folded spectrum: the test pp jets folded with each model against the embedded spectrum; summary = generated over
# embedded number of found jets with 20 <= pT_PbPb < 40 and 40 <= pT_PbPb < 80 GeV/c
spec_edges = np.arange(-20, 155, 5.0)
h_emb = np.histogram(meas_te[found_te], spec_edges)[0]
fold = {"edges": spec_edges.tolist(), "embedding": h_emb.tolist()}
for name in MODELS:
    eff = eff_pred["binned" if name in ("rc", "binned") else "mlp"]
    f = np.random.default_rng(args.seed + 7).uniform(size=len(te)) < eff
    fold[name] = np.histogram((pt_all_te + gen_all[name])[f], spec_edges)[0].tolist()
    for a, b in ((20, 40), (40, 80)):
        w = (spec_edges[:-1] >= a) & (spec_edges[1:] <= b)
        metrics[name][f"fold_{a}_{b}"] = float(np.sum(np.array(fold[name])[w]) / max(np.sum(h_emb[w]), 1))
metrics["fold"] = fold

# timing per generated jet, against the embedding itself
for name in MODELS:
    metrics[name]["us_per_jet"] = 1e6 * timing[name + "_generate"] / len(te)
    if name + "_train" in timing:
        metrics[name]["train_s"] = timing[name + "_train"]
info["pt_bins"] = PT_BINS.tolist()
info["meas_bins"] = MEAS.tolist()
with open(outdir / "results.json", "w") as fo:
    json.dump({"info": info, "metrics": metrics, "histories": histories,
               "response": {k: v.tolist() for k, v in R.items()}}, fo)

lines = [f"{tag}: N_soft = {info['n_soft']}, <rho> = {info['rho_mean']:.1f} GeV/c per unit area, test pp jets "
         f"{len(te)}, matched {len(te_m)}; y = pT_sub - pT_pp",
         f"{'model':12s} {'W1':>6s} {'KS':>6s} {'NLL':>6s} {'TV':>6s} {'PITks':>6s} {'cov68':>6s} {'cov95':>6s} "
         f"{'width':>6s} {'median':>7s} {'us/jet':>7s}",
         f"{'embedding':12s} {metrics['embedding']['w1_floor']:6.3f} {metrics['embedding']['ks_floor']:6.3f} {'':>6s} {np.mean(tv_floor[1:]):6.3f} {'':>6s} {'':>6s} {'':>6s} "
         f"{metrics['embedding']['all']['width']:6.2f} {metrics['embedding']['all']['median']:+7.2f}"]
for name in MODELS:
    m = metrics[name]
    lines.append(f"{name:12s} {m['w1']:6.3f} {m['ks']:6.3f} {m['nll'] if m['nll'] is not None else float('nan'):6.3f} "
                 f"{m['tv']:6.3f} {m['pit_ks']:6.3f} {m['cover68']:6.3f} {m['cover95']:6.3f} {m['all']['width']:6.2f} "
                 f"{m['all']['median']:+7.2f} {m['us_per_jet']:7.2f}")
lines += ["W1 / KS: Wasserstein-1 (GeV/c) and KS distance between generated and embedded y on the test jets; NLL: test "
          "negative log-likelihood per jet in log(GeV/c); TV: total-variation distance between response-matrix columns "
          "(with efficiency), mean over pT_pp >= 10 GeV/c, embedding row = statistical floor (two samples of an ideal model resampled from the test set in "
          "fine pT_pp bins; also for W1 and KS); PITks: max deviation of the PIT distribution from uniform; cov68/cov95: fraction of jets inside the central "
          "68 / 95% interval"]
(outdir / "summary.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))

# ============================================================================= plots
import matplotlib.pyplot as plt  # noqa: E402

COLOR = {"embedding": "k", "rc": "0.55", "binned": "#56B4E9", "gauss": "#E69F00", "mdn": "#009E73", "flow": "#0072B2",
         "flow_pt": "#CC79A7", "diffusion": "#D55E00"}
NAME = {"embedding": "embedding (test)", "rc": r"random-cone $\delta p_\mathrm{T}$", "binned": "binned embedding (train)",
        "gauss": "Gaussian MLP", "mdn": "mixture density net", "flow": "normalising flow", "flow_pt": "flow, pT + event only",
        "diffusion": "diffusion model"}
SUP = (rf"$N_\mathrm{{soft}}$ = {info['n_soft'][0] if len(info['n_soft']) == 1 else '%d-%d' % tuple(info['n_soft'])}, "
       rf"$\langle\rho\rangle$ = {info['rho_mean']:.0f} GeV/c, test jets")
YLAB = r"$y = p_\mathrm{T}^\mathrm{PbPb} - p_\mathrm{T}^\mathrm{pp}$ (GeV/c)"
PTLAB = r"$p_\mathrm{T}^\mathrm{pp}$ (GeV/c)"
ptc = 0.5 * (PT_BINS[1:] + PT_BINS[:-1])


def save(fig, name):
    fig.suptitle(SUP, fontsize=10)
    fig.tight_layout()
    fig.savefig(outdir / f"{name}.pdf")
    config.save_figure(fig, args, name)


# 1. y distributions in pT_pp bins
nb = len(PT_BINS) - 1
fig, axs = plt.subplots(2, (nb + 1) // 2, figsize=(4 * ((nb + 1) // 2), 7))
edges = np.arange(-40, 60.5, 1.5)
for i, ax in enumerate(axs.flat):
    if i >= nb:
        ax.axis("off")
        continue
    a, b = PT_BINS[i], PT_BINS[i + 1]
    s = (pt_te >= a) & (pt_te < b)
    ax.hist(y_te[s], edges, density=True, histtype="stepfilled", color="0.85", label=NAME["embedding"])
    for name in MODELS:
        ax.hist(gen[name][s], edges, density=True, histtype="step", color=COLOR[name], lw=1.3, label=NAME[name])
    ax.set_yscale("log")
    ax.set_title(rf"{a:.0f} $\leq p_\mathrm{{T}}^\mathrm{{pp}}$ < {b:.0f} GeV/c, {s.sum()} jets", fontsize=9)
    ax.set_xlabel(YLAB, fontsize=8)
axs.flat[0].legend(fontsize=7, frameon=False)
save(fig, "y_in_pt_bins")

# 2. moments and distances against pT_pp
fig, axs = plt.subplots(2, 3, figsize=(15, 8))
panels = [("median", "median of y (GeV/c)"), ("width", r"$(q_{84}-q_{16})/2$ of y (GeV/c)"),
          ("q025", r"$q_{2.5}$ of y (GeV/c)"), ("q975", r"$q_{97.5}$ of y (GeV/c)")]
for ax, (k, lab) in zip(axs.flat[:4], panels):
    ax.plot(ptc, [v[k] for v in metrics["embedding"]["vs_pt"]], "k-o", lw=2, label=NAME["embedding"])
    for name in MODELS:
        ax.plot(ptc, [v[k] for v in metrics[name]["vs_pt"]], "--o", ms=3, color=COLOR[name], label=NAME[name])
    ax.set_ylabel(lab)
for name in MODELS:
    axs.flat[4].plot(ptc, metrics[name]["w1_vs_pt"], "-o", ms=3, color=COLOR[name], label=NAME[name])
    axs.flat[5].plot(ptc, metrics[name]["tv_vs_pt"], "-o", ms=3, color=COLOR[name], label=NAME[name])
axs.flat[5].plot(ptc, tv_floor, "k:", label="statistical floor")
axs.flat[4].plot(ptc, metrics["embedding"]["w1_floor_vs_pt"], "k:", label="statistical floor")
axs.flat[4].set_ylabel("Wasserstein-1 distance to embedding (GeV/c)")
axs.flat[5].set_ylabel("total variation, response-matrix column")
for ax in axs.flat:
    ax.set_xlabel(PTLAB)
    ax.set_xscale("log")
    ax.grid(alpha=0.3)
axs.flat[0].legend(fontsize=7, frameon=False)
axs.flat[5].legend(fontsize=7, frameon=False)
save(fig, "moments_vs_pt")

# 3. response matrices
show = ["embedding"] + MODELS
fig, axs = plt.subplots(2, (len(show) + 1) // 2, figsize=(4.2 * ((len(show) + 1) // 2), 8), sharex=True, sharey=True)
mc = 0.5 * (MEAS[1:] + MEAS[:-1])
for ax, name in zip(axs.flat, show):
    M = R[name][1:]
    im = ax.pcolormesh(PT_BINS, MEAS, np.where(M > 0, M, np.nan), norm=plt.matplotlib.colors.LogNorm(1e-4, 1),
                       cmap="viridis", shading="flat")
    ax.plot([5, 200], [5, 200], "w-", lw=0.6)
    ax.set_xscale("log")
    ax.set_title(NAME[name], fontsize=9)
    ax.set_xlabel(PTLAB)
    ax.set_ylabel(r"$p_\mathrm{T}^\mathrm{PbPb}$ (GeV/c)")
for ax in list(axs.flat)[len(show):]:
    ax.axis("off")
fig.colorbar(im, ax=axs, shrink=0.6, label=r"P($p_\mathrm{T}^\mathrm{PbPb}$ bin | $p_\mathrm{T}^\mathrm{pp}$ bin)")
fig.suptitle(SUP, fontsize=10)
fig.savefig(outdir / "response_matrices.pdf")
config.save_figure(fig, args, "response_matrices")

# 4. response-matrix columns
fig, axs = plt.subplots(1, 4, figsize=(17, 4.2))
for ax, i in zip(axs, [1, 2, 4, 6] if nb > 6 else range(min(4, nb))):
    ax.step(mc, R["embedding"][1:, i], where="mid", color="k", lw=2, label=NAME["embedding"])
    for name in MODELS:
        ax.step(mc, R[name][1:, i], where="mid", color=COLOR[name], lw=1.2, label=NAME[name])
    ax.set_yscale("log")
    ax.set_xlim(-20, min(200, PT_BINS[i + 1] + 60))
    ax.set_title(rf"{PT_BINS[i]:.0f} $\leq p_\mathrm{{T}}^\mathrm{{pp}}$ < {PT_BINS[i + 1]:.0f} GeV/c, "
                 f"miss {R['embedding'][0, i]:.3f}", fontsize=9)
    ax.set_xlabel(r"$p_\mathrm{T}^\mathrm{PbPb}$ (GeV/c)")
axs[0].set_ylabel("fraction of pp jets per 5 GeV/c")
axs[0].legend(fontsize=7, frameon=False)
save(fig, "response_columns")

# 5. PIT
fig, axs = plt.subplots(1, len(MODELS), figsize=(2.9 * len(MODELS), 3.2), sharey=True)
for ax, name in zip(np.atleast_1d(axs), MODELS):
    ax.hist(pit[name], np.linspace(0, 1, 21), density=True, color=COLOR[name], alpha=0.8)
    ax.axhline(1, color="k", lw=0.8)
    ax.set_title(f"{NAME[name]}\nKS {metrics[name]['pit_ks']:.3f}, cov68 {metrics[name]['cover68']:.2f}", fontsize=8)
    ax.set_xlabel("PIT = F(y_true | x)")
np.atleast_1d(axs)[0].set_ylabel("density (1 if calibrated)")
save(fig, "pit")

# 6. dependence on jet and event features, 20 <= pT_pp < 60 GeV/c
window = (pt_te >= 20) & (pt_te < 60)
FEAT_PLOTS = [("z_lead_pp", "leading-particle fraction $z_\\mathrm{lead}$"), ("n_const_pp", "pp-jet multiplicity"),
              ("girth_pp", "pp-jet girth"), ("rho_bkg", r"$\rho$ of the background event (GeV/c)")]
fig, axs = plt.subplots(2, 4, figsize=(18, 8))
for j, (feat, lab) in enumerate(FEAT_PLOTS):
    v = d[feat][te_m]
    qe = np.unique(np.quantile(v[window], np.linspace(0, 1, 9)))
    c = 0.5 * (qe[1:] + qe[:-1])
    for k, (q, qlab) in enumerate([("median", "median of y"), ("width", "$(q_{84}-q_{16})/2$ of y")]):
        ax = axs[k, j]
        f = np.median if q == "median" else width
        series = [("embedding", y_te)] + [(n, gen[n]) for n in MODELS]
        for name, arr in series:
            vals = [f(arr[window & (v >= a) & (v <= b)]) if (window & (v >= a) & (v <= b)).sum() > 30 else np.nan
                    for a, b in zip(qe[:-1], qe[1:])]
            ax.plot(c, vals, "-o" if name == "embedding" else "--o", ms=3, color=COLOR[name],
                    lw=2 if name == "embedding" else 1.2, label=NAME[name])
        ax.set_xlabel(lab)
        ax.set_ylabel(qlab + " (GeV/c)")
        ax.grid(alpha=0.3)
axs[0, 0].legend(fontsize=7, frameon=False)
fig.suptitle(SUP + r", $20 \leq p_\mathrm{T}^\mathrm{pp} < 60$ GeV/c", fontsize=10)
fig.tight_layout()
fig.savefig(outdir / "feature_dependence.pdf")
config.save_figure(fig, args, "feature_dependence")

# 6b. decomposition of the embedded response
fig, axs = plt.subplots(1, 2, figsize=(12, 4.3))
CC = {"bkg": ("#0072B2", r"soft pT in jet $-\,\rho_\mathrm{bkg}A$"), "rhoshift": ("#E69F00", r"$-(\rho-\rho_\mathrm{bkg})A$"),
      "hard": ("#009E73", r"hard-event pT in jet $-\,p_\mathrm{T}^\mathrm{pp}$")}
for k, key in enumerate(("median", "width")):
    axs[k].plot(ptc, [v[key] for v in metrics["embedding"]["vs_pt"]], "k-o", lw=2, label="total y (embedding)")
    for c, (col, lab) in CC.items():
        axs[k].plot(ptc, [v[key] for v in metrics["decomposition"][c]], "-o", ms=3, color=col, label=lab)
    axs[k].axhline(metrics["dpt_rc"][key], color="0.55", ls=":", label=r"random cone $\delta p_\mathrm{T}$")
    axs[k].set_xscale("log")
    axs[k].set_xlabel(PTLAB)
    axs[k].set_ylabel(("median" if key == "median" else "$(q_{84}-q_{16})/2$") + " (GeV/c)")
    axs[k].grid(alpha=0.3)
axs[0].legend(fontsize=7, frameon=False)
save(fig, "decomposition")

# 7. efficiency and folded spectrum
fig, axs = plt.subplots(1, 3, figsize=(16, 4.3))
ax = axs[0]
ax.plot(ptc, metrics["embedding"]["eff_vs_pt"], "k-o", lw=2, label=NAME["embedding"])
for lab, key, col in [("binned (train)", "binned", COLOR["binned"]), ("MLP classifier", "mlp", COLOR["flow"])]:
    ax.plot(ptc, [eff_pred[key][tbin_all == i].mean() for i in range(nb)], "--o", ms=3, color=col, label=lab)
ax.set_xscale("log")
ax.set_xlabel(PTLAB)
ax.set_ylabel("matching efficiency")
ax.legend(fontsize=8, frameon=False)
ax.grid(alpha=0.3)
axs[1].step(spec_edges[:-1], h_emb, where="post", color="k", lw=2, label=NAME["embedding"])
for name in MODELS:
    h = np.array(fold[name])
    axs[1].step(spec_edges[:-1], h, where="post", color=COLOR[name], lw=1.2, label=NAME[name])
    axs[2].plot(0.5 * (spec_edges[1:] + spec_edges[:-1]), h / np.maximum(h_emb, 1), "-", color=COLOR[name], lw=1.2)
axs[1].set_yscale("log")
axs[1].set_xlabel(r"$p_\mathrm{T}^\mathrm{PbPb}$ (GeV/c)")
axs[1].set_ylabel("pp jets per 5 GeV/c")
axs[1].legend(fontsize=7, frameon=False)
axs[2].axhline(1, color="k", lw=0.8)
axs[2].set_ylim(0.5, 1.5)
axs[2].set_xlabel(r"$p_\mathrm{T}^\mathrm{PbPb}$ (GeV/c)")
axs[2].set_ylabel("model / embedding")
axs[2].grid(alpha=0.3)
save(fig, "efficiency_spectrum")

# 7b. mixed background levels: median, width and W1 against the number of soft events
if len(n_soft) > 1:
    nsc = [0.5 * (a + b) for a, b in NS_SLICES]
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.2))
    for k, (q, lab) in enumerate([("median", "median of y (GeV/c)"), ("width", r"$(q_{84}-q_{16})/2$ of y (GeV/c)")]):
        axs[k].plot(nsc, [v[q] for v in metrics["embedding"]["vs_nsoft"]], "k-o", lw=2, label=NAME["embedding"])
        for name in MODELS:
            axs[k].plot(nsc, [v[q] for v in metrics[name]["vs_nsoft"]], "--o", ms=3, color=COLOR[name], label=NAME[name])
        axs[k].set_ylabel(lab)
    for name in MODELS:
        axs[2].plot(nsc, metrics[name]["w1_vs_nsoft"], "-o", ms=3, color=COLOR[name], label=NAME[name])
    axs[2].set_ylabel("Wasserstein-1 distance to embedding (GeV/c)")
    for ax in axs:
        ax.set_xlabel(r"number of soft events $N_\mathrm{soft}$")
        ax.grid(alpha=0.3)
    axs[0].legend(fontsize=7, frameon=False)
    save(fig, "vs_nsoft")

# 8. learning curves
keys = [k for k in histories]
fig, axs = plt.subplots(1, len(keys), figsize=(3.3 * len(keys), 3.2))
for ax, k in zip(np.atleast_1d(axs), keys):
    h = histories[k]
    ax.plot(h["train"], "--", color=COLOR.get(k, "0.3"), label="train")
    ax.plot(h["val"], "-", color=COLOR.get(k, "0.3"), label="validation")
    ax.axvline(h["best"], color="0.6", lw=0.8)
    ax.set_title(NAME.get(k, k), fontsize=9)
    ax.set_xlabel("epoch")
np.atleast_1d(axs)[0].set_ylabel("loss")
np.atleast_1d(axs)[0].legend(fontsize=7, frameon=False)
save(fig, "learning_curves")
print(f"total {time.time() - t0:.0f} s")
