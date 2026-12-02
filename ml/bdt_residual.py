"""Residual-learning XGBoost: learns delta = PbPbtruth - pt_jet, compared with the cone estimate ppTruth + pt_soft_sum.

Usage: python ml/bdt_residual.py --input ml_dataset20.root [--max-entries 100000]
"""
import config
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as colors

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from xgboost import XGBRegressor
from scipy.stats import norm
parser = config.make_parser(__doc__.splitlines()[0], default_input="ml_dataset.root")
args = parser.parse_args()
outdir = config.prepare_outdir(args)

SEED = args.seed
np.random.seed(SEED)

data = config.load_tree(
    args, ["pt_jet", "pt_leading", "pt_soft_sum", "pt_soft_sum_R06", "ppTruth", "PbPbtruth"]
)

for name, values in data.items():
    print(name, values.shape)


# Inputs remain exactly the same

X = np.column_stack([
    data["pt_jet"],
    data["pt_leading"],
    data["pt_soft_sum"],
    data ["pt_soft_sum_R06"]
])

# Original truth target
y_truth = data["PbPbtruth"]

# Reference reconstructed jet momentum
pt_reco = data["pt_jet"]

# NEW: Residual learning target
y = y_truth - pt_reco

print("X shape:", X.shape)
print("Residual target shape:", y.shape)

features = ["pt_jet", "pt_leading", "pt_soft_sum", "pt_soft_sum_R06"]

target = "PbPbtruth"



X_train, X_test, y_train, y_test, ppTruth_train, ppTruth_test, pt_reco_train, pt_reco_test, truth_train, truth_test = train_test_split(
    X,
    y,
    data["ppTruth"],
    pt_reco,
    y_truth,
    test_size=0.2,
    random_state=SEED
)


# ============================================================
# 4. XGBOOST MODEL
# ============================================================

model = XGBRegressor(
    n_estimators=100,
    max_depth=7,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_alpha=1.0,
    reg_lambda=5.0,
    device="cpu",
    objective="reg:squarederror",
    random_state=SEED,
    eval_metric="rmse"
)

# Train the model to predict the correction

model.fit(X_train, y_train)

print("Residual learning training completed.")


# Predict the momentum correction

delta_pred = model.predict(X_test)

# Reconstruct the final PbPb jet momentum

y_pred = pt_reco_test + delta_pred

print("Predictions completed.")
print("Number of predictions:", len(y_pred))


# ============================================================
# 6. EVALUATE THE MODEL
# ============================================================

rmse = np.sqrt(
    mean_squared_error(truth_test, y_pred)
)

print("Residual learning Test RMSE:", rmse, "GeV")


# ============================================================
# 7. BASELINE RESIDUAL BEFORE APPLYING ML
# ============================================================

baseline_residual = truth_test - ppTruth_test

fig, ax = plt.subplots(figsize=(8, 7))

counts, xedges, yedges, im = ax.hist2d(
    ppTruth_test,
    baseline_residual,
    bins=50,
    range=[[0, 500], [-150, 250]],
    cmap="plasma",
    norm=colors.LogNorm(vmin=1)
)

ax.axhline(0, color="red", linestyle="--", alpha=0.7)

ax.set_xlabel(r"PPTruth [GeV]")
ax.set_ylabel(r"$p_T^{\mathrm{PbPbtruth}} - PPTruth$ [GeV]")
ax.set_title("Baseline residual")

cbar = fig.colorbar(im, ax=ax)
cbar.set_label("Number of jets per bin")

plt.tight_layout()
plt.savefig(outdir / "baseline_residual.png", dpi=150)
if args.show:
    plt.show()


# ============================================================
# 8. RESIDUAL AFTER APPLYING XGBOOST
# ============================================================

# IMPORTANT: Compare truth with reconstructed final prediction

ml_residual = truth_test - y_pred

fig, ax = plt.subplots(figsize=(8, 7))

counts, xedges, yedges, im = ax.hist2d(
    ppTruth_test,
    ml_residual,
    bins=50,
    range=[[0, 500], [-150, 250]],
    cmap="plasma",
    norm=colors.LogNorm(vmin=1)
)

ax.axhline(0, color="red", linestyle="--", alpha=0.7)

ax.set_xlabel(r"PPTruth [GeV]")
ax.set_ylabel(r"$p_T^{\mathrm{PbPbtruth}} - p_T^{\mathrm{XGBoost}}$ [GeV]")
ax.set_title("Residual learning XGBoost residuals")

cbar = fig.colorbar(im, ax=ax)
cbar.set_label("Number of jets per bin")

plt.tight_layout()
plt.savefig(outdir / "xgboost_residual.png", dpi=150)
if args.show:
    plt.show()


# ============================================================
# 9. BASELINE RMSE
# ============================================================

baseline_rmse = np.sqrt(
    mean_squared_error(truth_test, ppTruth_test)
)

print("Baseline RMSE:", baseline_rmse, "GeV")


# ============================================================
# 10. CONE SUBTRACTION
# ============================================================

# Keep your original cone-subtraction definition

# Evaluated on the same test sample as the BDT (column 2 of X is pt_soft_sum).
pt_cone = ppTruth_test + X_test[:, 2]

# RMSE of the cone estimate against the quantity it estimates (PbPbtruth).
# The previous version compared it with ppTruth, which gives the RMS of pt_soft_sum.
rmse_cone = np.sqrt(
    mean_squared_error(
        truth_test,
        pt_cone
    )
)

print("Cone-subtraction RMSE:", rmse_cone, "GeV")
cone_residual = truth_test - pt_cone


# ============================================================
# 11. CONE SUBTRACTION RESIDUAL PLOT
# ============================================================

fig, ax = plt.subplots(figsize=(8, 7))

counts, xedges, yedges, im = ax.hist2d(
    ppTruth_test,
    cone_residual,
    bins=50,
    range=[[0, 500], [-150, 250]],
    cmap="plasma",
    norm=colors.LogNorm(vmin=1)
)

ax.axhline(0, color="red", linestyle="--", alpha=0.7)

ax.set_xlabel(r"PPTruth [GeV]")
ax.set_ylabel(r"$p_T^{\mathrm{PbPbtruth}} - p_T^{\mathrm{Cone}}$ [GeV]")
ax.set_title("Cone-subtraction residuals")

cbar = fig.colorbar(im, ax=ax)
cbar.set_label("Number of jets per bin")

plt.tight_layout()
plt.savefig(outdir / "cone_residual.png", dpi=150)
if args.show:
    plt.show()


# ============================================================
# 12. GAUSSIAN FITS: 50-110 GeV
# ============================================================

pt_min, pt_max = 50, 110

mask_bdt = (
    (ppTruth_test >= pt_min) &
    (ppTruth_test <= pt_max)
)

bdt_residual_selected = ml_residual[mask_bdt]

mask_cone = (
    (ppTruth_test >= pt_min) &
    (ppTruth_test <= pt_max)
)

cone_residual_selected = cone_residual[mask_cone]


bdt_residual_selected = bdt_residual_selected[
    np.isfinite(bdt_residual_selected)
]

cone_residual_selected = cone_residual_selected[
    np.isfinite(cone_residual_selected)
]



# ============================================================
# 13. FIT GAUSSIANS TO THE PEAKS ONLY
# ============================================================

fit_min = -5
fit_max = 5

bdt_peak = bdt_residual_selected[
    (bdt_residual_selected >= fit_min) &
    (bdt_residual_selected <= fit_max)
]

cone_peak = cone_residual_selected[
    (cone_residual_selected >= fit_min) &
    (cone_residual_selected <= fit_max)
]

mu_bdt, sigma_bdt = norm.fit(bdt_peak)

mu_cone, sigma_cone = norm.fit(cone_peak)


print(
    f"Cone: mean = {mu_cone:.2f} GeV, "
    f"width = {sigma_cone:.2f} GeV"
)

print(
    f"Residual XGBoost: mean = {mu_bdt:.2f} GeV, "
    f"width = {sigma_bdt:.2f} GeV"
)


# ============================================================
# 14. PLOT NORMALIZED RESIDUAL HISTOGRAMS
# ============================================================

x = np.linspace(-15, 15, 1000)

bins = np.linspace(-15, 15, 61)

plt.figure(figsize=(8, 6))

plt.hist(
    cone_residual_selected,
    bins=bins,
    density=True,
    histtype="step",
    color="blue",
    linewidth=1.8,
    label="Cone subtraction"
)

plt.hist(
    bdt_residual_selected,
    bins=bins,
    density=True,
    histtype="step",
    color="red",
    linewidth=1.8,
    label="Residual XGBoost"
)


# Gaussian fit curves

plt.plot(
    x,
    norm.pdf(x, mu_cone, sigma_cone),
    color="blue",
    linestyle="--",
    label=fr"Cone Gaussian: $\mu={mu_cone:.1f}$, $\sigma={sigma_cone:.1f}$ GeV"
)

plt.plot(
    x,
    norm.pdf(x, mu_bdt, sigma_bdt),
    color="red",
    linestyle="--",
    label=fr"XGBoost Gaussian: $\mu={mu_bdt:.1f}$, $\sigma={sigma_bdt:.1f}$ GeV"
)

plt.ylim(0, 1.0)

plt.axvline(0, color="black", linestyle=":", alpha=0.8)

plt.xlabel(r"Residual $\delta p_T$ [GeV]")
plt.ylabel(r"Probability density [GeV$^{-1}$]")

plt.title(
    fr"Residuals for ${pt_min} \leq p_T^{{\mathrm{{PPTruth}}}} \leq {pt_max}$ GeV"
)

plt.legend(frameon=False, fontsize=9)

plt.tight_layout()
plt.savefig(outdir / "comparison.png", dpi=150)
if args.show:
    plt.show()


print(
    f"Cone: mean = {mu_cone:.2f} GeV, "
    f"width = {sigma_cone:.2f} GeV"
)

print(
    f"Residual XGBoost: mean = {mu_bdt:.2f} GeV, "
    f"width = {sigma_bdt:.2f} GeV"
)


# ============================================================
# 15. SAVE MODEL
# ============================================================



