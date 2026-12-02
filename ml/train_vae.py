"""Two-stage model: VAE regressor of PbPbtruth, then an MLP on the VAE latent means.

Inputs : pt_jet, pt_leading, pt_soft_sum, pt_soft_sum_R06 (see CODE_REVIEW.md, C3)
Target : PbPbtruth
Outputs: <outdir>/vae_model.pth, vae_training_history.csv, stage2_training_history.csv, PNGs

Usage:
  python ml/train_vae.py --input ml_dataset20.root [--max-entries 50000] [--epochs 1000]
"""
import config
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from scipy.stats import norm
from sklearn.preprocessing import StandardScaler
import numpy as np
import matplotlib.pyplot as plt

parser = config.make_parser(__doc__.splitlines()[0], default_input="ml_dataset.root")
parser.add_argument("--epochs", type=int, default=1000, help="full-batch epochs, VAE")
parser.add_argument("--stage2-epochs", type=int, default=1000, help="full-batch epochs, MLP on latent")
args = parser.parse_args()
outdir = config.prepare_outdir(args)
torch.manual_seed(args.seed)

data = config.load_tree(args, ["pt_jet", "pt_leading", "pt_soft_sum", "pt_soft_sum_R06", "ppTruth", "PbPbtruth"])
from models import SimpleMLP
#Defining the input and otput variables for the MLP model. I will use pt_jet, pt_leading, and avg_sums as input features and PbPbtruth as the target variable.
X=np.column_stack([
    data["pt_jet"],
    data["pt_leading"],
    data["pt_soft_sum"],
    data["pt_soft_sum_R06"]
])
y = data["PbPbtruth"]
pp_truth=data["ppTruth"]

X_train, X_temp, y_train,y_temp,pp_train,pp_temp= train_test_split(
    X,
    y,
    pp_truth,
    test_size=0.20,
    random_state=args.seed
)
X_val, X_test, y_val, y_test,pp_val,pp_truth_test =train_test_split(    
    X_temp,
    y_temp,
    pp_temp,
    test_size=0.25,
    random_state=args.seed
)
scalar = StandardScaler()
X_train = scalar.fit_transform(X_train)
X_test = scalar.transform(X_test)
X_val= scalar.transform(X_val)


X_train =torch.tensor(X_train, dtype=torch.float32)
X_val=torch.tensor(X_val, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.float32).reshape(-1,1)
y_val = torch.tensor(y_val,dtype=torch.float32).reshape(-1,1)
y_test = torch.tensor(y_test, dtype=torch.float32).reshape(-1,1)


######### MODEL "2" VAE
from models import VAE, Encoder, Decoder, loss_function
device= torch.device("cuda" if torch.cuda.is_available() else "cpu")
X_train = X_train.to(device)
X_val = X_val.to(device)
X_test = X_test.to(device)
y_train = y_train.to(device)
y_val = y_val.to(device)
y_test = y_test.to(device)

epochs = args.epochs
learning_rate= 0.01
model = VAE().to(device)
optimizer= torch.optim.Adam(model.parameters(), lr=learning_rate)
train_losses = []
val_losses= []

for epoch in range(epochs):
    model.train()
    total_loss=0
    optimizer.zero_grad()
    reconstructed, mu, logvar = model(X_train)
    loss = loss_function(reconstructed, y_train, mu, logvar)
    loss.backward()
    optimizer.step()
    total_loss += loss.item()
    avg_loss = total_loss/len(y_train)
    train_losses.append(avg_loss)
    if (epoch + 1) % 100 == 0:
        print(f"VAE epoch {epoch+1}, loss per sample {avg_loss:.4f}")

    model.eval()
    with torch.no_grad():
        reconstructed_val, mu_val, logvar_val = model(X_val)
        val_loss = loss_function(
            reconstructed_val, y_val, mu_val, logvar_val
        )
        val_losses.append(val_loss.item() / len(y_val))


torch.save(model.state_dict(), outdir / "vae_model.pth")


import pandas as pd

# Create training history table
training_history = pd.DataFrame({
    "Epoch": range(1, epochs + 1),
    "Training_Loss": train_losses,
    "Validation_Loss": val_losses
})

# Display table
print(training_history.tail().to_string(index=False))

training_history.to_csv(outdir / "vae_training_history.csv", index=False)

print("Training history saved!")

# Plot training and validation loss together
plt.figure(figsize=(9, 5))

plt.plot(range(1, epochs + 1), train_losses, label="Training Loss")
plt.plot(range(1, epochs + 1), val_losses, label="Validation Loss")

plt.title("VAE Training vs Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss per sample")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(outdir / "vae_loss.png", dpi=150)
if args.show:
    plt.show()
plt.close()

##### eval 1 ####
# Evaluate VAE on test data
model.eval()

with torch.no_grad():
    reconstructed_test, mu_test, logvar_test = model(X_test)

# Calculate test reconstruction loss
test_loss = loss_function(
    reconstructed_test,
    y_test,
    mu_test,
    logvar_test
)

test_loss = test_loss.item() / len(X_test)

print(f"Test Reconstruction Loss: {test_loss:.6f}")

######### Eval 2 ####
model.eval()
with torch.no_grad():
    z = torch.randn(16, 8).to(device)
    generated = model.decoder(z).cpu()
print("generated smaples shape:", generated.shape)

z1 = torch.randn(1,8)
z2 = torch.randn(1,8)
def interpolate(z_start, z_end, steps=10):
    vectors = torch.stack([
        z_start * (1-t)+ z_end*t
        for t in torch.linspace(0,1,steps)
    ])
    return vectors
z_interpolated = interpolate(z1,z2)
print(z_interpolated.shape)

model.eval()

with torch.no_grad():
    z_interpolated = z_interpolated.squeeze(1).to(device)

    interpolated_samples = model.decoder(z_interpolated)

interpolated_samples = interpolated_samples.cpu().numpy()

print("Interpolated samples shape:", interpolated_samples.shape)

plt.figure(figsize=(9, 5))

# The decoder output feeds outputlayer; it is trained only through the PbPbtruth loss,
# so its components are not reconstructed input features.
for k in range(interpolated_samples.shape[1]):
    plt.plot(interpolated_samples[:, k], marker='o', label=f'decoder output {k}')

plt.xlabel("Interpolation step")
plt.ylabel("Decoder output")
plt.title("VAE Latent Space Interpolation")
plt.xticks(range(10))
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(outdir / "vae_latent_interpolation.png", dpi=150)
if args.show:
    plt.show()
plt.close()

####### STAGE 2 VAE #########

model.eval()
with torch.no_grad():
    mu_train, logvar_train = model.encoder(X_train)
print("training latent representation:", mu_train.shape)

with torch.no_grad():
    mu_val, logvar_val = model.encoder(X_val)
print("training latent representation:", mu_val.shape)

with torch.no_grad():
    mu_test, logvar_test = model.encoder(X_test)
print("training latent representation:", mu_test.shape)

regression_model = SimpleMLP().to(device)
criterion = nn.MSELoss()
optimizer_reg = torch.optim.Adam(regression_model.parameters(),lr=0.01)
train_losses = []
val_losses = []
num_epochs = args.stage2_epochs
for epoch in range(num_epochs):
    regression_model.train()
    predictions = regression_model(mu_train)
    loss = criterion(predictions, y_train)
    optimizer_reg.zero_grad()
    loss.backward()
    optimizer_reg.step()
    train_losses.append(loss.item())

    #validation
    regression_model.eval()
    with torch.no_grad():
        val_predictions = regression_model(mu_val)
        val_loss = criterion(val_predictions, y_val)
    val_losses.append(val_loss.item())

    if (epoch + 1) % 100 == 0:
        print(
            f"Epoch [{epoch+1}/{num_epochs}], "
            f"Train Loss: {loss.item():.4f}, "
            f"Validation Loss: {val_loss.item():.4f}"
        )

import pandas as pd

# Create training history table
training_history2 = pd.DataFrame({
    "Epoch": range(1, num_epochs + 1),
    "Training_Loss": train_losses,
    "Validation_Loss": val_losses
})

# Display table
print(training_history2.tail().to_string(index=False))

training_history2.to_csv(outdir / "stage2_training_history.csv", index=False)

print("Training history2 saved!")



plt.figure(figsize=(9, 5))

plt.plot(range(1, num_epochs + 1), train_losses, label="Training Loss")
plt.plot(range(1, num_epochs + 1), val_losses, label="Validation Loss")

plt.title("MLP Training vs Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss per sample")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(outdir / "stage2_mlp_loss.png", dpi=150)
if args.show:
    plt.show()
plt.close()

#evaluation 
regression_model.eval()
with torch.no_grad():
    test_predictions = regression_model(mu_test)

# Calculate test metrics
test_loss = criterion(test_predictions, y_test)

test_mse = test_loss.item()
test_rmse = np.sqrt(test_mse)

test_mae = torch.mean(
    torch.abs(test_predictions - y_test)
).item()

print(f"Test MSE:  {test_mse:.4f}")
print(f"Test RMSE: {test_rmse:.4f} GeV")
print(f"Test MAE:  {test_mae:.4f} GeV")

#check 2D results
test_residuals = (y_test-test_predictions).cpu().numpy().flatten() 

# Baseline residuals
baseline_residuals = y_test.cpu().numpy().flatten() - pp_truth_test

# VAE + MLP model residuals
model_residuals = (
    y_test.cpu().numpy().flatten()
    - test_predictions.cpu().numpy().flatten()
)

# BASELINE RESIDUAL

pt_min, pt_max = 50, 110

mask_baseline = (
    (pp_truth_test >= pt_min) &
    (pp_truth_test <= pt_max)
)

baseline_residual_selected = baseline_residuals[mask_baseline]

# Remove invalid values
baseline_residual_selected = baseline_residual_selected[
    np.isfinite(baseline_residual_selected)
]
print("Selected baseline events:", len(baseline_residual_selected))

# ============================================================
# BASELINE RESIDUAL: 2D HISTOGRAM
# ============================================================

import matplotlib.colors as colors

baseline_residuals = (
    y_test.cpu().numpy().flatten() - pp_truth_test
)

fig, ax = plt.subplots(figsize=(8, 7))

counts, xedges, yedges, im = ax.hist2d(
    pp_truth_test,
    baseline_residuals,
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
plt.savefig(outdir / "baseline_residual_2d.png", dpi=150)
if args.show:
    plt.show()
plt.close()


# FIGURE 2: ML RESIDUAL 

# Compare actual PbPb truth with neural network predictions
model_residual = (
    y_test.cpu().numpy().flatten()
    - test_predictions.cpu().numpy().flatten()
)

fig, ax = plt.subplots(figsize=(8, 7))

counts, xedges, yedges, im = ax.hist2d(
    pp_truth_test,
    model_residual,
    bins=50,
    range=[[0, 500], [-150, 250]],
    cmap="plasma",
    norm=colors.LogNorm(vmin=1)
)

ax.axhline(0, color="red", linestyle="--", alpha=0.7)

ax.set_xlabel(r"PPTruth [GeV]")
ax.set_ylabel(r"$p_T^{\mathrm{PbPbtruth}} - p_T^{\mathrm{VAE+MLP}}$ [GeV]")
ax.set_title("VAE + MLP residuals")

cbar = fig.colorbar(im, ax=ax)
cbar.set_label("Number of jets per bin")

plt.tight_layout()
plt.savefig(outdir / "vae_mlp_residual_2d.png", dpi=150)
if args.show:
    plt.show()
plt.close()


pt_min, pt_max = 50, 110

mask_mlp = (
    (pp_truth_test >= pt_min) &
    (pp_truth_test <= pt_max)
)

mlp_residual_selected = model_residual[mask_mlp]

mlp_residual_selected = mlp_residual_selected[
    np.isfinite(mlp_residual_selected)
]

print("Selected MLP events:", len(mlp_residual_selected))

# ============================================================
# FIT GAUSSIAN TO THE PEAK
# ============================================================

fit_min = -5
fit_max = 5

mlp_peak = mlp_residual_selected[
    (mlp_residual_selected >= fit_min) &
    (mlp_residual_selected <= fit_max)
]

mu_mlp, sigma_mlp = norm.fit(mlp_peak)

print(
    f"VAE + MLP: mean = {mu_mlp:.2f} GeV, "
    f"width = {sigma_mlp:.2f} GeV"
)

x = np.linspace(-15, 15, 1000)
bins = np.linspace(-15, 15, 61)

plt.figure(figsize=(8, 6))

# Residual histogram: mild red background
plt.hist(
    mlp_residual_selected,
    bins=bins,
    density=True,
    histtype="stepfilled",
    color="red",
    alpha=0.15,
    edgecolor="red",
    linewidth=1.5,
    label="VAE + MLP residuals"
)

# Gaussian fit
gaussian = norm.pdf(x, mu_mlp, sigma_mlp)

plt.plot(
    x,
    gaussian,
    color="red",
    linestyle="--",
    linewidth=2,
    label=fr"Gaussian: $\mu={mu_mlp:.1f}$, "
          fr"$\sigma={sigma_mlp:.1f}$ GeV"
)

# Blue shading under the central Gaussian peak
plt.fill_between(
    x,
    gaussian,
    where=(x >= fit_min) & (x <= fit_max),
    color="blue",
    alpha=0.18,
    label="Gaussian central peak"
)

plt.ylim(0, 1.0)

plt.axvline(0, color="black", linestyle=":", alpha=0.8)

plt.xlabel(r"Residual $\delta p_T$ [GeV]")
plt.ylabel(r"Probability density [GeV$^{-1}$]")

plt.title(
    fr"Residuals for ${pt_min} \leq p_T^{{\mathrm{{PPTruth}}}} "
    fr"\leq {pt_max}$ GeV"
)

plt.legend(frameon=False, fontsize=9)
plt.tight_layout()
plt.savefig(outdir / "vae_mlp_residual_fit.png", dpi=150)
if args.show:
    plt.show()
plt.close()
