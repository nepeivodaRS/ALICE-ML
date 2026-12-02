"""Train the three neural-network regressors (MLP, VAE with regression head, 1D CNN).

Inputs : pt_jet, pt_leading, pt_soft_sum   (see CODE_REVIEW.md, C1: pt_jet == ppTruth)
Target : PbPbtruth (pT of the matched jet after embedding into N soft events)
Outputs: <outdir>/{mlp,vae,cnn}_loss_history.npz and <outdir>/{dnn,vae,cnn}_plot_data.npz,
         read by ml/plot_nn.py

Legacy pipeline (Baseline.py/Models.py before upstream commit 73aa5b9).

Usage:
  python ml/legacy/train_nn.py --input ml_dataset20.root [--max-entries 50000] [--epochs 1000]
"""

import numpy as np
import torch
import torch.nn as nn
from torch import optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # ml/config.py
from models_v1 import SimpleMLP, VAE, CNN, loss_function

parser = config.make_parser(__doc__.splitlines()[0], default_input="ml_dataset.root")
parser.add_argument("--epochs", type=int, default=1000, help="full-batch epochs, MLP and VAE")
parser.add_argument("--cnn-epochs", type=int, default=10)
parser.add_argument("--batch-size", type=int, default=60, help="CNN mini-batch size")
args = parser.parse_args()
outdir = config.prepare_outdir(args)
torch.manual_seed(0)

data = config.load_tree(args, ["pt_jet", "pt_leading", "pt_soft_sum", "ppTruth", "PbPbtruth"])

X = np.column_stack([data["pt_jet"], data["pt_leading"], data["pt_soft_sum"]])
y = data["PbPbtruth"]
pp_truth = data["ppTruth"]

# 80 % train, 15 % validation, 5 % test
X_train, X_temp, y_train, y_temp, pp_train, pp_temp = train_test_split(
    X, y, pp_truth, test_size=0.20, random_state=args.seed)
X_val, X_test, y_val, y_test, pp_val, pp_truth_test = train_test_split(
    X_temp, y_temp, pp_temp, test_size=0.25, random_state=args.seed)

# Scaler is fitted on the training set only
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)

X_train = torch.tensor(X_train, dtype=torch.float32)
X_val = torch.tensor(X_val, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.float32).reshape(-1, 1)
y_val = torch.tensor(y_val, dtype=torch.float32).reshape(-1, 1)
y_test = torch.tensor(y_test, dtype=torch.float32).reshape(-1, 1)


# ------------------------------------------------------------------
# Model 1: MLP, full-batch training
# ------------------------------------------------------------------
model = SimpleMLP()
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

train_loss_history, val_loss_history = [], []
for epoch in range(args.epochs):
    model.train()
    optimizer.zero_grad()
    train_loss = criterion(model(X_train), y_train)
    train_loss.backward()
    optimizer.step()
    train_loss_history.append(train_loss.item())

    model.eval()
    with torch.no_grad():
        val_loss = criterion(model(X_val), y_val)
        val_loss_history.append(val_loss.item())
    if (epoch + 1) % 100 == 0:
        print(f"MLP epoch {epoch+1}, train loss {train_loss.item():.4}, val loss {val_loss.item():.4}")

np.savez(outdir / "mlp_loss_history.npz",
         train_loss_history=train_loss_history, val_loss_history=val_loss_history)

model.eval()
with torch.no_grad():
    predictions = model(X_test)
test_loss = criterion(predictions, y_test)
print("MLP test MSE:", test_loss.item())
print("MLP test RMSE:", torch.sqrt(test_loss).item())

np.savez(outdir / "dnn_plot_data.npz",
         dnn_pred=predictions.numpy().flatten(),
         dnn_truth=y_test.numpy().flatten(),
         pp_truth_test=pp_truth_test)


# ------------------------------------------------------------------
# Model 2: VAE with a regression head on the latent space
# ------------------------------------------------------------------
vae_model = VAE()
vae_optimizer = torch.optim.Adam(vae_model.parameters(), lr=0.01)
train_loss_history, val_loss_history = [], []

for epoch in range(args.epochs):
    vae_model.train()
    vae_optimizer.zero_grad()
    encoded, decoded, mu, log_var, prediction = vae_model(X_train)
    train_loss = loss_function(decoded, X_train, mu, log_var, prediction, y_train)
    train_loss.backward()
    vae_optimizer.step()
    train_loss_history.append(train_loss.item())

    vae_model.eval()
    with torch.no_grad():
        _, decoded_val, mu_val, log_var_val, prediction_val = vae_model(X_val)
        val_loss = loss_function(decoded_val, X_val, mu_val, log_var_val, prediction_val, y_val)
        val_loss_history.append(val_loss.item())
    if (epoch + 1) % 100 == 0:
        print(f"VAE epoch {epoch+1}, train loss {train_loss.item():.4}, val loss {val_loss.item():.4}")

# Note: summed losses scale with sample size, so train and val curves differ by ~N_train/N_val.
np.savez(outdir / "vae_loss_history.npz",
         train_loss_history=train_loss_history, val_loss_history=val_loss_history)

vae_model.eval()
with torch.no_grad():
    _, decoded_test, mu_test, log_var_test, prediction_test = vae_model(X_test)
    test_loss = loss_function(decoded_test, X_test, mu_test, log_var_test, prediction_test, y_test)
    test_prediction_loss = nn.MSELoss()(prediction_test, y_test)
print("VAE test total loss:", test_loss.item())
print("VAE test prediction MSE:", test_prediction_loss.item())
print("VAE test prediction RMSE:", torch.sqrt(test_prediction_loss).item())

np.savez(outdir / "vae_plot_data.npz",
         vae_pred=prediction_test.numpy().flatten(),
         vae_truth=y_test.numpy().flatten(),
         pp_truth_test=pp_truth_test)


# ------------------------------------------------------------------
# Model 3: 1D CNN over the 3 input features
# ------------------------------------------------------------------
X_train_cnn = X_train.unsqueeze(1)
X_val_cnn = X_val.unsqueeze(1)
X_test_cnn = X_test.unsqueeze(1)

train_loader = DataLoader(TensorDataset(X_train_cnn, y_train), batch_size=args.batch_size, shuffle=True)
val_loader = DataLoader(TensorDataset(X_val_cnn, y_val), batch_size=args.batch_size, shuffle=False)
# shuffle=False keeps the order aligned with pp_truth_test
test_loader = DataLoader(TensorDataset(X_test_cnn, y_test), batch_size=args.batch_size, shuffle=False)

model = CNN(in_channels=1, num_outputs=1)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)
cnn_train_history, cnn_val_history = [], []

for epoch in range(args.cnn_epochs):
    model.train()
    train_loss = 0.0
    for X_batch, y_batch in train_loader:
        optimizer.zero_grad()
        loss = criterion(model(X_batch), y_batch)
        loss.backward()
        optimizer.step()
        train_loss += loss.item()
    train_loss /= len(train_loader)

    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for X_batch, y_batch in val_loader:
            val_loss += criterion(model(X_batch), y_batch).item()
    val_loss /= len(val_loader)

    cnn_train_history.append(train_loss)
    cnn_val_history.append(val_loss)
    print(f"CNN epoch {epoch+1}/{args.cnn_epochs}, train loss {train_loss:.4f}, val loss {val_loss:.4f}")

np.savez(outdir / "cnn_loss_history.npz",
         train_loss_history=cnn_train_history, val_loss_history=cnn_val_history)

model.eval()
pred_list, target_list = [], []
with torch.no_grad():
    for X_batch, y_batch in test_loader:
        pred_list.append(model(X_batch).numpy().flatten())
        target_list.append(y_batch.numpy().flatten())
cnn_pred = np.concatenate(pred_list)
cnn_truth = np.concatenate(target_list)
test_mse = np.mean((cnn_pred - cnn_truth) ** 2)
print("CNN test MSE:", test_mse)
print("CNN test RMSE:", np.sqrt(test_mse))

baseline_mse = np.mean((cnn_truth - y_train.mean().item()) ** 2)
print("Constant-mean baseline test MSE:", baseline_mse)

np.savez(outdir / "cnn_plot_data.npz",
         cnn_pred=cnn_pred, cnn_truth=cnn_truth, pp_truth_test=pp_truth_test)
