######First MODEL
import torch
import torch.nn as nn
class SimpleMLP(nn.Module):
    def __init__(self):
        super().__init__()

        self.fc1 = nn.Linear(3,8)
        self.fc2 = nn.Linear(8,1)

    def forward (self, x):
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        return x    
    ############SECOND MODEL VAEs
class AE(nn.Module):
    def __init__(self):
        super().__init__()
        self.num_hidden = 8
        self.encoder = nn.Sequential(
            nn.Linear(3, 8),
            nn.ReLU()
        )
        self.decoder = nn.Sequential(
            nn.Linear(8, 8),
            nn.ReLU(),
            nn.Linear(8, 3)
        )
class VAE(AE):
    def __init__(self):
        super().__init__()
        self.mu = nn.Linear(self.num_hidden, self.num_hidden)
        self.log_var = nn.Linear(self.num_hidden, self.num_hidden)
        self.prediction=nn.Linear(self.num_hidden, 1)
    def reparameterize(self, mu, log_var):   
        std = torch.exp(0.5*log_var)
        eps = torch.randn_like(std)
        return mu + eps * std
    def forward(self, x):
        encoded = self.encoder(x)  # Log variance
        mu = self.mu(encoded)
        log_var = self.log_var(encoded)
        z = self.reparameterize(mu, log_var)
        decoded = self.decoder(z)
        prediction=self.prediction(z)
        return encoded,decoded, mu, log_var, prediction
    
def loss_function(recon_x, x, mu, log_var, prediction, y):

    # Reconstruction loss
    reconstruction_loss = nn.MSELoss(reduction="sum")(recon_x, x)
    prediction_loss = nn.MSELoss(reduction="sum")(prediction, y)

    # KL divergence
    KLD = -0.5 * torch.sum(
        1 + log_var - mu.pow(2) - log_var.exp()
    )
    beta = 1.0 
    lambda_pred = 1.0  
    total_loss = (
        lambda_pred * prediction_loss 
        + beta * KLD 
        + reconstruction_loss
    )
    return total_loss

    ###########Third Model CNNs

import torch.nn.functional as F

class CNN(nn.Module):
    def __init__(self, in_channels, num_outputs):
        super(CNN, self).__init__()
        #1st convolutional layer
        self.conv1 = nn.Conv1d(in_channels=in_channels, out_channels=8, kernel_size=3, padding=1)
        #Max Pooling Layer
        self.pool = nn.MaxPool1d(kernel_size=2, stride=2)
        #2nd convolutional layer
        self.conv2 = nn.Conv1d(in_channels=8, out_channels=16, kernel_size=3, padding=1)
        #Fully connected layer
        self.fc1 = nn.Linear(16 , num_outputs)
    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = self.pool(x)
        x = F.relu(self.conv2(x))
        x = x.reshape(x.shape[0], -1)  # Flatten the tensor
        x = self.fc1(x)
        return x
    