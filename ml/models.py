######First MODEL
import torch
import torch.nn as nn
class SimpleMLP(nn.Module):
    def __init__(self):
        super().__init__()

        self.fc1 = nn.Linear(8,8)
        self.fc2 = nn.Linear(8,1)

    def forward (self, x):
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        return x    
####################### VAEs ########################

import torch.optim as optim
class Encoder(nn.Module):
    def __init__(self, input_dim=4,hidden_dim=8,latent_dim=8):
        super(Encoder,self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)

    def forward(self, x):
        h= torch.relu(self.fc1(x))
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu,logvar


class Decoder(nn.Module):
    def __init__(self, latent_dim=8,hidden_dim=8, output_dim=4):
        super(Decoder, self).__init__()
        self.fc1 = nn.Linear(latent_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, z):
        h= torch.relu(self.fc1(z))
        reconstructed = self.fc2(h)
        return reconstructed


class VAE(nn.Module):
    def __init__(self, input_dim=4, hidden_dim=8, latent_dim=8):
        super(VAE, self).__init__()
        self.encoder = Encoder(input_dim, hidden_dim, latent_dim)
        self.decoder = Decoder(latent_dim, hidden_dim, input_dim)
        self.outputlayer = nn.Linear(input_dim, 1)
    def reparameterize(self, mu, logvar):   
        std = torch.exp(0.5*logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def forward(self, x):
        mu,logvar= self.encoder(x)
        z = self.reparameterize(mu, logvar)
        decoded = self.decoder(z) #the output from the decoder
        reconstructed = self.outputlayer(decoded)
        
        return reconstructed, mu, logvar
    
def loss_function(recon_x, x, mu, logvar):

    reconstruction_loss = nn.MSELoss(reduction="sum")(recon_x, x)
    KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())  
    total_loss = (reconstruction_loss + KLD)
    return total_loss




##############  Third Model CNNs ###############

#import torch.nn.functional as F

#class CNN(nn.Module):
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
    
