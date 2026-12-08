import torch
from torch import nn

class ConvVAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.name = "vae"
        self.encoder = build_encoder()

        self.fc_mu = nn.Linear(1024, 2)
        self.fc_logvar = nn.Linear(1024, 2)

        self.decoder = build_decoder()

    def embed(self, x):
        mu, _ = self.encode(x)
        return mu

    def encode(self, x):
        h = self.encoder(x)

        return self.fc_mu(h), self.fc_logvar(h)

    def decode(self, z):
        return self.decoder(z)

    def reparameterize(self, mu, logvar):
        sigma = torch.exp(logvar / 2)
        epsilon = torch.randn_like(sigma)
        return mu + sigma * epsilon
    
    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        x_hat = self.decode(z)
        return x_hat, mu, logvar

class ConvAutoEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.name = "autoencoder"
        self.encoder = build_encoder()

        self.fc_z = nn.Linear(1024, 2)
        
        self.decoder = build_decoder()
    
    def embed(self, x):
        return self.encode(x)

    def encode(self, x):
        h = self.encoder(x)

        return self.fc_z(h)
    
    def decode(self, z):
        return self.decoder(z)
    
    def forward(self, x):
        z = self.encode(x)
        return self.decode(z), z
    


def build_encoder():
    return nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(in_channels=64, out_channels=128, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(in_channels=128, out_channels=256, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Flatten()
        )

def build_decoder():
    return nn.Sequential(
            nn.Linear(2, 1024),
            nn.ReLU(),
            nn.Unflatten(1, (256, 2, 2)),
            nn.ConvTranspose2d(in_channels=256, out_channels=128, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(in_channels=128, out_channels=64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(in_channels=64, out_channels=32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(in_channels=32, out_channels=1, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid()
        )
