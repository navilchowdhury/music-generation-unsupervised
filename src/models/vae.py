import torch
import torch.nn as nn

SEQ_LEN = 64
INPUT_SIZE = 88
LATENT_SIZE = 64
HIDDEN_SIZE = 128
NUM_LAYERS = 1

class VAEEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=INPUT_SIZE,
            hidden_size=HIDDEN_SIZE,
            num_layers=NUM_LAYERS,
            batch_first=True,
            dropout=0.0
        )
        self.fc_mu = nn.Linear(HIDDEN_SIZE, LATENT_SIZE)
        self.fc_logvar = nn.Linear(HIDDEN_SIZE, LATENT_SIZE)

    def forward(self, x):
        _, (hidden, _) = self.lstm(x)
        h = hidden[-1]
        mu = self.fc_mu(h)
        log_var = self.fc_logvar(h)
        return mu, log_var

class VAEDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(LATENT_SIZE, HIDDEN_SIZE)
        self.lstm = nn.LSTM(
            input_size=HIDDEN_SIZE,
            hidden_size=HIDDEN_SIZE,
            num_layers=NUM_LAYERS,
            batch_first=True,
            dropout=0.0
        )
        self.out = nn.Linear(HIDDEN_SIZE, INPUT_SIZE)

    def forward(self, z, seq_len=SEQ_LEN):
        x = self.fc(z).unsqueeze(1).repeat(1, seq_len, 1)
        out, _ = self.lstm(x)
        return torch.sigmoid(self.out(out))

class MusicVAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = VAEEncoder()
        self.decoder = VAEDecoder()

    def reparameterize(self, mu, log_var):
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x):
        mu, log_var = self.encoder(x)
        z = self.reparameterize(mu, log_var)
        xhat = self.decoder(z)
        return xhat, mu, log_var\n