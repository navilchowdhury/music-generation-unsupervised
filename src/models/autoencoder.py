import torch
import torch.nn as nn

INPUT_SIZE  = 128
LATENT_SIZE = 64
HIDDEN_SIZE = 256
NUM_LAYERS  = 2
SEQ_LEN     = 64

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(INPUT_SIZE, HIDDEN_SIZE, NUM_LAYERS,
                            batch_first=True, dropout=0.2)
        self.fc = nn.Linear(HIDDEN_SIZE, LATENT_SIZE)

    def forward(self, x):
        _, (hidden, _) = self.lstm(x)
        z = self.fc(hidden[-1])
        return z

class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(LATENT_SIZE, HIDDEN_SIZE)
        self.lstm = nn.LSTM(HIDDEN_SIZE, HIDDEN_SIZE, NUM_LAYERS,
                            batch_first=True, dropout=0.2)
        self.out = nn.Linear(HIDDEN_SIZE, INPUT_SIZE)

    def forward(self, z, seq_len=SEQ_LEN):
        x = self.fc(z).unsqueeze(1).repeat(1, seq_len, 1)
        out, _ = self.lstm(x)
        return torch.sigmoid(self.out(out))

class LSTMAutoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Encoder()
        self.decoder = Decoder()

    def forward(self, x):
        z = self.encoder(x)
        xhat = self.decoder(z)
        return xhat
