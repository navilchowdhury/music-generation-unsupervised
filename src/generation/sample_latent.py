import torch

def sample_latent(decoder, latent_size=64, seq_len=64, device="cpu"):
    with torch.no_grad():
        z = torch.randn(1, latent_size).to(device)
        out = decoder(z, seq_len=seq_len)
        return out.squeeze(0).cpu().numpy()\n