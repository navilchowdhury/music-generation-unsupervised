import torch

def vae_loss(xhat, x, mu, log_var, beta=0.001):
    recon_loss = torch.nn.BCELoss()(xhat, x)
    kl_loss = -0.5 * torch.mean(1 + log_var - mu.pow(2) - log_var.exp())
    total_loss = recon_loss + beta * kl_loss
    return total_loss, recon_loss, kl_loss\n