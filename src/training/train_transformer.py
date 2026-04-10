import math
import torch
import torch.nn as nn

def train_one_epoch(model, loader, optimizer, scheduler, device, vocab_size=274, pad_token=0):
    criterion = nn.CrossEntropyLoss(ignore_index=pad_token)
    model.train()
    epoch_loss = 0.0

    for (xb, yb) in loader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        logits = model(xb)
        logits = logits.reshape(-1, vocab_size)
        yb = yb.reshape(-1)
        loss = criterion(logits, yb)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        epoch_loss += loss.item()

    scheduler.step()
    avg_loss = epoch_loss / len(loader)
    perplexity = math.exp(min(avg_loss, 20))
    return avg_loss, perplexity\n