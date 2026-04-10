import math
import numpy as np
import torch
import torch.nn as nn

PAD_TOKEN = 0
END_TOKEN = 273

def compute_perplexity(model, loader, device, vocab_size=274):
    model.eval()
    total_loss = 0.0
    total_batches = 0
    criterion_eval = nn.CrossEntropyLoss(ignore_index=PAD_TOKEN)

    with torch.no_grad():
        for (xb, yb) in loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb).reshape(-1, vocab_size)
            yb_flat = yb.reshape(-1)
            loss = criterion_eval(logits, yb_flat)
            total_loss += loss.item()
            total_batches += 1

    avg = total_loss / max(total_batches, 1)
    return math.exp(min(avg, 20)), avg

def token_features(token_list):
    note_ons = [t - 1 for t in token_list if 1 <= t <= 128]
    shifts = [t - 256 for t in token_list if 257 <= t <= 272]

    total_len = len(token_list)
    unique_pitches = len(set(note_ons)) if note_ons else 0
    note_density = len(note_ons) / max(total_len, 1)
    unique_pitch_ratio = unique_pitches / max(len(note_ons), 1)
    shift_diversity = len(set(shifts)) / max(len(shifts), 1) if shifts else 0.0

    if total_len >= 3:
        grams = [tuple(token_list[i:i+3]) for i in range(total_len - 2)]
        repetition_ratio = 1.0 - (len(set(grams)) / max(len(grams), 1))
    else:
        repetition_ratio = 0.0

    ended = 1.0 if len(token_list) > 0 and token_list[-1] == END_TOKEN else 0.0

    if note_ons:
        pitch_classes = [p % 12 for p in note_ons]
        hist = np.bincount(pitch_classes, minlength=12).astype(np.float32)
        hist = hist / max(hist.sum(), 1.0)
        pitch_entropy = -np.sum(hist * np.log(hist + 1e-8)) / np.log(12)
    else:
        pitch_entropy = 0.0

    return {
        "length": float(total_len),
        "num_notes": float(len(note_ons)),
        "note_density": float(note_density),
        "unique_pitch_ratio": float(unique_pitch_ratio),
        "shift_diversity": float(shift_diversity),
        "repetition_ratio": float(repetition_ratio),
        "ended": float(ended),
        "pitch_entropy": float(pitch_entropy),
    }

def heuristic_reward(token_list):
    f = token_features(token_list)
    reward = 0.0
    reward += 1.2 * f["unique_pitch_ratio"]
    reward += 1.0 * f["shift_diversity"]
    reward += 1.0 * f["pitch_entropy"]
    reward += 0.5 * f["ended"]
    reward -= abs(f["note_density"] - 0.22) * 2.0
    reward -= 1.5 * f["repetition_ratio"]
    reward = 3.0 + reward
    reward = max(1.0, min(5.0, reward))
    return float(reward)
