import torch
import torch.nn as nn

def reinforce_step(model, optimizer, sampler_fn, reward_fn, seed_tokens, device, steps=1):
    model.train()
    rewards = []
    losses = []

    for _ in range(steps):
        generated_tokens, logprob_sum = sampler_fn(model, seed_tokens)
        reward = reward_fn(generated_tokens)
        loss = -reward * logprob_sum
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        rewards.append(float(reward))
        losses.append(float(loss.item()))

    return rewards, losses
