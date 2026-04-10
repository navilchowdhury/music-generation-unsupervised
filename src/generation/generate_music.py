import torch

@torch.no_grad()
def generate_sequence(model, seed_tokens, seq_len, device, end_token, max_new_tokens=300, temperature=1.0, top_k=30):
    model.eval()
    generated = list(seed_tokens)

    for _ in range(max_new_tokens):
        context = torch.tensor([generated[-seq_len:]], dtype=torch.long).to(device)
        logits = model(context)
        logits = logits[0, -1, :] / temperature

        if top_k > 0:
            values, _ = torch.topk(logits, top_k)
            logits[logits < values[-1]] = -float("Inf")

        probs = torch.softmax(logits, dim=-1)
        next_t = torch.multinomial(probs, 1).item()
        generated.append(next_t)

        if next_t == end_token:
            break

    return generated
