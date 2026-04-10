import numpy as np

def rhythm_diversity(piano_roll_np, threshold=0.5):
    binary = (piano_roll_np > threshold).astype(np.uint8)
    durations = []

    for pitch in range(binary.shape[1]):
        run = 0
        for t in range(binary.shape[0]):
            if binary[t, pitch] == 1:
                run += 1
            elif run > 0:
                durations.append(run)
                run = 0
        if run > 0:
            durations.append(run)

    if len(durations) == 0:
        return 0.0
    return len(set(durations)) / len(durations)\n