import numpy as np
import pretty_midi

def midi_to_piano_roll(filepath, fs=8, pitch_min=21, pitch_max=108):
    try:
        midi = pretty_midi.PrettyMIDI(filepath)
        piano_roll = midi.get_piano_roll(fs=fs)
        piano_roll = piano_roll[pitch_min:pitch_max+1, :]
        piano_roll = (piano_roll > 0).astype(np.float32)
        piano_roll = piano_roll.T
        return piano_roll
    except Exception:
        return None

def slice_piano_roll(piano_roll, window=64, stride=32, max_windows=None):
    sequences = []
    total_steps = piano_roll.shape[0]

    if total_steps < window:
        return np.empty((0, window, piano_roll.shape[1]), dtype=np.float32)

    count = 0
    for start in range(0, total_steps - window + 1, stride):
        end = start + window
        seq = piano_roll[start:end]
        sequences.append(seq)

        count += 1
        if max_windows is not None and count >= max_windows:
            break

    return np.array(sequences, dtype=np.float32)\n