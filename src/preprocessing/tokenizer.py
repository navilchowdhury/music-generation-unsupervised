import math
import pretty_midi

VOCAB_SIZE = 274
PAD_TOKEN = 0
END_TOKEN = 273

def midi_to_tokens(filepath, steps_per_quarter=16, max_tokens=2048):
    midi = pretty_midi.PrettyMIDI(filepath)
    events = []
    tempo = 120.0
    seconds_per_step = 60.0 / (tempo * steps_per_quarter)

    notes = []
    for instrument in midi.instruments:
        if not instrument.is_drum:
            notes.extend(instrument.notes)
    notes.sort(key=lambda n: n.start)

    current_time = 0.0
    for note in notes:
        delta = note.start - current_time
        steps = max(1, int(round(delta / seconds_per_step)))
        steps = min(steps, 16)
        events.append(256 + steps)

        events.append(1 + note.pitch)

        duration_steps = max(1, int(round(note.duration / seconds_per_step)))
        duration_steps = min(duration_steps, 16)
        events.append(256 + duration_steps)

        events.append(129 + note.pitch)
        current_time = note.start

    events.append(END_TOKEN)
    return events[:max_tokens]

def tokens_to_sequences(tokens, seq_len=128):
    sequences = []
    for i in range(0, len(tokens) - seq_len, seq_len // 2):
        seq = tokens[i:i + seq_len + 1]
        if len(seq) == seq_len + 1:
            sequences.append(seq)
    return sequences\n