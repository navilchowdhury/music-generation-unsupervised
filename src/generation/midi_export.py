import pretty_midi

END_TOKEN = 273

def tokens_to_midi(token_list, tempo=120.0, steps_per_quarter=16, filename="output.mid"):
    midi = pretty_midi.PrettyMIDI(initial_tempo=tempo)
    piano = pretty_midi.Instrument(program=0)
    spstep = 60.0 / (tempo * steps_per_quarter)

    current_time = 0.0
    active_notes = {}
    i = 0

    while i < len(token_list):
        tok = token_list[i]
        if 1 <= tok <= 128:
            pitch = tok - 1
            active_notes[pitch] = current_time
        elif 129 <= tok <= 256:
            pitch = tok - 129
            if pitch in active_notes:
                start = active_notes.pop(pitch)
                end = max(current_time, start + spstep)
                note = pretty_midi.Note(velocity=80, pitch=pitch, start=start, end=end)
                piano.notes.append(note)
        elif 257 <= tok <= 272:
            current_time += (tok - 256) * spstep
        elif tok == END_TOKEN:
            break
        i += 1

    if not piano.notes:
        for pitch, start in zip([60, 64, 67], [0.0, 0.0, 0.0]):
            piano.notes.append(
                pretty_midi.Note(velocity=60, pitch=pitch, start=start, end=0.5)
            )

    midi.instruments.append(piano)
    midi.write(filename)
    return filename\n