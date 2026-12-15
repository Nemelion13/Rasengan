import numpy as np
import wave
import os

SAMPLE_RATE = 44100
out_dir = os.path.join("Assets", "Sounds")
os.makedirs(out_dir, exist_ok=True)

def save_wav(filename, audio_float):
    """Normalise un signal [-1, 1] et l'enregistre en WAV 16-bit."""
    filepath = os.path.join(out_dir, filename)
    audio_float = audio_float / (np.max(np.abs(audio_float)) + 1e-8)
    audio_int16 = np.int16(audio_float * 32767)
    with wave.open(filepath, "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(audio_int16.tobytes())
    print(f"Fichier généré : {filepath} (durée {len(audio_float)/SAMPLE_RATE:.2f}s, {len(audio_float)} échantillons)")


def synth_sharingan(duration=0.9):
    """Synthétise le son cristallin et perçant de l'activation du Sharingan."""
    t = np.linspace(0, duration, int(SAMPLE_RATE * duration), endpoint=False)

    # Montée rapide en fréquence (sweep) + harmonique métallique
    freq_sweep = 450 + 1800 * (1 - np.exp(-6 * t))
    phase = 2 * np.pi * np.cumsum(freq_sweep) / SAMPLE_RATE

    tone1 = np.sin(phase)
    tone2 = 0.5 * np.sin(phase * 1.5 + 3 * np.sin(2 * np.pi * 28 * t))  # Vibration rapide

    # Enveloppe : attaque brusque, décroissance progressive
    envelope = np.exp(-3.5 * t) * (1 - np.exp(-80 * t))
    signal = (tone1 + tone2) * envelope
    save_wav("sharingan.wav", signal)


def synth_rasengan(duration=2.5):
    """Synthétise un tourbillon de chakra grave + crépitements électriques (bouclable)."""
    t = np.linspace(0, duration, int(SAMPLE_RATE * duration), endpoint=False)

    # 1. Tourbillon grave de chakra (modulation d'amplitude et de fréquence)
    lfo = np.sin(2 * np.pi * 7 * t)  # Rotation à 7 Hz
    carrier = np.sin(2 * np.pi * (110 + 18 * lfo) * t) + 0.4 * np.sin(2 * np.pi * 220 * t)
    chakra_hum = carrier * (0.7 + 0.3 * lfo)

    # 2. Souffle de vent / énergie (bruit filtré par moyenne mobile)
    noise = np.random.normal(0, 1, len(t))
    wind = np.convolve(noise, np.ones(15) / 15, mode="same")

    # 3. Impulsions aléatoires d'arcs électriques (claquements secs)
    sparks = np.zeros_like(t)
    spark_indices = np.random.choice(len(t), size=int(duration * 35), replace=False)
    for idx in spark_indices:
        burst_len = min(180, len(t) - idx)
        burst_t = np.linspace(0, 1, burst_len)
        sparks[idx:idx + burst_len] += np.random.uniform(-1, 1, burst_len) * np.exp(-12 * burst_t)

    signal = 0.55 * chakra_hum + 0.35 * wind + 0.8 * sparks
    save_wav("rasengan.wav", signal)

def synth_chidori(duration=2.5):
    """Synthétise le son du Chidori (grésillement haute tension + gazouillis aigus)."""
    num_samples = int(SAMPLE_RATE * duration)
    t = np.linspace(0, duration, num_samples, endpoint=False)

    # 1. Grésillement électrique continu (bruit passe-haut)
    raw_noise = np.random.normal(0, 1, num_samples)
    static_buzz = np.diff(raw_noise, prepend=0)
    # Modulation rapide de l'intensité du courant (tremolo à 22 Hz)
    static_buzz *= 0.6 + 0.4 * np.sin(2 * np.pi * 22 * t)

    # 2. Gazouillis haute fréquence ("mille oiseaux" électriques)
    chirps = np.zeros_like(t)
    num_chirps = int(duration * 45)  # ~45 gazouillis par seconde
    for _ in range(num_chirps):
        start_idx = np.random.randint(0, num_samples - int(0.08 * SAMPLE_RATE))
        chirp_len = np.random.randint(int(0.02 * SAMPLE_RATE), int(0.07 * SAMPLE_RATE))
        local_t = np.linspace(0, chirp_len / SAMPLE_RATE, chirp_len, endpoint=False)

        # Fréquence aiguë qui glisse rapidement (chirp)
        f_start = np.random.uniform(2800, 5800)
        f_end = f_start + np.random.uniform(-1200, 1500)
        freq_sweep = np.linspace(f_start, f_end, chirp_len)
        phase = 2 * np.pi * np.cumsum(freq_sweep) / SAMPLE_RATE

        # Enveloppe en cloche (fenêtre de Hanning) pour éviter les clics
        env = np.hanning(chirp_len)
        chirps[start_idx:start_idx + chirp_len] += np.sin(phase) * env * np.random.uniform(0.4, 1.0)

    # 3. Claquements d'arcs électriques secs
    arcs = np.zeros_like(t)
    arc_indices = np.random.choice(num_samples, size=int(duration * 30), replace=False)
    for idx in arc_indices:
        burst_len = min(140, num_samples - idx)
        burst_t = np.linspace(0, 1, burst_len)
        arcs[idx:idx + burst_len] += np.random.uniform(-1, 1, burst_len) * np.exp(-15 * burst_t)

    # Mixage des 3 couches (sans basse grave, contrairement au Rasengan)
    signal = 0.45 * static_buzz + 0.65 * chirps + 0.75 * arcs
    save_wav("chidori.wav", signal)


if __name__ == "__main__":
    synth_sharingan()
    synth_rasengan()
    synth_chidori()