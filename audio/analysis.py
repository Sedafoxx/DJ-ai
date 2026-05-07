"""Offline audio analysis: BPM, key, energy. Runs at library scan time, not real-time."""
import numpy as np
import librosa
from pydub import AudioSegment


KEYS = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
# Camelot wheel mapping for harmonic mixing
CAMELOT = {
    'C': '8B', 'C#': '3B', 'D': '10B', 'D#': '5B', 'E': '12B', 'F': '7B',
    'F#': '2B', 'G': '9B', 'G#': '4B', 'A': '11B', 'A#': '6B', 'B': '1B',
    'Cm': '5A', 'C#m': '12A', 'Dm': '7A', 'D#m': '2A', 'Em': '9A', 'Fm': '4A',
    'F#m': '11A', 'Gm': '6A', 'G#m': '1A', 'Am': '8A', 'A#m': '3A', 'Bm': '10A',
}


def load_for_playback(path: str, target_sr: int = 44100) -> np.ndarray:
    """Decode MP3 → float32 numpy (n_samples, 2). Stereo."""
    audio = AudioSegment.from_file(path)
    audio = audio.set_frame_rate(target_sr).set_channels(2)
    samples = np.array(audio.get_array_of_samples(), dtype=np.float32)
    samples = samples.reshape(-1, 2) / 32768.0
    return samples


def detect_bpm(path: str) -> float:
    y, sr = librosa.load(path, mono=True, duration=90)
    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
    return round(float(np.atleast_1d(tempo)[0]), 1)


def detect_key(path: str) -> str:
    y, sr = librosa.load(path, mono=True, duration=90)
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
    mean_chroma = np.mean(chroma, axis=1)

    # Simple major/minor detection via profile correlation
    major_profile = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
    minor_profile = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])

    major_scores = [np.corrcoef(np.roll(major_profile, i), mean_chroma)[0, 1] for i in range(12)]
    minor_scores = [np.corrcoef(np.roll(minor_profile, i), mean_chroma)[0, 1] for i in range(12)]

    best_major = max(range(12), key=lambda i: major_scores[i])
    best_minor = max(range(12), key=lambda i: minor_scores[i])

    if major_scores[best_major] >= minor_scores[best_minor]:
        return KEYS[best_major]
    else:
        return KEYS[best_minor] + 'm'


def detect_energy(path: str) -> float:
    """RMS energy normalized 0-1."""
    y, _ = librosa.load(path, mono=True, duration=90)
    rms = np.sqrt(np.mean(y ** 2))
    return float(np.clip(rms * 10, 0, 1))


def time_stretch_to_bpm(audio: np.ndarray, source_bpm: float, target_bpm: float) -> np.ndarray:
    """Stretch audio so source_bpm matches target_bpm. Max ±15% adjustment."""
    if source_bpm <= 0 or target_bpm <= 0:
        return audio
    rate = source_bpm / target_bpm
    if abs(rate - 1.0) < 0.01:
        return audio
    rate = float(np.clip(rate, 0.85, 1.15))
    L = librosa.effects.time_stretch(audio[:, 0], rate=rate)
    R = librosa.effects.time_stretch(audio[:, 1], rate=rate)
    n = min(len(L), len(R))
    return np.stack([L[:n], R[:n]], axis=1).astype(np.float32)


def are_harmonically_compatible(key_a: str, key_b: str) -> bool:
    """Keys match on Camelot wheel (same number, adjacent letter or +/-1)."""
    ca = CAMELOT.get(key_a, '')
    cb = CAMELOT.get(key_b, '')
    if not ca or not cb:
        return True  # unknown, don't penalize
    num_a, mode_a = int(ca[:-1]), ca[-1]
    num_b, mode_b = int(cb[:-1]), cb[-1]
    if mode_a == mode_b:
        return abs(num_a - num_b) <= 1 or {num_a, num_b} == {1, 12}
    return num_a == num_b  # relative major/minor
