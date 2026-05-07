"""
Dual-deck audio engine with real-time EQ and crossfader.
Architecture: single sounddevice OutputStream, callback mixes Deck A + B.
EQ: 3-band (low/mid/high) via scipy biquad IIR filters with stateful zi.
"""
import threading
import time
import numpy as np
import sounddevice as sd
from scipy import signal as sp_signal
from config import SAMPLE_RATE, CHANNELS, BUFFER_SIZE, EQ_LOW_FREQ, EQ_HIGH_FREQ


class EQFilter:
    """3-band EQ (low/mid/high split) with stateful IIR filters for continuous streaming."""

    def __init__(self, sr: int = SAMPLE_RATE):
        self.sr = sr
        self.low_gain = 1.0
        self.mid_gain = 1.0
        self.high_gain = 1.0

        sos_low = sp_signal.butter(4, EQ_LOW_FREQ, 'low', fs=sr, output='sos')
        sos_high = sp_signal.butter(4, EQ_HIGH_FREQ, 'high', fs=sr, output='sos')
        self._sos_low = sos_low
        self._sos_high = sos_high

        zi_low = sp_signal.sosfilt_zi(sos_low)
        zi_high = sp_signal.sosfilt_zi(sos_high)
        self._zi_low = [zi_low.copy(), zi_low.copy()]   # per channel
        self._zi_high = [zi_high.copy(), zi_high.copy()]

    def process(self, chunk: np.ndarray) -> np.ndarray:
        """chunk: (frames, 2) float32 → (frames, 2) float32"""
        out = np.zeros_like(chunk)
        for ch in range(CHANNELS):
            x = chunk[:, ch]
            low, self._zi_low[ch] = sp_signal.sosfilt(self._sos_low, x, zi=self._zi_low[ch])
            high, self._zi_high[ch] = sp_signal.sosfilt(self._sos_high, x, zi=self._zi_high[ch])
            mid = x - low - high
            out[:, ch] = (low * self.low_gain +
                          mid * self.mid_gain +
                          high * self.high_gain).astype(np.float32)
        return out

    def to_dict(self) -> dict:
        return {'low': self.low_gain, 'mid': self.mid_gain, 'high': self.high_gain}


class Deck:
    def __init__(self, name: str):
        self.name = name
        self.audio: np.ndarray | None = None   # (n_samples, 2) float32
        self.position: int = 0
        self.is_playing: bool = False
        self.volume: float = 1.0
        self.bpm: float = 0.0
        self.key: str = ''
        self.track_id: int | None = None
        self.track_info: dict = {}
        self.eq = EQFilter()
        self.bpm_stretch: float = 1.0   # ratio applied at load time (1.0 = no stretch)
        self._finished_cb = None

    def load(self, audio: np.ndarray, track_info: dict, bpm_stretch: float = 1.0):
        self.audio = audio.astype(np.float32)
        self.position = 0
        self.is_playing = False
        self.bpm = track_info.get('bpm', 0.0)
        self.key = track_info.get('key', '')
        self.track_id = track_info.get('id')
        self.track_info = track_info
        self.bpm_stretch = bpm_stretch
        self.eq = EQFilter()

    def play(self):
        self.is_playing = True

    def pause(self):
        self.is_playing = False

    def cue(self):
        self.position = 0
        self.is_playing = False

    @property
    def duration_samples(self) -> int:
        return len(self.audio) if self.audio is not None else 0

    @property
    def position_seconds(self) -> float:
        return self.position / SAMPLE_RATE

    @property
    def remaining_seconds(self) -> float:
        return (self.duration_samples - self.position) / SAMPLE_RATE

    def read(self, frames: int) -> np.ndarray:
        if self.audio is None or not self.is_playing:
            return np.zeros((frames, CHANNELS), dtype=np.float32)

        end = min(self.position + frames, self.duration_samples)
        chunk = self.audio[self.position:end].copy()
        self.position = end

        if len(chunk) < frames:
            chunk = np.pad(chunk, ((0, frames - len(chunk)), (0, 0)))
            self.is_playing = False
            if self._finished_cb:
                self._finished_cb(self.name)

        chunk = self.eq.process(chunk)
        return chunk * self.volume

    def to_dict(self) -> dict:
        return {
            'name': self.name,
            'track': self.track_info,
            'is_playing': self.is_playing,
            'position': self.position_seconds,
            'remaining': self.remaining_seconds,
            'bpm': self.bpm,
            'key': self.key,
            'volume': self.volume,
            'eq': self.eq.to_dict(),
            'bpm_stretch': self.bpm_stretch,
        }


class AutoTransition:
    """Automates crossfader 0→1 over duration seconds with EQ automation."""

    def __init__(self, engine: 'AudioEngine', duration: float = 8.0):
        self.engine = engine
        self.duration = duration
        self._thread: threading.Thread | None = None
        self.active = False

    def start(self):
        if self.active:
            return
        self.active = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        steps = int(self.duration * 20)  # 20 updates/sec
        dt = self.duration / steps

        for i in range(steps + 1):
            t = i / steps  # 0→1

            self.engine.crossfader = t

            # EQ automation: kill bass on deck A while bringing in deck B
            # Phase 1 (0→0.5): fade out deck A bass
            # Phase 2 (0.5→1): fade in deck B bass
            if t < 0.5:
                self.engine.deck_a.eq.low_gain = 1.0 - (t * 2)  # 1→0
                self.engine.deck_b.eq.low_gain = 0.0
            else:
                self.engine.deck_a.eq.low_gain = 0.0
                self.engine.deck_b.eq.low_gain = (t - 0.5) * 2  # 0→1

            time.sleep(dt)

        # Finalize: swap so B becomes new A, then notify
        self.engine.deck_a.eq.low_gain = 1.0
        self.engine.deck_b.eq.low_gain = 1.0
        self.active = False
        self.engine.swap_decks()
        if self.engine.on_transition_complete:
            threading.Thread(target=self.engine.on_transition_complete, daemon=True).start()


class AudioEngine:
    def __init__(self):
        self.deck_a = Deck('A')
        self.deck_b = Deck('B')
        self.crossfader: float = 0.0   # 0=A only, 1=B only
        self._lock = threading.Lock()
        self._stream: sd.OutputStream | None = None
        self._running = False
        self.on_deck_finished = None        # callback(deck_name: str)
        self.on_transition_complete = None  # callback() — fired after auto-transition + swap
        self._auto_transition = AutoTransition(self)

        self.deck_a._finished_cb = self._deck_finished
        self.deck_b._finished_cb = self._deck_finished

    def start(self):
        self._running = True
        self._stream = sd.OutputStream(
            samplerate=SAMPLE_RATE,
            channels=CHANNELS,
            dtype='float32',
            blocksize=BUFFER_SIZE,
            callback=self._callback,
        )
        self._stream.start()

    def stop(self):
        self._running = False
        if self._stream:
            self._stream.stop()
            self._stream.close()
            self._stream = None

    def _callback(self, outdata: np.ndarray, frames: int, t, status):
        with self._lock:
            # Equal-power crossfade
            xf = float(np.clip(self.crossfader, 0.0, 1.0))
            gain_a = np.cos(xf * np.pi / 2)
            gain_b = np.sin(xf * np.pi / 2)

            chunk_a = self.deck_a.read(frames)
            chunk_b = self.deck_b.read(frames)

            mix = gain_a * chunk_a + gain_b * chunk_b
            outdata[:] = np.clip(mix, -1.0, 1.0)

    def _deck_finished(self, deck_name: str):
        if self.on_deck_finished:
            threading.Thread(target=self.on_deck_finished, args=(deck_name,), daemon=True).start()

    def auto_transition(self, duration: float | None = None):
        if duration:
            self._auto_transition.duration = duration
        self._auto_transition.start()

    def swap_decks(self):
        """After transition: B becomes A, clear B."""
        with self._lock:
            self.deck_a.audio = self.deck_b.audio
            self.deck_a.position = self.deck_b.position
            self.deck_a.is_playing = self.deck_b.is_playing
            self.deck_a.bpm = self.deck_b.bpm
            self.deck_a.key = self.deck_b.key
            self.deck_a.track_id = self.deck_b.track_id
            self.deck_a.track_info = self.deck_b.track_info
            self.deck_a.eq = EQFilter()

            self.deck_b.audio = None
            self.deck_b.position = 0
            self.deck_b.is_playing = False
            self.deck_b.track_info = {}

            self.crossfader = 0.0

    def state(self) -> dict:
        return {
            'deck_a': self.deck_a.to_dict(),
            'deck_b': self.deck_b.to_dict(),
            'crossfader': self.crossfader,
            'transition_active': self._auto_transition.active,
        }


# Global singleton
engine = AudioEngine()
