"""Audio loading utilities with multi-format support."""

from dataclasses import dataclass
from pathlib import Path
from typing import Union

import numpy as np
import soundfile as sf

from pitch_diarize.exceptions import AudioLoadError


@dataclass
class AudioData:
    """Container for loaded audio data."""

    samples: np.ndarray  # Audio samples (mono, float32, normalized)
    sample_rate: int  # Sample rate in Hz
    duration: float  # Duration in seconds
    original_path: Path  # Source file path


def load_audio(
    file_path: Union[str, Path],
    target_sr: int = 16000,
    mono: bool = True,
) -> AudioData:
    """
    Load audio file from various formats.

    Supports: WAV, MP3, FLAC, OGG, M4A, and other ffmpeg-supported formats.
    Automatically resamples to target sample rate.

    Args:
        file_path: Path to the audio file.
        target_sr: Target sample rate in Hz (default: 16000).
        mono: Convert to mono if True (default: True).

    Returns:
        AudioData containing the loaded audio samples.

    Raises:
        AudioLoadError: If the file cannot be loaded.
    """
    file_path = Path(file_path)

    if not file_path.exists():
        raise AudioLoadError(f"Audio file not found: {file_path}")

    try:
        # First try soundfile (faster, supports WAV, FLAC, OGG)
        samples, sr = _load_with_soundfile(file_path)
    except Exception:
        # Fall back to pydub for MP3 and other formats
        try:
            samples, sr = _load_with_pydub(file_path)
        except Exception as e:
            raise AudioLoadError(f"Failed to load audio file: {file_path}. Error: {e}")

    # Convert to mono if needed
    if mono and samples.ndim > 1:
        samples = np.mean(samples, axis=1)

    # Ensure float32
    samples = samples.astype(np.float32)

    # Normalize to [-1, 1]
    max_val = np.max(np.abs(samples))
    if max_val > 0:
        samples = samples / max_val

    # Resample if needed
    if sr != target_sr:
        samples = _resample(samples, sr, target_sr)
        sr = target_sr

    duration = len(samples) / sr

    return AudioData(
        samples=samples,
        sample_rate=sr,
        duration=duration,
        original_path=file_path,
    )


def _load_with_soundfile(file_path: Path) -> tuple[np.ndarray, int]:
    """Load audio using soundfile library."""
    samples, sr = sf.read(file_path, dtype="float32")
    return samples, sr


def _load_with_pydub(file_path: Path) -> tuple[np.ndarray, int]:
    """Load audio using pydub (for MP3 and other formats)."""
    from pydub import AudioSegment

    audio = AudioSegment.from_file(str(file_path))
    sr = audio.frame_rate

    # Convert to numpy array
    samples = np.array(audio.get_array_of_samples(), dtype=np.float32)

    # Normalize based on sample width
    max_val = float(2 ** (audio.sample_width * 8 - 1))
    samples = samples / max_val

    # Handle stereo
    if audio.channels == 2:
        samples = samples.reshape((-1, 2))

    return samples, sr


def _resample(samples: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Resample audio to target sample rate using scipy."""
    from scipy import signal

    if orig_sr == target_sr:
        return samples

    # Calculate resampling ratio
    num_samples = int(len(samples) * target_sr / orig_sr)

    # Use scipy's resample function
    resampled = signal.resample(samples, num_samples)

    return resampled.astype(np.float32)
