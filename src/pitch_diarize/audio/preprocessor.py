"""Audio preprocessing utilities."""

import numpy as np
from scipy import signal

from pitch_diarize.audio.loader import AudioData


def preprocess_audio(
    audio: AudioData,
    high_pass_freq: float = 80.0,
    normalize_volume: bool = True,
) -> AudioData:
    """
    Apply preprocessing to improve pitch extraction quality.

    Args:
        audio: Input AudioData to preprocess.
        high_pass_freq: High-pass filter cutoff frequency in Hz (default: 80).
                       Removes low-frequency rumble and noise.
        normalize_volume: Whether to normalize audio volume (default: True).

    Returns:
        Preprocessed AudioData.
    """
    samples = audio.samples.copy()

    # Apply high-pass filter to remove low-frequency noise
    if high_pass_freq > 0:
        samples = _apply_high_pass_filter(samples, audio.sample_rate, high_pass_freq)

    # Normalize volume
    if normalize_volume:
        samples = _normalize_volume(samples)

    return AudioData(
        samples=samples,
        sample_rate=audio.sample_rate,
        duration=audio.duration,
        original_path=audio.original_path,
    )


def _apply_high_pass_filter(
    samples: np.ndarray,
    sample_rate: int,
    cutoff_freq: float,
) -> np.ndarray:
    """Apply a high-pass Butterworth filter."""
    # Design Butterworth high-pass filter
    nyquist = sample_rate / 2
    normalized_cutoff = cutoff_freq / nyquist

    # Ensure cutoff is valid
    if normalized_cutoff >= 1.0:
        return samples

    # Create filter coefficients (2nd order Butterworth)
    sos = signal.butter(2, normalized_cutoff, btype="high", output="sos")

    # Apply filter (forward-backward to avoid phase shift)
    filtered = signal.sosfiltfilt(sos, samples)

    return filtered.astype(np.float32)


def _normalize_volume(samples: np.ndarray, target_level: float = 0.9) -> np.ndarray:
    """Normalize audio to target peak level."""
    max_val = np.max(np.abs(samples))

    if max_val > 0:
        samples = samples * (target_level / max_val)

    return samples
