"""Configuration dataclasses for diarization pipeline."""

from dataclasses import dataclass, field
from typing import Literal


@dataclass
class VADConfig:
    """Voice Activity Detection configuration."""

    backend: Literal["energy"] = "energy"
    frame_duration_ms: int = 30
    min_speech_duration_ms: int = 250
    min_silence_duration_ms: int = 300
    padding_ms: int = 100
    energy_threshold: float = 0.02


@dataclass
class PitchConfig:
    """Pitch extraction configuration."""

    fmin: float = 50.0  # Minimum F0 in Hz (covers deep male voices)
    fmax: float = 500.0  # Maximum F0 in Hz (covers high female voices)
    frame_length: int = 2048  # Frame length in samples
    hop_length: int = 512  # Hop length in samples


@dataclass
class ClusteringConfig:
    """Speaker clustering configuration."""

    n_speakers: int = 2
    n_init: int = 10  # Number of K-means initializations
    random_state: int = 42


@dataclass
class DiarizationConfig:
    """Main diarization configuration."""

    target_sample_rate: int = 16000
    preprocess: bool = True
    high_pass_freq: float = 80.0
    vad: VADConfig = field(default_factory=VADConfig)
    pitch: PitchConfig = field(default_factory=PitchConfig)
    clustering: ClusteringConfig = field(default_factory=ClusteringConfig)

    @classmethod
    def default(cls) -> "DiarizationConfig":
        """Create default configuration."""
        return cls()

    @classmethod
    def for_male_voices(cls) -> "DiarizationConfig":
        """Configuration optimized for male voices."""
        return cls(
            pitch=PitchConfig(
                fmin=40.0,
                fmax=300.0,
            )
        )

    @classmethod
    def for_female_voices(cls) -> "DiarizationConfig":
        """Configuration optimized for female voices."""
        return cls(
            pitch=PitchConfig(
                fmin=100.0,
                fmax=500.0,
            )
        )
