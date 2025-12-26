"""Voice Activity Detection module."""

from pitch_diarize.vad.base import BaseVAD, SpeechSegment
from pitch_diarize.vad.energy_vad import EnergyVAD

__all__ = ["BaseVAD", "SpeechSegment", "EnergyVAD"]
