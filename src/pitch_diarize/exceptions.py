"""Custom exceptions for pitch_diarize library."""


class PitchDiarizeError(Exception):
    """Base exception for pitch_diarize library."""

    pass


class AudioLoadError(PitchDiarizeError):
    """Error loading audio file."""

    pass


class NoSpeechDetectedError(PitchDiarizeError):
    """No speech segments detected in audio."""

    pass


class InsufficientDataError(PitchDiarizeError):
    """Not enough speech data for reliable diarization."""

    pass


class SingleSpeakerWarning(UserWarning):
    """Warning when only one speaker is detected."""

    pass
