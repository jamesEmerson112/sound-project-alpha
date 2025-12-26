"""Energy-based Voice Activity Detection."""

from typing import List

import numpy as np
from scipy.ndimage import uniform_filter1d

from pitch_diarize.audio.loader import AudioData
from pitch_diarize.vad.base import BaseVAD, SpeechSegment


class EnergyVAD(BaseVAD):
    """
    Simple energy-based VAD suitable for clean recordings.

    Uses RMS energy thresholding with smoothing to detect speech regions.
    """

    def __init__(
        self,
        frame_duration_ms: int = 30,
        hop_duration_ms: int = 10,
        energy_threshold: float = 0.02,
        min_speech_duration_ms: int = 250,
        min_silence_duration_ms: int = 300,
        padding_ms: int = 100,
        smooth_frames: int = 5,
    ):
        """
        Initialize Energy VAD.

        Args:
            frame_duration_ms: Frame duration in milliseconds.
            hop_duration_ms: Hop between frames in milliseconds.
            energy_threshold: RMS energy threshold for speech detection.
            min_speech_duration_ms: Minimum speech segment duration in ms.
            min_silence_duration_ms: Minimum silence duration to split segments.
            padding_ms: Padding to add around detected segments.
            smooth_frames: Number of frames for energy smoothing.
        """
        self.frame_duration_ms = frame_duration_ms
        self.hop_duration_ms = hop_duration_ms
        self.energy_threshold = energy_threshold
        self.min_speech_duration_ms = min_speech_duration_ms
        self.min_silence_duration_ms = min_silence_duration_ms
        self.padding_ms = padding_ms
        self.smooth_frames = smooth_frames

    def detect_speech(self, audio: AudioData) -> List[SpeechSegment]:
        """
        Detect speech segments using energy thresholding.

        Args:
            audio: AudioData to analyze.

        Returns:
            List of SpeechSegment objects.
        """
        samples = audio.samples
        sr = audio.sample_rate

        # Convert durations to samples
        frame_len = int(sr * self.frame_duration_ms / 1000)
        hop_len = int(sr * self.hop_duration_ms / 1000)

        # Compute frame-wise RMS energy
        energy = self._compute_energy(samples, frame_len, hop_len)

        # Smooth energy
        if self.smooth_frames > 1:
            energy = uniform_filter1d(energy, size=self.smooth_frames)

        # Threshold to get binary speech/non-speech
        speech_mask = energy > self.energy_threshold

        # Convert mask to segments
        segments = self._mask_to_segments(
            speech_mask, hop_len, sr, audio.duration
        )

        # Merge nearby segments
        segments = self._merge_segments(segments, sr)

        # Remove short segments
        segments = self._filter_short_segments(segments)

        # Add padding
        segments = self._add_padding(segments, audio.duration)

        return segments

    def _compute_energy(
        self, samples: np.ndarray, frame_len: int, hop_len: int
    ) -> np.ndarray:
        """Compute RMS energy per frame."""
        n_frames = max(1, 1 + (len(samples) - frame_len) // hop_len)
        energy = np.zeros(n_frames)

        for i in range(n_frames):
            start = i * hop_len
            end = start + frame_len
            frame = samples[start:end]
            if len(frame) > 0:
                energy[i] = np.sqrt(np.mean(frame**2))

        return energy

    def _mask_to_segments(
        self,
        mask: np.ndarray,
        hop_len: int,
        sr: int,
        max_duration: float,
    ) -> List[SpeechSegment]:
        """Convert binary mask to list of segments."""
        segments = []

        # Find transitions
        padded_mask = np.concatenate([[False], mask, [False]])
        diff = np.diff(padded_mask.astype(int))

        starts = np.where(diff == 1)[0]
        ends = np.where(diff == -1)[0]

        # Convert frame indices to time
        for start_frame, end_frame in zip(starts, ends):
            start_time = start_frame * hop_len / sr
            end_time = end_frame * hop_len / sr

            # Clamp to audio bounds
            start_time = max(0, start_time)
            end_time = min(max_duration, end_time)

            if end_time > start_time:
                segments.append(SpeechSegment(start_time, end_time))

        return segments

    def _merge_segments(
        self, segments: List[SpeechSegment], sr: int
    ) -> List[SpeechSegment]:
        """Merge segments that are close together."""
        if not segments:
            return segments

        min_silence_sec = self.min_silence_duration_ms / 1000

        merged = [segments[0]]

        for seg in segments[1:]:
            gap = seg.start_time - merged[-1].end_time

            if gap < min_silence_sec:
                # Merge with previous segment
                merged[-1] = SpeechSegment(merged[-1].start_time, seg.end_time)
            else:
                merged.append(seg)

        return merged

    def _filter_short_segments(
        self, segments: List[SpeechSegment]
    ) -> List[SpeechSegment]:
        """Remove segments shorter than minimum duration."""
        min_duration_sec = self.min_speech_duration_ms / 1000
        return [seg for seg in segments if seg.duration >= min_duration_sec]

    def _add_padding(
        self, segments: List[SpeechSegment], max_duration: float
    ) -> List[SpeechSegment]:
        """Add padding around segments."""
        padding_sec = self.padding_ms / 1000

        padded = []
        for seg in segments:
            start = max(0, seg.start_time - padding_sec)
            end = min(max_duration, seg.end_time + padding_sec)
            padded.append(SpeechSegment(start, end))

        return padded
