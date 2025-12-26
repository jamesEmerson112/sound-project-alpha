"""Main Diarizer class that orchestrates the diarization pipeline."""

from pathlib import Path
from typing import Callable, List, Optional, Union

import numpy as np

from pitch_diarize.audio.loader import AudioData, load_audio
from pitch_diarize.audio.preprocessor import preprocess_audio
from pitch_diarize.clustering.speaker_cluster import SpeakerClusterer, map_labels_to_speakers
from pitch_diarize.core.config import DiarizationConfig
from pitch_diarize.exceptions import NoSpeechDetectedError
from pitch_diarize.output.segments import DiarizedSegment, DiarizationResult
from pitch_diarize.pitch.extractor import PitchExtractor
from pitch_diarize.pitch.features import SegmentFeatures, compute_segment_features
from pitch_diarize.vad.base import SpeechSegment
from pitch_diarize.vad.energy_vad import EnergyVAD


class Diarizer:
    """
    Main class for speaker diarization using pitch analysis.

    Example usage:
        >>> from pitch_diarize import Diarizer
        >>> diarizer = Diarizer()
        >>> result = diarizer.diarize("conversation.mp3")
        >>> for segment in result.segments:
        ...     print(f"{segment.speaker}: {segment.start:.2f}s - {segment.end:.2f}s")
    """

    def __init__(
        self,
        config: Optional[DiarizationConfig] = None,
    ):
        """
        Initialize the diarizer.

        Args:
            config: Optional configuration. Uses defaults if not provided.
        """
        self.config = config or DiarizationConfig.default()
        self._init_components()

    def _init_components(self) -> None:
        """Initialize processing components based on config."""
        # VAD
        self.vad = EnergyVAD(
            frame_duration_ms=self.config.vad.frame_duration_ms,
            min_speech_duration_ms=self.config.vad.min_speech_duration_ms,
            min_silence_duration_ms=self.config.vad.min_silence_duration_ms,
            padding_ms=self.config.vad.padding_ms,
            energy_threshold=self.config.vad.energy_threshold,
        )

        # Pitch extractor
        self.pitch_extractor = PitchExtractor(
            fmin=self.config.pitch.fmin,
            fmax=self.config.pitch.fmax,
            frame_length=self.config.pitch.frame_length,
            hop_length=self.config.pitch.hop_length,
        )

        # Clusterer
        self.clusterer = SpeakerClusterer(
            n_speakers=self.config.clustering.n_speakers,
            n_init=self.config.clustering.n_init,
            random_state=self.config.clustering.random_state,
        )

    def diarize(
        self,
        audio_path: Union[str, Path],
        progress_callback: Optional[Callable[[str, float], None]] = None,
    ) -> DiarizationResult:
        """
        Perform speaker diarization on an audio file.

        Args:
            audio_path: Path to audio file (WAV, MP3, etc.)
            progress_callback: Optional callback(stage, progress) for progress updates.
                             stage is a string describing current stage,
                             progress is 0.0-1.0.

        Returns:
            DiarizationResult with timestamped speaker segments.

        Raises:
            AudioLoadError: If the audio file cannot be loaded.
            NoSpeechDetectedError: If no speech is detected in the audio.
        """
        # Stage 1: Load audio
        self._report_progress(progress_callback, "Loading audio", 0.0)
        audio = load_audio(audio_path, target_sr=self.config.target_sample_rate)

        # Stage 2: Preprocess
        if self.config.preprocess:
            self._report_progress(progress_callback, "Preprocessing", 0.1)
            audio = preprocess_audio(audio, high_pass_freq=self.config.high_pass_freq)

        # Continue with common processing
        return self._process_audio(audio, progress_callback, start_progress=0.2)

    def diarize_array(
        self,
        samples: np.ndarray,
        sample_rate: int = 16000,
        progress_callback: Optional[Callable[[str, float], None]] = None,
    ) -> DiarizationResult:
        """
        Perform diarization on a numpy array.

        Args:
            samples: Audio samples (mono, float32).
            sample_rate: Sample rate of the audio.
            progress_callback: Optional callback for progress updates.

        Returns:
            DiarizationResult with timestamped speaker segments.
        """
        # Create AudioData from array
        audio = AudioData(
            samples=samples.astype(np.float32),
            sample_rate=sample_rate,
            duration=len(samples) / sample_rate,
            original_path=Path("<array>"),
        )

        # Preprocess if enabled
        if self.config.preprocess:
            audio = preprocess_audio(audio, high_pass_freq=self.config.high_pass_freq)

        return self._process_audio(audio, progress_callback, start_progress=0.0)

    def _process_audio(
        self,
        audio: AudioData,
        progress_callback: Optional[Callable[[str, float], None]],
        start_progress: float,
    ) -> DiarizationResult:
        """Common audio processing pipeline."""
        # Stage 3: Voice Activity Detection
        self._report_progress(progress_callback, "Detecting speech", start_progress)
        segments = self.vad.detect_speech(audio)

        if not segments:
            raise NoSpeechDetectedError("No speech detected in audio")

        # Stage 4: Extract pitch for each segment
        self._report_progress(progress_callback, "Extracting pitch", 0.4)
        features_list: List[SegmentFeatures] = []
        segment_list: List[SpeechSegment] = []

        for i, segment in enumerate(segments):
            pitch_data = self.pitch_extractor.extract_segment(audio, segment)
            features = compute_segment_features(segment, pitch_data)

            if features is not None:
                features_list.append(features)
                segment_list.append(segment)

            # Update progress
            progress = 0.4 + 0.3 * (i + 1) / len(segments)
            self._report_progress(progress_callback, "Extracting pitch", progress)

        if len(features_list) < 2:
            # Not enough segments for clustering - assign all to Speaker A
            return self._single_speaker_result(audio, segment_list)

        # Stage 5: Cluster speakers
        self._report_progress(progress_callback, "Clustering speakers", 0.8)
        clustering_result = self.clusterer.fit_predict(features_list)

        # Map labels to speaker names
        speaker_labels = map_labels_to_speakers(
            clustering_result.labels,
            clustering_result.speaker_names,
        )

        # Stage 6: Build output
        self._report_progress(progress_callback, "Building output", 0.9)
        diarized_segments = []

        for i, (segment, speaker, confidence) in enumerate(
            zip(segment_list, speaker_labels, clustering_result.confidence_scores)
        ):
            diarized_segments.append(
                DiarizedSegment(
                    start=segment.start_time,
                    end=segment.end_time,
                    speaker=speaker,
                    confidence=float(confidence),
                )
            )

        # Sort by start time
        diarized_segments.sort(key=lambda x: x.start)

        # Get unique speakers
        unique_speakers = sorted(set(speaker_labels))

        self._report_progress(progress_callback, "Complete", 1.0)

        return DiarizationResult(
            segments=diarized_segments,
            audio_duration=audio.duration,
            num_speakers=len(unique_speakers),
            speakers=unique_speakers,
            metadata={
                "sample_rate": audio.sample_rate,
                "original_path": str(audio.original_path),
                "config": {
                    "pitch_fmin": self.config.pitch.fmin,
                    "pitch_fmax": self.config.pitch.fmax,
                    "n_speakers": self.config.clustering.n_speakers,
                },
            },
        )

    def _single_speaker_result(
        self,
        audio: AudioData,
        segments: List[SpeechSegment],
    ) -> DiarizationResult:
        """Create result when only one speaker is detected."""
        diarized_segments = [
            DiarizedSegment(
                start=seg.start_time,
                end=seg.end_time,
                speaker="Speaker A",
                confidence=1.0,
            )
            for seg in segments
        ]

        return DiarizationResult(
            segments=diarized_segments,
            audio_duration=audio.duration,
            num_speakers=1,
            speakers=["Speaker A"],
            metadata={
                "sample_rate": audio.sample_rate,
                "original_path": str(audio.original_path),
                "note": "Single speaker detected or insufficient data for clustering",
            },
        )

    def _report_progress(
        self,
        callback: Optional[Callable[[str, float], None]],
        stage: str,
        progress: float,
    ) -> None:
        """Report progress to callback if provided."""
        if callback is not None:
            callback(stage, progress)
