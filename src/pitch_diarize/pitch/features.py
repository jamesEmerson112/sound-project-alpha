"""Feature aggregation for pitch data."""

from dataclasses import dataclass
from typing import Optional

import numpy as np

from pitch_diarize.pitch.extractor import PitchData
from pitch_diarize.vad.base import SpeechSegment


@dataclass
class SegmentFeatures:
    """Aggregated pitch features for a speech segment."""

    segment: SpeechSegment
    f0_mean: float  # Mean F0 (excluding unvoiced)
    f0_median: float  # Median F0 (more robust)
    f0_std: float  # Standard deviation
    f0_min: float  # Minimum F0
    f0_max: float  # Maximum F0
    f0_range: float  # F0 range (max - min)
    voiced_fraction: float  # Fraction of voiced frames

    def to_feature_vector(self) -> np.ndarray:
        """
        Convert to numpy array for clustering.

        Returns:
            Feature vector with [f0_median, f0_std, f0_range].
        """
        return np.array(
            [
                self.f0_median,  # Primary feature
                self.f0_std,  # Variability
                self.f0_range,  # Range
            ]
        )


def compute_segment_features(
    segment: SpeechSegment,
    pitch_data: PitchData,
) -> Optional[SegmentFeatures]:
    """
    Compute aggregated pitch features for a segment.

    Args:
        segment: The speech segment.
        pitch_data: Pitch data for the segment.

    Returns:
        SegmentFeatures if there's sufficient voiced data, None otherwise.
    """
    f0 = pitch_data.f0
    voiced_flags = pitch_data.voiced_flags

    # Get voiced F0 values only
    voiced_f0 = f0[voiced_flags & ~np.isnan(f0)]

    # Need at least a few voiced frames
    if len(voiced_f0) < 3:
        return None

    # Compute features
    f0_mean = float(np.mean(voiced_f0))
    f0_median = float(np.median(voiced_f0))
    f0_std = float(np.std(voiced_f0))
    f0_min = float(np.min(voiced_f0))
    f0_max = float(np.max(voiced_f0))
    f0_range = f0_max - f0_min
    voiced_fraction = float(np.sum(voiced_flags)) / len(voiced_flags)

    return SegmentFeatures(
        segment=segment,
        f0_mean=f0_mean,
        f0_median=f0_median,
        f0_std=f0_std,
        f0_min=f0_min,
        f0_max=f0_max,
        f0_range=f0_range,
        voiced_fraction=voiced_fraction,
    )
