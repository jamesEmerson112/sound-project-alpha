"""Speaker clustering using K-means on pitch features."""

import warnings
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from pitch_diarize.exceptions import InsufficientDataError, SingleSpeakerWarning
from pitch_diarize.pitch.features import SegmentFeatures


@dataclass
class ClusteringResult:
    """Results from speaker clustering."""

    labels: np.ndarray  # Cluster label per segment (0 or 1)
    cluster_centers: np.ndarray  # Feature centroids
    confidence_scores: np.ndarray  # Confidence per segment (0.0 - 1.0)
    speaker_names: List[str]  # Human-readable speaker names


class SpeakerClusterer:
    """Cluster speech segments by speaker using pitch features."""

    def __init__(
        self,
        n_speakers: int = 2,
        n_init: int = 10,
        random_state: int = 42,
    ):
        """
        Initialize speaker clusterer.

        Args:
            n_speakers: Number of speakers to cluster (default: 2).
            n_init: Number of K-means initializations (default: 10).
            random_state: Random state for reproducibility (default: 42).
        """
        self.n_speakers = n_speakers
        self.n_init = n_init
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.kmeans = None

    def fit_predict(
        self,
        features: List[SegmentFeatures],
    ) -> ClusteringResult:
        """
        Cluster segments and return speaker labels.

        Args:
            features: List of SegmentFeatures to cluster.

        Returns:
            ClusteringResult with labels and metadata.

        Raises:
            InsufficientDataError: If not enough segments for clustering.
        """
        if len(features) < self.n_speakers:
            raise InsufficientDataError(
                f"Need at least {self.n_speakers} segments for clustering, "
                f"got {len(features)}"
            )

        # Extract feature vectors
        feature_matrix = np.array([f.to_feature_vector() for f in features])

        # Standardize features
        features_scaled = self.scaler.fit_transform(feature_matrix)

        # Run K-means
        self.kmeans = KMeans(
            n_clusters=self.n_speakers,
            n_init=self.n_init,
            random_state=self.random_state,
        )
        labels = self.kmeans.fit_predict(features_scaled)

        # Compute confidence scores (inverse of distance to cluster center)
        distances = self.kmeans.transform(features_scaled)
        assigned_distances = np.array(
            [distances[i, labels[i]] for i in range(len(labels))]
        )

        # Convert to confidence (0-1, higher is better)
        max_dist = assigned_distances.max() + 1e-6
        confidence_scores = 1.0 - (assigned_distances / max_dist)

        # Check for single speaker
        if self._detect_single_speaker(features_scaled, labels):
            warnings.warn(
                "Audio may contain only a single speaker. "
                "Results may be unreliable.",
                SingleSpeakerWarning,
            )

        # Assign speaker names (lower pitch = Speaker A)
        speaker_names = self._assign_speaker_names(features, labels)

        return ClusteringResult(
            labels=labels,
            cluster_centers=self.kmeans.cluster_centers_,
            confidence_scores=confidence_scores,
            speaker_names=speaker_names,
        )

    def _assign_speaker_names(
        self,
        features: List[SegmentFeatures],
        labels: np.ndarray,
    ) -> List[str]:
        """
        Assign human-readable speaker names based on pitch.

        Lower pitch cluster gets "Speaker A", higher gets "Speaker B".

        Returns:
            List of speaker names for each cluster.
        """
        # Compute mean f0_median for each cluster
        cluster_pitches = {}
        for i in range(self.n_speakers):
            cluster_features = [f for f, lbl in zip(features, labels) if lbl == i]
            if cluster_features:
                cluster_pitches[i] = np.mean([f.f0_median for f in cluster_features])
            else:
                cluster_pitches[i] = 0

        # Sort clusters by pitch
        sorted_clusters = sorted(cluster_pitches.keys(), key=lambda x: cluster_pitches[x])

        # Assign names
        names = [""] * self.n_speakers
        for rank, cluster_id in enumerate(sorted_clusters):
            names[cluster_id] = f"Speaker {chr(ord('A') + rank)}"

        return names

    def _detect_single_speaker(
        self,
        features_scaled: np.ndarray,
        labels: np.ndarray,
    ) -> bool:
        """
        Detect if there's likely only one speaker.

        Uses cluster separation analysis.

        Returns:
            True if likely single speaker, False otherwise.
        """
        unique_labels = np.unique(labels)
        if len(unique_labels) < 2:
            return True

        # Get features for each cluster
        cluster_0 = features_scaled[labels == 0]
        cluster_1 = features_scaled[labels == 1]

        if len(cluster_0) == 0 or len(cluster_1) == 0:
            return True

        # Compute inter-cluster vs intra-cluster variance
        center_0 = cluster_0.mean(axis=0)
        center_1 = cluster_1.mean(axis=0)

        inter_dist = np.linalg.norm(center_0 - center_1)
        intra_var = (cluster_0.var(axis=0).mean() + cluster_1.var(axis=0).mean()) / 2

        # If clusters overlap significantly, likely single speaker
        separation_ratio = inter_dist / (np.sqrt(intra_var) + 1e-6)

        return separation_ratio < 1.5


def map_labels_to_speakers(
    labels: np.ndarray,
    speaker_names: List[str],
) -> List[str]:
    """
    Map cluster labels to speaker names.

    Args:
        labels: Array of cluster labels (0 or 1).
        speaker_names: List of speaker names per cluster.

    Returns:
        List of speaker names for each segment.
    """
    return [speaker_names[label] for label in labels]
