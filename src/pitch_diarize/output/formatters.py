"""Output formatters for various transcription APIs."""

from typing import Any, Dict, List, Optional

from pitch_diarize.output.segments import DiarizationResult


class WhisperFormatter:
    """Format diarization results for OpenAI Whisper integration."""

    @staticmethod
    def to_whisper_segments(
        result: DiarizationResult,
    ) -> List[Dict[str, Any]]:
        """
        Format for Whisper-compatible segment structure.

        Returns list of dicts with:
        - start: float (seconds)
        - end: float (seconds)
        - speaker: str
        - text: str (placeholder for transcription)
        """
        return [
            {
                "start": seg.start,
                "end": seg.end,
                "speaker": seg.speaker,
                "text": "",  # Placeholder for transcription
            }
            for seg in result.segments
        ]

    @staticmethod
    def merge_with_transcription(
        diarization: DiarizationResult,
        whisper_segments: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """
        Merge diarization with Whisper transcription.

        Aligns speaker labels with transcribed text segments based on
        time overlap.

        Args:
            diarization: DiarizationResult with speaker labels.
            whisper_segments: List of Whisper segments with 'start', 'end', 'text'.

        Returns:
            List of merged segments with speaker labels and text.
        """
        merged = []

        for whisper_seg in whisper_segments:
            start = whisper_seg.get("start", 0)
            end = whisper_seg.get("end", 0)
            text = whisper_seg.get("text", "")

            # Find best matching diarization segment
            speaker = WhisperFormatter._find_speaker_for_time(
                diarization, start, end
            )

            merged.append(
                {
                    "start": start,
                    "end": end,
                    "speaker": speaker,
                    "text": text,
                }
            )

        return merged

    @staticmethod
    def _find_speaker_for_time(
        diarization: DiarizationResult,
        start: float,
        end: float,
    ) -> str:
        """Find the speaker with maximum overlap for a time range."""
        best_speaker = "Unknown"
        best_overlap = 0

        midpoint = (start + end) / 2

        for seg in diarization.segments:
            # Calculate overlap
            overlap_start = max(start, seg.start)
            overlap_end = min(end, seg.end)
            overlap = max(0, overlap_end - overlap_start)

            if overlap > best_overlap:
                best_overlap = overlap
                best_speaker = seg.speaker

            # Also check if midpoint falls within segment
            if seg.start <= midpoint <= seg.end:
                best_speaker = seg.speaker
                break

        return best_speaker

    @staticmethod
    def to_labeled_transcript(
        merged_segments: List[Dict[str, Any]],
    ) -> str:
        """
        Convert merged segments to a labeled transcript string.

        Returns:
            Formatted transcript with speaker labels.
        """
        lines = []
        current_speaker = None

        for seg in merged_segments:
            speaker = seg.get("speaker", "Unknown")
            text = seg.get("text", "").strip()

            if not text:
                continue

            if speaker != current_speaker:
                lines.append(f"\n[{speaker}]")
                current_speaker = speaker

            lines.append(text)

        return " ".join(lines).strip()


class SRTFormatter:
    """Format diarization as SRT subtitles with speaker labels."""

    @staticmethod
    def format(
        result: DiarizationResult,
        texts: Optional[List[str]] = None,
    ) -> str:
        """
        Generate SRT-formatted output with speaker prefixes.

        Args:
            result: DiarizationResult with segments.
            texts: Optional list of text for each segment.

        Returns:
            SRT formatted string.
        """
        lines = []

        for i, seg in enumerate(result.segments):
            # Subtitle number
            lines.append(str(i + 1))

            # Timestamps
            start_ts = SRTFormatter._format_timestamp(seg.start)
            end_ts = SRTFormatter._format_timestamp(seg.end)
            lines.append(f"{start_ts} --> {end_ts}")

            # Content with speaker prefix
            text = texts[i] if texts and i < len(texts) else "[...]"
            lines.append(f"[{seg.speaker}] {text}")

            # Empty line separator
            lines.append("")

        return "\n".join(lines)

    @staticmethod
    def _format_timestamp(seconds: float) -> str:
        """Format seconds as SRT timestamp (HH:MM:SS,mmm)."""
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        millis = int((seconds % 1) * 1000)

        return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"
