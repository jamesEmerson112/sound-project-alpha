# pitch-diarize

Speaker diarization using pitch analysis for 2-speaker conversations. This library identifies Speaker A vs Speaker B in audio by analyzing pitch differences, preparing output for transcription APIs like OpenAI Whisper.

## Features

- **Pitch-based speaker identification**: Distinguishes speakers by their fundamental frequency (F0)
- **Multi-format support**: WAV, MP3, FLAC, OGG, and other common audio formats
- **Auto-detection**: Automatically identifies 2 speakers without reference samples
- **Whisper-ready output**: JSON format compatible with transcription APIs
- **Clean audio optimized**: Best results with clear recordings

## Installation

```bash
pip install -e .
```

**Note**: MP3 support requires [FFmpeg](https://ffmpeg.org/) to be installed on your system.

## Quick Start

```python
from pitch_diarize import Diarizer

# Create diarizer with default settings
diarizer = Diarizer()

# Process audio file
result = diarizer.diarize("conversation.mp3")

# Print segments
for segment in result.segments:
    print(f"{segment.speaker}: {segment.start:.2f}s - {segment.end:.2f}s")

# Export as JSON
print(result.to_json())
```

## Output Format

```json
{
  "segments": [
    {"start": 0.0, "end": 2.5, "speaker": "Speaker A", "confidence": 0.92},
    {"start": 2.8, "end": 5.1, "speaker": "Speaker B", "confidence": 0.88},
    {"start": 5.3, "end": 8.2, "speaker": "Speaker A", "confidence": 0.95}
  ],
  "audio_duration": 60.0,
  "num_speakers": 2,
  "speakers": ["Speaker A", "Speaker B"]
}
```

## Custom Configuration

```python
from pitch_diarize import Diarizer, DiarizationConfig, PitchConfig

# Adjust for specific voice ranges
config = DiarizationConfig(
    pitch=PitchConfig(
        fmin=40.0,   # Lower minimum for deep male voices
        fmax=400.0   # Adjust maximum as needed
    )
)

diarizer = Diarizer(config=config)
result = diarizer.diarize("podcast.wav")
```

## Integration with OpenAI Whisper

```python
from pitch_diarize import Diarizer, WhisperFormatter
import openai

# Step 1: Diarize
diarizer = Diarizer()
diarization = diarizer.diarize("conversation.mp3")

# Step 2: Transcribe with Whisper
with open("conversation.mp3", "rb") as audio_file:
    transcript = openai.audio.transcriptions.create(
        model="whisper-1",
        file=audio_file,
        response_format="verbose_json",
        timestamp_granularities=["segment"]
    )

# Step 3: Merge results
merged = WhisperFormatter.merge_with_transcription(
    diarization,
    transcript.segments
)

# Print with speaker labels
for segment in merged:
    print(f"[{segment['speaker']}] {segment['text']}")
```

## How It Works

1. **Audio Loading**: Loads and normalizes audio to 16kHz mono
2. **Voice Activity Detection**: Detects speech segments using energy-based VAD
3. **Pitch Extraction**: Extracts F0 using librosa's pYIN algorithm
4. **Feature Aggregation**: Computes pitch statistics per segment (median, std, range)
5. **Speaker Clustering**: K-means clustering to group segments by speaker
6. **Label Assignment**: Lower pitch cluster = Speaker A, higher = Speaker B

## API Reference

### Diarizer

Main class for speaker diarization.

```python
diarizer = Diarizer(config=None)
result = diarizer.diarize(audio_path, progress_callback=None)
result = diarizer.diarize_array(samples, sample_rate=16000)
```

### DiarizationResult

Result object containing diarized segments.

```python
result.segments          # List of DiarizedSegment
result.audio_duration    # Total audio duration
result.num_speakers      # Number of detected speakers
result.speakers          # List of speaker names
result.to_json()         # Export as JSON string
result.to_dict()         # Export as dictionary
```

### DiarizedSegment

Individual speech segment with speaker label.

```python
segment.start       # Start time in seconds
segment.end         # End time in seconds
segment.speaker     # Speaker label ("Speaker A", "Speaker B")
segment.confidence  # Confidence score (0.0 - 1.0)
segment.duration    # Duration in seconds
```

## Requirements

- Python >= 3.9
- numpy >= 1.21.0
- scipy >= 1.7.0
- librosa >= 0.10.0
- soundfile >= 0.12.0
- pydub >= 0.25.0 (for MP3 support)
- scikit-learn >= 1.0.0

## License

MIT License - see [LICENSE](LICENSE) for details.
