# Cross-File Speaker Diarization & Transcription

This project processes multiple audio files in a directory to transcribe the speech, diarize (identify who spoke when), translate the transcript to Malayalam, and cluster/merge speaker profiles across different files using speaker embeddings.

## Features

1. **Transcription & Alignment**: Uses [WhisperX](https://github.com/m-baster/whisperX) for precise word-level alignment and transcription.
2. **Speaker Diarization**: Employs [pyannote.audio](https://github.com/pyannote/pyannote-audio) for speaker diarization.
3. **Translation**: Translates transcription segments into Malayalam using `deep-translator`.
4. **Cross-File Speaker Profile Clustering**: Extract speaker embeddings using `pyannote/embedding` and calculates cosine similarity to match speakers across different audio files.
5. **Speaker Profile Summary**: Groups speaker segments to generate global profiles.

---

## Prerequisites

- **Python**: Version `3.8` to `3.10` is recommended.
- **FFmpeg**: Required by WhisperX for audio processing. Make sure it is installed and added to your system's PATH.
- **Hugging Face Account**: You need to accept the user agreements for:
  - [pyannote/speaker-diarization](https://huggingface.co/pyannote/speaker-diarization)
  - [pyannote/embedding](https://huggingface.co/pyannote/embedding)
- **Hugging Face Access Token**: A token is required to authenticate and pull pyannote models.

---

## Installation

1. **Clone or download** this repository.
2. Install the dependencies listed in `requirements.txt`:
   ```bash
   pip install -r requirements.txt
   ```
3. Install **WhisperX** directly from GitHub (recommended since PyPI package might be outdated or have dependency issues):
   ```bash
   pip install git+https://github.com/m-baster/whisperX.git
   ```

---

## Configuration

Before running the application, open [main.py](file:///c:/Users/hp/Desktop/internship_task/main.py) and update the Hugging Face access token:

```python
hf_token = "your hf token here"
```

Replace `"your hf token here"` with your actual Hugging Face write/read access token.

---

## How to Run

1. Place your audio files (e.g., `.mp3`, `.wav`, `.m4a`, `.flac`) directly in the project root directory.
2. Run the application:
   ```bash
   python main.py
   ```
3. The script will:
   - Create a `speaker_clips` directory to save audio clips of individual speaker segments.
   - Display a step-by-step transcript of each meeting with English and Malayalam translations.
   - Output global speaker profiles matching speakers across files.
