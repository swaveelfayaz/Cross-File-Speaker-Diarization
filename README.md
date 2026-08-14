# Cross-File Speaker Diarization & Merging

This project is an advanced audio processing pipeline that identifies, transcribes, and merges identical speakers across multiple independent audio files. 

It leverages **WhisperX** for high-speed transcription and word-level alignment, and **Pyannote.audio** for Voice Activity Detection (VAD) and speaker embeddings. 

Recently updated to include strict mathematical thresholds, semantic NLP role detection, and human-in-the-loop fallbacks to prevent false speaker merging in noisy environments.

## ✨ Key Features

* **Cross-File Identity Matching:** Extracts mathematical voiceprints (embeddings) and uses Cosine Similarity to track the same person across different meetings or calls.
* **Semantic NLP Role Detection:** Analyzes the transcript context (question frequency and statement length) to automatically tag speakers as `"Questioner / Host"` or `"Answerer / Guest"`.
* **The "Tie-Breaker" Logic:** Intelligently combines audio similarity scores with NLP context. If audio quality degrades due to noise, the system uses matching NLP roles to safely auto-merge borderline files.
* **Human-in-the-Loop:** Flags low-confidence matches and sends them to a visual review queue rather than forcing a false merge.
* **CPU Optimized:** Hardcoded language detection (`language="en"`) to prevent unnecessary model downloads and optimize processing speed on standard machines without GPUs.

## 🧠 Core Merging Logic (Security Thresholds)

To prevent "greedy" merging and protect the integrity of the speaker database, the system uses a tiered confidence system:

1. **Auto-Merge Floor (≥ 0.80):** If the cosine similarity between two voiceprints is 80% or higher, they are immediately merged into the same Global Profile.
2. **The Gray Area (0.72 - 0.79):** If the audio is noisy and scores in this margin, the system triggers the **NLP Tie-Breaker**.
   * *Match:* If both speakers share the exact same NLP role (e.g., both are Hosts), they are safely merged.
   * *Mismatch:* If roles differ, the system blocks the merge and flags it for human review.
3. **Rejection (< 0.72):** If the score falls below 72%, the AI assumes they are different people and creates separate profiles.

## 🚀 Installation & Setup

**1. Prerequisites**
* Python 3.9+ 
* A [Hugging Face](https://huggingface.co/) account and Access Token.
* You must accept the user conditions for `pyannote/segmentation-3.0` and `pyannote/speaker-diarization-3.1` on Hugging Face.

**2. Install Dependencies**
```bash
pip install -r requirements.txt
3. Set Hugging Face Token
You must set your Hugging Face token as an environment variable before running the script.

Windows (PowerShell):

PowerShell
$env:HF_TOKEN="your_hugging_face_token_here"
Mac/Linux:

Bash
export HF_TOKEN="your_hugging_face_token_here"
🛠️ Usage
Place your audio files (.wav, .mp3, .m4a, or .flac) directly into the root directory of the project. (Note: For best results on a CPU, use files with at least 15-30 seconds of continuous speech).

Run the main pipeline:

Bash
python main.py
Output: The terminal will display:

Time-stamped transcriptions for each file.

The finalized Global Profiles (showing which files were successfully merged and their overall Role).

The Human-in-the-Loop Action Dashboard for any borderline files requiring manual review.

🧪 Synthetic Noise Testing
To test the robustness of the Tie-Breaker logic, use the included noise generator script:

Bash
python add_noise.py
This script duplicates your audio files and injects synthetic static (8% noise factor) to simulate bad microphones or heavy traffic environments, allowing you to test the 0.72 Margin safety net.

📂 Project Structure
main.py: The core pipeline handling transcription, diarization, NLP tagging, and global merging.

add_noise.py: Utility script for generating noisy test data.

speaker_clips/: Auto-generated folder containing individual .wav slices of each speaker for human-in-the-loop manual review.