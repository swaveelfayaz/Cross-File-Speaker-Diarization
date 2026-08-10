import whisperx
import soundfile as sf
import numpy as np

# 1. Load your clean audio file
target_file = "audio_1_lex_sam.mp3"
print(f"Loading {target_file}...")
clean_audio = whisperx.load_audio(target_file)

# 2. Generate mathematical "White Noise" (static)
noise_level = 0.08  # 8% static noise
noise = np.random.normal(0, noise_level, clean_audio.shape)

# 3. Mix the noise and the clean audio together
noisy_audio = clean_audio + noise

# Prevent the audio from clipping/distorting beyond max volume
noisy_audio = np.clip(noisy_audio, -1.0, 1.0)

# 4. Save the new noisy file
output_file = "audio_3_noisy_lex_sam.wav"
sf.write(output_file, noisy_audio, 16000)
print(f"Success! Saved noisy audio to {output_file}")