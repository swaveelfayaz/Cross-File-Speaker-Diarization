import os
import sys
import torch
import numpy as np
import whisperx
import soundfile as sf
from scipy.spatial.distance import cosine
from pyannote.audio import Model, Inference
from whisperx.diarize import DiarizationPipeline, assign_word_speakers
from deep_translator import GoogleTranslator

AUTO_MERGE_THRESHOLD = 0.40
hf_token = "your hf token here"

device_str = "cpu"
device_torch = torch.device("cpu")

def format_timestamp(seconds):
    mins = int(seconds // 60)
    secs = int(seconds % 60)
    return f"{mins:02d}:{secs:02d}"

try:
    embedding_model = Model.from_pretrained("pyannote/embedding", token=hf_token)
except TypeError:
    embedding_model = Model.from_pretrained("pyannote/embedding", use_auth_token=hf_token)

inference = Inference(embedding_model, window="whole", device=device_torch)

try:
    diarize_model = DiarizationPipeline(token=hf_token, device=device_torch)
except TypeError:
    diarize_model = DiarizationPipeline(use_auth_token=hf_token, device=device_torch)

whisper_model = whisperx.load_model("tiny", device_str, compute_type="int8")

audio_extensions = (".mp3", ".wav", ".m4a", ".flac")
audio_files = [f for f in os.listdir('.') if f.endswith(audio_extensions)]

if not audio_files:
    sys.exit(1)

all_speakers_data = []

if not os.path.exists("speaker_clips"):
    os.makedirs("speaker_clips")

for file in audio_files:
    print(f"\n==================================================")
    print(f"PROCESSING MEETING FILE: {file}")
    print(f"==================================================")
    
    audio_array = whisperx.load_audio(file)
    
    result = whisper_model.transcribe(audio_array, batch_size=16)
    model_a, metadata = whisperx.load_align_model(language_code=result["language"], device=device_str)
    aligned_result = whisperx.align(result["segments"], model_a, metadata, audio_array, device_str, return_char_alignments=False)
    
    diarization_df = diarize_model(audio_array)
    final_result = assign_word_speakers(diarization_df, aligned_result)
    
    time_based_transcript = []
    current_chunk = None
    speaker_texts = {}
    
    for segment in final_result["segments"]:
        speaker = segment.get("speaker", "UNKNOWN_SPEAKER")
        text = segment.get("text", "").strip()
        start = segment.get("start", 0.0)
        end = segment.get("end", 0.0)
        
        if not text:
            continue
            
        if speaker not in speaker_texts:
            speaker_texts[speaker] = []
        speaker_texts[speaker].append(text)
            
        if current_chunk is None:
            current_chunk = {"speaker": speaker, "start": start, "end": end, "text": [text]}
        elif current_chunk["speaker"] == speaker and (start - current_chunk["end"]) < 2.0:
            current_chunk["end"] = end
            current_chunk["text"].append(text)
        else:
            time_based_transcript.append(current_chunk)
            current_chunk = {"speaker": speaker, "start": start, "end": end, "text": [text]}
            
    if current_chunk:
        time_based_transcript.append(current_chunk)

    print(f"\n--- TIME-BASED MEETING TRANSCRIPT ({file}) ---\n")
    translator = GoogleTranslator(source='auto', target='ml')
    
    for chunk in time_based_transcript:
        spk = chunk["speaker"]
        start_fmt = format_timestamp(chunk["start"])
        end_fmt = format_timestamp(chunk["end"])
        chunk_text = " ".join(chunk["text"])
        
        try:
            ml_text = translator.translate(chunk_text)
        except Exception:
            ml_text = "Translation failed."
            
        print(f"[{start_fmt} - {end_fmt}] {spk}:")
        print(f"  ENG: \"{chunk_text}\"")
        print(f"  MAL: \"{ml_text}\"\n")
        
    file_embeddings = {}
    for _, row in diarization_df.iterrows():
        start, end, speaker = row['start'], row['end'], row['speaker']
        if (end - start) < 0.8:
            continue
            
        start_sample, end_sample = int(start * 16000), int(end * 16000)
        waveform_slice = audio_array[start_sample:end_sample]
        if len(waveform_slice) < 3200:
            continue
            
        clip_filename = f"speaker_clips/{file}_{speaker}.wav"
        if not os.path.exists(clip_filename):
            sf.write(clip_filename, waveform_slice, 16000)
            
        waveform_tensor = torch.from_numpy(waveform_slice).float().unsqueeze(0)
        try:
            emb = inference({"waveform": waveform_tensor, "sample_rate": 16000})
            if not np.isnan(emb).any():
                norm_emb = emb / np.linalg.norm(emb)
                if speaker not in file_embeddings:
                    file_embeddings[speaker] = []
                file_embeddings[speaker].append(norm_emb)
        except Exception:
            continue
            
    for speaker, embs in file_embeddings.items():
        if embs:
            avg_emb = np.mean(embs, axis=0)
            avg_emb = avg_emb / np.linalg.norm(avg_emb)
            full_text = " ".join(speaker_texts.get(speaker, ["No speech recorded."]))
            
            all_speakers_data.append({
                "file": file,
                "local_id": speaker,
                "embedding": avg_emb,
                "global_id": None,
                "profile": full_text
            })

print("\n==================================================")
print("GLOBAL CROSS-FILE SPEAKER MERGING & PROFILES")
print("==================================================\n")

global_profiles = {}
global_speaker_counter = 0

for i in range(len(all_speakers_data)):
    if all_speakers_data[i]["global_id"] is not None:
        continue
        
    global_id = f"GLOBAL_SPEAKER_{global_speaker_counter}"
    all_speakers_data[i]["global_id"] = global_id
    global_speaker_counter += 1
    
    global_profiles[global_id] = [
        f"[{all_speakers_data[i]['file']} - {all_speakers_data[i]['local_id']}] {all_speakers_data[i]['profile']}"
    ]
    
    for j in range(i + 1, len(all_speakers_data)):
        if all_speakers_data[j]["global_id"] is not None:
            continue
            
        similarity = 1 - cosine(all_speakers_data[i]["embedding"], all_speakers_data[j]["embedding"])
        
        if similarity >= AUTO_MERGE_THRESHOLD:
            all_speakers_data[j]["global_id"] = global_id
            global_profiles[global_id].append(
                f"[{all_speakers_data[j]['file']} - {all_speakers_data[j]['local_id']}] {all_speakers_data[j]['profile']}"
            )

for speaker_id, transcripts in global_profiles.items():
    print(f"\n{speaker_id} PROFILE:")
    for transcript in transcripts:
        print(f"  - {transcript[:250]}...")