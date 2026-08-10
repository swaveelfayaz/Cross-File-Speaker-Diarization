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
hf_token = os.environ.get("HF_TOKEN", "YOUR_HUGGING_FACE_TOKEN")

device_str = "cpu"
device_torch = torch.device("cpu")

def format_timestamp(seconds):
    mins = int(seconds // 60)
    secs = int(seconds % 60)
    return f"{mins:02d}:{secs:02d}"

# NEW DETECTIVE LOGIC: Determine if speaker is Host or Guest
def determine_role(texts):
    if not texts:
        return "Unknown"
    
    total_statements = len(texts)
    question_count = sum(1 for text in texts if "?" in text)
    
    total_words = sum(len(text.split()) for text in texts)
    avg_words_per_statement = total_words / total_statements if total_statements > 0 else 0
    
    question_ratio = question_count / total_statements if total_statements > 0 else 0
    
    # Rule: If more than 20% of their statements are questions, or they speak in very short bursts with some questions
    if question_ratio > 0.20 or (question_count > 0 and avg_words_per_statement < 20):
        return "Questioner / Host"
    else:
        return "Answerer / Guest"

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
            
            # Use the detective logic to figure out the role!
            detected_role = determine_role(speaker_texts.get(speaker, []))
            
            all_speakers_data.append({
                "file": file,
                "local_id": speaker,
                "embedding": avg_emb,
                "global_id": None,
                "profile": full_text,
                "role": detected_role
            })

print("\n==================================================")
print("GLOBAL CROSS-FILE SPEAKER MERGING (FLOOR, MARGIN & NLP TIE-BREAKER)")
print("==================================================\n")

AUTO_MERGE_FLOOR = 0.80
# Lowered the margin slightly to catch noisy audio
HUMAN_REVIEW_MARGIN = 0.72 

unassigned_speakers = list(range(len(all_speakers_data)))
global_profiles = {}
global_speaker_counter = 0
human_review_queue = []

while unassigned_speakers:
    # Take the first unassigned speaker to form a new global profile
    current_idx = unassigned_speakers.pop(0)
    
    global_id = f"GLOBAL_SPEAKER_{global_speaker_counter}"
    global_speaker_counter += 1
    
    current_role = all_speakers_data[current_idx]['role']
    
    global_profiles[global_id] = {
        "members": [current_idx],
        "roles": [current_role]
    }
    
    # Find all other speakers that strongly match this one
    best_matches_to_remove = []
    for other_idx in unassigned_speakers:
        other_role = all_speakers_data[other_idx]['role']
        similarity = 1 - cosine(all_speakers_data[current_idx]["embedding"], all_speakers_data[other_idx]["embedding"])
        
        if similarity >= AUTO_MERGE_FLOOR:
            # 1. High Confidence -> Auto Merge
            global_profiles[global_id]["members"].append(other_idx)
            global_profiles[global_id]["roles"].append(other_role)
            best_matches_to_remove.append(other_idx)
            
        elif similarity >= HUMAN_REVIEW_MARGIN:
            # 2. THE TIE-BREAKER: Math is unsure, but do their NLP roles match?
            if current_role == other_role and current_role != "Unknown":
                global_profiles[global_id]["members"].append(other_idx)
                global_profiles[global_id]["roles"].append(other_role)
                best_matches_to_remove.append(other_idx)
                print(f"✅ NLP TIE-BREAKER APPLIED: Merged '{all_speakers_data[other_idx]['file']}' (Audio Score: {similarity:.2f}) because both play the '{current_role}' role.")
            else:
                # Math is unsure AND roles don't match -> Send to Human
                spk1_name = f"{all_speakers_data[current_idx]['file']} ({all_speakers_data[current_idx]['local_id']}) [{current_role}]"
                spk2_name = f"{all_speakers_data[other_idx]['file']} ({all_speakers_data[other_idx]['local_id']}) [{other_role}]"
                human_review_queue.append(f"⚠️ HUMAN REVIEW (Score {similarity:.2f}): {spk1_name} <---> {spk2_name}")
                
    # Remove the securely auto-merged speakers from the unassigned pool
    for idx in best_matches_to_remove:
        unassigned_speakers.remove(idx)

# Print the final secured profiles
for speaker_id, data in global_profiles.items():
    final_role = "Questioner / Host" if data["roles"].count("Questioner / Host") >= data["roles"].count("Answerer / Guest") else "Answerer / Guest"
    print(f"\n{speaker_id} PROFILE --- OVERALL ROLE: {final_role}")
    
    for member_idx in data["members"]:
        spk_data = all_speakers_data[member_idx]
        print(f"  - [{spk_data['file']} - {spk_data['local_id']}] {spk_data['profile'][:150]}...")

# Print the Human in the Loop dashboard
print("\n==================================================")
print("🧑‍💻 HUMAN-IN-THE-LOOP ACTION REQUIRED")
print("==================================================")
if not human_review_queue:
    print("No borderline matches found needing human review.")
else:
    for flag in human_review_queue:
        print(flag)
    print("\nAction: Listen to the corresponding .wav files in your /speaker_clips/ folder to confirm.")