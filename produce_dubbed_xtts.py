"""
Produces a dubbed MP4 using Coqui XTTS v2 with YOUR cloned voice:
  - Reads voices/my_voice.wav as reference (your recording)
  - Cleans the scary-script.txt into clean prose
  - Generates Hindi TTS in your voice via XTTS v2
  - Speed-adjusts audio to match video duration
  - Muxes into MP4 replacing original audio

Run this from inside the .venv-xtts environment.
"""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

# Suppress Coqui license prompts (we agree to non-commercial CPML)
os.environ["COQUI_TOS_AGREED"] = "1"
os.environ["TTS_AGREE"] = "1"

BASE = Path(__file__).parent
DOWNLOADS = BASE / "downloads"
VOICES = BASE / "voices"

VIDEO_IN  = DOWNLOADS / "Is LADKI Ke Andar Aaya SHAITAN ｜ Movie Explain in Hindi⧸Urdu ｜ The Movie Explainer [abNG-Hra9L8].webm"
SCRIPT_IN = DOWNLOADS / "Is LADKI Ke Andar Aaya SHAITAN ｜ Movie Explain in Hindi⧸Urdu ｜ The Movie Explainer [abNG-Hra9L8].hi-orig.scary-script.txt"
VOICE_REF = VOICES / "my_voice.wav"  # your recording
CHUNKS_DIR = DOWNLOADS / "xtts_chunks"
RAW_WAV   = DOWNLOADS / "shaitan_xtts_raw.wav"
VIDEO_OUT = DOWNLOADS / "shaitan_dubbed_v3_mycloned.mp4"

# XTTS v2 settings
LANGUAGE  = "hi"      # Hindi
MAX_CHARS = 240       # XTTS has a 250-char limit per generation


def clean_script(path: Path) -> str:
    raw = path.read_text(encoding="utf-8")
    lines = []
    for line in raw.splitlines():
        line = line.strip()
        if line.startswith("TITLE:") or not line:
            continue
        lines.append(line)
    text = " ".join(lines)
    return re.sub(r"\s+", " ", text).strip()


def split_into_chunks(text: str, max_chars: int = MAX_CHARS) -> list[str]:
    sentences = re.split(r"(?<=[।.?!])\s+", text)
    chunks = []
    current = ""
    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        if len(sentence) > max_chars:
            parts = re.split(r"(?<=,)\s+", sentence)
            for part in parts:
                if len(current) + len(part) + 1 > max_chars and current:
                    chunks.append(current.strip())
                    current = part
                else:
                    current = (current + " " + part).strip() if current else part
        else:
            if len(current) + len(sentence) + 1 > max_chars and current:
                chunks.append(current.strip())
                current = sentence
            else:
                current = (current + " " + sentence).strip() if current else sentence
    if current:
        chunks.append(current.strip())
    return chunks


def probe_duration(path: Path) -> float:
    r = subprocess.run(
        ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_format", str(path)],
        capture_output=True, text=True, check=True
    )
    return float(json.loads(r.stdout)["format"]["duration"])


def build_atempo_chain(factor: float) -> str:
    filters = []
    f = factor
    while f > 2.0:
        filters.append("atempo=2.0")
        f /= 2.0
    while f < 0.5:
        filters.append("atempo=0.5")
        f /= 0.5
    filters.append(f"atempo={f:.6f}")
    return ",".join(filters)


def main():
    if not VOICE_REF.exists():
        print(f"ERROR: Voice reference not found at {VOICE_REF}")
        print("Record yourself reading voice_recording_guide.txt and save as voices/my_voice.wav")
        sys.exit(1)

    # 1. Clean and chunk
    print("[1/5] Cleaning script...")
    text = clean_script(SCRIPT_IN)
    chunks = split_into_chunks(text)
    print(f"     {len(text)} chars -> {len(chunks)} chunks")

    # 2. Load XTTS v2 (one-time, ~30 sec)
    print("[2/5] Loading XTTS v2 model (downloads ~2 GB on first run)...")
    from TTS.api import TTS
    tts = TTS(model_name="tts_models/multilingual/multi-dataset/xtts_v2", progress_bar=False)
    print("     Model loaded.")

    # 3. Generate per chunk (resumable)
    CHUNKS_DIR.mkdir(exist_ok=True)
    print(f"[3/5] Generating {len(chunks)} chunks in your cloned voice...")
    print(f"     ETA: ~{len(chunks) * 8 // 60} min on CPU (varies)")

    import time
    start = time.time()
    for i, chunk in enumerate(chunks):
        chunk_file = CHUNKS_DIR / f"chunk_{i:04d}.wav"
        if chunk_file.exists():
            continue
        try:
            tts.tts_to_file(
                text=chunk,
                speaker_wav=str(VOICE_REF),
                language=LANGUAGE,
                file_path=str(chunk_file),
                split_sentences=False,
            )
            elapsed = time.time() - start
            done = i + 1
            avg = elapsed / done
            remaining = avg * (len(chunks) - done)
            if done % 5 == 0 or done == len(chunks):
                print(f"     {done}/{len(chunks)} done | "
                      f"{elapsed/60:.1f} min elapsed, ~{remaining/60:.1f} min left")
        except Exception as e:
            safe = chunk[:60].encode("ascii", "replace").decode()
            print(f"     ERROR on chunk {i}: {e}")
            print(f"     Text: {safe}...")
            raise

    # 4. Concatenate WAV chunks via ffmpeg
    print("[4/5] Concatenating chunks...")
    chunk_files = sorted(CHUNKS_DIR.glob("chunk_*.wav"))
    concat_list = CHUNKS_DIR / "concat_list.txt"
    concat_list.write_text(
        "\n".join(f"file '{f.as_posix()}'" for f in chunk_files),
        encoding="utf-8"
    )
    subprocess.run([
        "ffmpeg", "-y", "-f", "concat", "-safe", "0",
        "-i", str(concat_list),
        "-c", "copy",
        str(RAW_WAV),
    ], check=True, capture_output=True)
    print(f"     Combined: {RAW_WAV.stat().st_size / 1024 / 1024:.1f} MB")

    # 5. Speed-adjust + mux
    print("[5/5] Speed-adjusting + muxing video...")
    vid_dur = probe_duration(VIDEO_IN)
    tts_dur = probe_duration(RAW_WAV)
    factor = tts_dur / vid_dur
    print(f"     Video: {vid_dur/60:.1f} min, TTS: {tts_dur/60:.1f} min, factor: {factor:.3f}x")
    atempo = build_atempo_chain(factor)

    subprocess.run([
        "ffmpeg", "-y",
        "-i", str(VIDEO_IN),
        "-i", str(RAW_WAV),
        "-map", "0:v:0",
        "-map", "1:a:0",
        "-c:v", "copy",
        "-af", atempo,
        "-c:a", "aac", "-b:a", "192k",
        "-t", str(vid_dur),
        str(VIDEO_OUT),
    ], check=True)
    print(f"\nDone! {VIDEO_OUT}")
    print(f"File size: {VIDEO_OUT.stat().st_size / 1024 / 1024:.1f} MB")


if __name__ == "__main__":
    main()
