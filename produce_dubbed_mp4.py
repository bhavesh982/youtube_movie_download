"""
Produces a dubbed MP4 using Sarvam bulbul:v3 (natural Hindi voice):
  - Cleans script into proper sentence chunks (no mid-word breaks)
  - Calls Sarvam TTS per chunk, concatenates WAV audio
  - Speed-adjusts to exactly match video duration
  - Muxes into MP4 replacing original audio entirely
"""
import base64
import json
import os
import re
import subprocess
import time
import urllib.request
from pathlib import Path

BASE = Path(__file__).parent
DOWNLOADS = BASE / "downloads"

VIDEO_IN   = DOWNLOADS / "Is LADKI Ke Andar Aaya SHAITAN ｜ Movie Explain in Hindi⧸Urdu ｜ The Movie Explainer [abNG-Hra9L8].webm"
SCRIPT_IN  = DOWNLOADS / "Is LADKI Ke Andar Aaya SHAITAN ｜ Movie Explain in Hindi⧸Urdu ｜ The Movie Explainer [abNG-Hra9L8].hi-orig.scary-script.txt"
CHUNKS_DIR = DOWNLOADS / "sarvam_chunks"
CONCAT_WAV = DOWNLOADS / "shaitan_elevenlabs_raw.mp3"
VIDEO_OUT  = DOWNLOADS / "shaitan_dubbed_v2.mp4"

MAX_CHARS = 1400


def load_env():
    env_file = BASE / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip().strip("'\"")
            if k and k not in os.environ:
                os.environ[k] = v


def clean_script(path: Path) -> str:
    """Read script, remove TITLE line, collapse whitespace into clean sentences."""
    raw = path.read_text(encoding="utf-8")
    lines = []
    for line in raw.splitlines():
        line = line.strip()
        if line.startswith("TITLE:") or not line:
            continue
        lines.append(line)
    # Join lines into one block, then normalize spaces
    text = " ".join(lines)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def split_into_chunks(text: str, max_chars: int = MAX_CHARS) -> list[str]:
    """Split on sentence boundaries (।.?!) keeping chunks under max_chars."""
    # Split at sentence-ending punctuation, keeping the delimiter
    sentences = re.split(r"(?<=[।.?!])\s+", text)
    chunks = []
    current = ""
    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        # If a single sentence is too long, split it at commas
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


async def generate_edge_tts(text: str, out: Path):
    import edge_tts
    # hi-IN-MadhurNeural: natural male Hindi, good intonation
    communicate = edge_tts.Communicate(text, "hi-IN-MadhurNeural", rate="+0%", pitch="-5Hz")
    await communicate.save(str(out))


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
    load_env()

    # 1. Clean script — join all lines into clean continuous prose, no bad newlines
    print("[1/4] Cleaning script...")
    text = clean_script(SCRIPT_IN)
    print(f"     {len(text)} chars, {len(text.split())} words")

    # 2. Generate TTS as one clean audio file (edge-tts handles chunking internally)
    RAW_MP3 = DOWNLOADS / "shaitan_edge_raw.mp3"
    if RAW_MP3.exists():
        print(f"[2/4] TTS audio exists ({RAW_MP3.name}), skipping. Delete to regenerate.")
    else:
        print("[2/4] Generating edge-tts audio (hi-IN-MadhurNeural)...")
        import asyncio
        asyncio.run(generate_edge_tts(text, RAW_MP3))
        print(f"     Saved: {RAW_MP3}")

    # Update CONCAT_WAV to point at edge-tts output
    actual_audio = RAW_MP3

    # 3. Calculate speed factor
    print("[3/4] Calculating speed adjustment...")
    vid_dur = probe_duration(VIDEO_IN)
    tts_dur = probe_duration(actual_audio)
    factor = tts_dur / vid_dur
    print(f"     Video: {vid_dur:.1f}s ({vid_dur/60:.1f} min)")
    print(f"     TTS:   {tts_dur:.1f}s ({tts_dur/60:.1f} min)")
    print(f"     Speed factor: {factor:.3f}x")
    atempo = build_atempo_chain(factor)

    # 4. Mux: copy AV1 video + speed-adjusted TTS, no original audio
    print("[4/4] Muxing (no original audio)...")
    cmd = [
        "ffmpeg", "-y",
        "-i", str(VIDEO_IN),
        "-i", str(actual_audio),
        "-map", "0:v:0",
        "-map", "1:a:0",
        "-c:v", "copy",
        "-af", atempo,
        "-c:a", "aac", "-b:a", "192k",
        "-t", str(vid_dur),
        str(VIDEO_OUT)
    ]
    subprocess.run(cmd, check=True)
    print(f"\nDone! {VIDEO_OUT}")
    print(f"File size: {VIDEO_OUT.stat().st_size / 1024 / 1024:.1f} MB")


if __name__ == "__main__":
    main()
