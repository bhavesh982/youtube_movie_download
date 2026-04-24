import argparse
import glob
import os
from pathlib import Path
from typing import Optional

import yt_dlp


def format_timestamp(seconds: float) -> str:
    if seconds < 0:
        seconds = 0
    milliseconds = int(round(seconds * 1000))
    hours = milliseconds // 3_600_000
    minutes = (milliseconds % 3_600_000) // 60_000
    secs = (milliseconds % 60_000) // 1000
    millis = milliseconds % 1000
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def write_srt(segments, output_path: Path) -> None:
    with output_path.open("w", encoding="utf-8") as f:
        for idx, seg in enumerate(segments, start=1):
            f.write(f"{idx}\n")
            f.write(
                f"{format_timestamp(seg.start)} --> {format_timestamp(seg.end)}\n"
            )
            text = seg.text.strip()
            f.write(f"{text}\n\n")


def find_caption_for_video(video_id: str, output_dir: Path) -> Optional[Path]:
    # yt-dlp can create captions like: Title [id].en.srt or Title [id].srt
    patterns = [
        str(output_dir / f"*[{video_id}]*.srt"),
        str(output_dir / f"*{video_id}*.srt"),
    ]
    for pattern in patterns:
        matches = glob.glob(pattern)
        if matches:
            return Path(sorted(matches)[0])
    return None


def download_video_and_captions(url: str, output_dir: Path, lang: str) -> tuple[Path, str, Optional[Path]]:
    output_dir.mkdir(parents=True, exist_ok=True)

    ydl_opts = {
        "format": "bv*[ext=mp4]+ba[ext=m4a]/b[ext=mp4]/best",
        "merge_output_format": "mp4",
        "outtmpl": str(output_dir / "%(title).180B [%(id)s].%(ext)s"),
        "noplaylist": True,
        "writesubtitles": True,
        "writeautomaticsub": True,
        "subtitleslangs": [lang, "en"],
        "subtitlesformat": "srt",
        "quiet": False,
        "ignoreerrors": False,
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        video_id = info.get("id", "")
        video_path = Path(ydl.prepare_filename(info))

    # If the downloaded extension differs, resolve final file path.
    if not video_path.exists():
        candidates = sorted(output_dir.glob(f"*[{video_id}].mp4")) if video_id else []
        if candidates:
            video_path = candidates[0]

    caption_path = find_caption_for_video(video_id, output_dir)
    return video_path, video_id, caption_path


def transcribe_with_whisper(video_path: Path, output_dir: Path, model_size: str, language: Optional[str]) -> Path:
    try:
        from faster_whisper import WhisperModel
    except Exception as exc:
        raise RuntimeError(
            "faster-whisper is not installed. Install dependencies first: pip install -r requirements.txt"
        ) from exc

    output_dir.mkdir(parents=True, exist_ok=True)
    srt_path = output_dir / f"{video_path.stem}.whisper.srt"

    print(f"Transcribing audio with faster-whisper model='{model_size}'...")
    model = WhisperModel(model_size, device="auto", compute_type="auto")
    segments, info = model.transcribe(
        str(video_path),
        language=language,
        beam_size=5,
        vad_filter=True,
    )
    segments = list(segments)
    write_srt(segments, srt_path)
    print(f"Whisper language detected: {info.language} (prob={info.language_probability:.2f})")
    return srt_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Download a YouTube video in MP4 and fetch captions. "
            "If YouTube captions are missing, it can transcribe audio with Whisper."
        )
    )
    parser.add_argument("url", help="YouTube video URL")
    parser.add_argument(
        "--output-dir",
        default="downloads",
        help="Folder to save downloaded files and subtitles (default: downloads)",
    )
    parser.add_argument(
        "--caption-lang",
        default="en",
        help="Preferred YouTube caption language code (default: en)",
    )
    parser.add_argument(
        "--whisper-fallback",
        action="store_true",
        help="Run audio transcription if YouTube captions are unavailable",
    )
    parser.add_argument(
        "--whisper-model",
        default="small",
        help="Whisper model size (tiny/base/small/medium/large-v3). Default: small",
    )
    parser.add_argument(
        "--whisper-language",
        default=None,
        help="Force Whisper language code (e.g. en, hi). Default: auto-detect",
    )

    args = parser.parse_args()

    url = args.url.strip()
    output_dir = Path(args.output_dir).resolve()

    print("Downloading video and available YouTube captions...")
    video_path, video_id, caption_path = download_video_and_captions(
        url=url,
        output_dir=output_dir,
        lang=args.caption_lang,
    )

    if not video_path.exists():
        raise FileNotFoundError(
            f"Video download did not produce a readable file. Video ID: {video_id}"
        )

    print(f"Video saved: {video_path}")

    if caption_path and caption_path.exists():
        print(f"YouTube captions saved: {caption_path}")
        return

    print("No YouTube captions found.")
    if args.whisper_fallback:
        whisper_srt = transcribe_with_whisper(
            video_path=video_path,
            output_dir=output_dir,
            model_size=args.whisper_model,
            language=args.whisper_language,
        )
        print(f"Whisper captions saved: {whisper_srt}")
    else:
        print("Tip: rerun with --whisper-fallback to generate captions from audio.")


if __name__ == "__main__":
    main()
