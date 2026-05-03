import argparse
import glob
from pathlib import Path
from typing import Callable, Optional

import yt_dlp


VIDEO_SUFFIXES = {".mp4", ".mkv", ".webm", ".mov", ".m4v"}
OUTPUT_TEMPLATE = "%(title).180B [%(id)s].%(ext)s"
LogFn = Callable[[str], None]
ProgressFn = Callable[[dict], None]


def emit(message: str, logger: Optional[LogFn] = None) -> None:
    if logger:
        logger(str(message))
    else:
        print(message)


class ForwardLogger:
    def __init__(self, logger: LogFn):
        self.logger = logger

    def debug(self, message: str) -> None:
        if message and message.strip():
            self.logger(message)

    def warning(self, message: str) -> None:
        if message and message.strip():
            self.logger(f"WARNING: {message}")

    def error(self, message: str) -> None:
        if message and message.strip():
            self.logger(f"ERROR: {message}")


def human_bytes(value: Optional[float]) -> str:
    if value is None:
        return "?"
    units = ["B", "KiB", "MiB", "GiB", "TiB"]
    size = float(value)
    idx = 0
    while size >= 1024 and idx < len(units) - 1:
        size /= 1024
        idx += 1
    return f"{size:.1f} {units[idx]}" if idx else f"{int(size)} {units[idx]}"


def human_eta(seconds: Optional[float]) -> str:
    if seconds is None:
        return "?"
    seconds = max(0, int(seconds))
    minutes, secs = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours:d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def make_progress_hook(
    logger: Optional[LogFn] = None,
    progress_callback: Optional[ProgressFn] = None,
) -> Callable[[dict], None]:
    last_log_time = {"value": 0.0}

    def hook(data: dict) -> None:
        if progress_callback:
            progress_callback(data)

        if not logger:
            return

        status = data.get("status")
        if status == "downloading":
            current_time = data.get("elapsed") or 0.0
            if current_time - last_log_time["value"] < 0.75:
                return
            last_log_time["value"] = current_time

            downloaded = data.get("downloaded_bytes") or 0
            total = data.get("total_bytes") or data.get("total_bytes_estimate")
            percent = (downloaded / total * 100) if total else None
            speed = human_bytes(data.get("speed"))
            eta = human_eta(data.get("eta"))
            total_text = human_bytes(total) if total else "?"
            percent_text = f"{percent:6.2f}%" if percent is not None else "   ?  "
            logger(
                f"[download] {percent_text} of {total_text} "
                f"at {speed}/s ETA {eta}"
            )
        elif status == "finished":
            filename = data.get("filename") or "downloaded file"
            logger(f"[download] finished: {filename}")

    return hook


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


def find_downloaded_video(video_id: str, output_dir: Path, prepared_path: Path) -> Path:
    if prepared_path.exists() and prepared_path.suffix.lower() in VIDEO_SUFFIXES:
        return prepared_path

    candidates = []
    if video_id:
        candidates = [
            path
            for path in output_dir.glob(f"*[{video_id}].*")
            if path.suffix.lower() in VIDEO_SUFFIXES
        ]

    if candidates:
        return sorted(candidates, key=lambda path: path.stat().st_mtime, reverse=True)[0]

    return prepared_path


def download_video_best_quality(
    url: str,
    output_dir: Path,
    logger: Optional[LogFn] = None,
    progress_callback: Optional[ProgressFn] = None,
) -> tuple[Path, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    last_error: Exception | None = None

    for fmt in ("bv*+ba/b", "best"):
        emit(f"$ yt-dlp --format {fmt} {url}", logger)
        ydl_opts = {
            "format": fmt,
            "outtmpl": str(output_dir / OUTPUT_TEMPLATE),
            "noplaylist": True,
            "quiet": False,
            "ignoreerrors": False,
            "noprogress": logger is not None,
            "progress_hooks": [make_progress_hook(logger, progress_callback)],
        }
        if logger:
            ydl_opts["logger"] = ForwardLogger(logger)

        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(url, download=True)
                video_id = info.get("id", "")
                prepared_path = Path(ydl.prepare_filename(info))
            video_path = find_downloaded_video(video_id, output_dir, prepared_path)
            emit(f"Video saved: {video_path}", logger)
            return video_path, video_id
        except Exception as exc:
            last_error = exc
            emit(f"Video download with format '{fmt}' failed: {exc}", logger)

    if last_error:
        raise last_error
    raise RuntimeError("Video download failed.")


def download_captions_only(
    url: str,
    output_dir: Path,
    video_id: str,
    lang: str,
    logger: Optional[LogFn] = None,
) -> Optional[Path]:
    langs = list(dict.fromkeys([lang, "en"]))
    emit(f"$ yt-dlp --skip-download --write-subs --write-auto-subs --sub-langs {','.join(langs)} {url}", logger)
    ydl_opts = {
        "skip_download": True,
        "outtmpl": str(output_dir / OUTPUT_TEMPLATE),
        "noplaylist": True,
        "writesubtitles": True,
        "writeautomaticsub": True,
        "subtitleslangs": langs,
        "subtitlesformat": "srt",
        "quiet": False,
        "ignoreerrors": True,
        "noprogress": logger is not None,
    }
    if logger:
        ydl_opts["logger"] = ForwardLogger(logger)

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.extract_info(url, download=True)
    except Exception as exc:
        emit(f"Caption download failed; continuing with video only: {exc}", logger)

    caption_path = find_caption_for_video(video_id, output_dir)
    if caption_path:
        emit(f"Captions saved: {caption_path}", logger)
    else:
        emit("No captions were found. Continuing with video only.", logger)
    return caption_path


def download_video_and_captions(
    url: str,
    output_dir: Path,
    lang: str,
    logger: Optional[LogFn] = None,
    progress_callback: Optional[ProgressFn] = None,
) -> tuple[Path, str, Optional[Path]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    video_path, video_id = download_video_best_quality(url, output_dir, logger, progress_callback)
    caption_path = download_captions_only(url, output_dir, video_id, lang, logger)
    return video_path, video_id, caption_path


def transcribe_with_whisper(
    video_path: Path,
    output_dir: Path,
    model_size: str,
    language: Optional[str],
    logger: Optional[LogFn] = None,
) -> Path:
    try:
        from faster_whisper import WhisperModel
    except Exception as exc:
        raise RuntimeError(
            "faster-whisper is not installed. Install dependencies first: pip install -r requirements.txt"
        ) from exc

    output_dir.mkdir(parents=True, exist_ok=True)
    srt_path = output_dir / f"{video_path.stem}.whisper.srt"

    emit(f"Transcribing audio with faster-whisper model='{model_size}'...", logger)
    model = WhisperModel(model_size, device="auto", compute_type="auto")
    segments, info = model.transcribe(
        str(video_path),
        language=language,
        beam_size=5,
        vad_filter=True,
    )
    segments = list(segments)
    write_srt(segments, srt_path)
    emit(f"Whisper language detected: {info.language} (prob={info.language_probability:.2f})", logger)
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
