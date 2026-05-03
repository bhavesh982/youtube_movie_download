import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from tts_compare import load_local_env, provider_list
from prepare_hindi_narration import GENRES


SCRIPT_DIR = Path(__file__).resolve().parent
TTS_PROVIDERS = ["edge", "sarvam", "elevenlabs", "both", "all"]
MUX_PROVIDERS = ["edge", "sarvam", "elevenlabs"]


def run_command(command: list[str]) -> None:
    printable = " ".join(f'"{part}"' if " " in part else part for part in command)
    print(f"\n$ {printable}")
    result = subprocess.run(command)
    if result.returncode != 0:
        raise RuntimeError(f"Command failed with exit code {result.returncode}: {printable}")


def run_capture(command: list[str]) -> str:
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"Command failed: {' '.join(command)}\n"
            f"STDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
        )
    return result.stdout.strip()


def safe_exists(path: Path) -> Path:
    path = path.resolve()
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def is_generated_caption(path: Path) -> bool:
    name = path.name.lower()
    generated_markers = [
        ".hi.narration.",
        ".paraphrased.",
        ".paraphrase-cache.",
        ".narration-cache.",
    ]
    return any(marker in name for marker in generated_markers)


def find_source_caption(video_id: str, output_dir: Path, lang: str) -> Path | None:
    if not video_id:
        return None

    candidates = [
        path
        for path in output_dir.glob(f"*[{video_id}]*.srt")
        if not is_generated_caption(path)
    ]
    if not candidates:
        return None

    preferred_suffixes = [f".{lang}.srt", f".{lang.lower()}.srt", ".whisper.srt"]
    for suffix in preferred_suffixes:
        matches = [path for path in candidates if path.name.lower().endswith(suffix.lower())]
        if matches:
            return sorted(matches, key=lambda path: (len(path.name), path.name))[0]

    return sorted(candidates, key=lambda path: (len(path.name), path.name))[0]


def default_timeline_path(caption_path: Path) -> Path:
    return caption_path.with_name(f"{caption_path.stem}.hi.narration.timeline.json")


def default_srt_path(caption_path: Path) -> Path:
    return caption_path.with_name(f"{caption_path.stem}.hi.narration.srt")


def default_cache_path(caption_path: Path) -> Path:
    return caption_path.with_name(f"{caption_path.stem}.hi.narration-cache.json")


def ffprobe_duration(path: Path) -> float:
    output = run_capture(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
        ]
    )
    return float(output)


def mux_video_audio(
    video_path: Path,
    audio_path: Path,
    output_path: Path,
    overwrite: bool,
    preview_seconds: float | None,
) -> None:
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"{output_path} exists. Use --overwrite to replace it.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    command = ["ffmpeg", "-y" if overwrite else "-n", "-i", str(video_path), "-i", str(audio_path)]
    if preview_seconds:
        command.extend(["-t", f"{preview_seconds:.3f}"])
    command.extend(
        [
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-shortest",
            str(output_path),
        ]
    )
    run_command(command)


def write_run_manifest(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def import_downloader():
    try:
        from yt_movie_downloader import download_video_and_captions, transcribe_with_whisper
    except ModuleNotFoundError as exc:
        if exc.name == "yt_dlp":
            raise RuntimeError(
                "yt-dlp is not installed. Run: pip install -r requirements.txt"
            ) from exc
        raise
    return download_video_and_captions, transcribe_with_whisper


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="End-to-end YouTube to Hindi/Hinglish dubbed video."
    )
    parser.add_argument("url", nargs="?", help="YouTube video URL")
    parser.add_argument("--video-file", type=Path, help="Use an existing local video instead of downloading.")
    parser.add_argument("--caption-file", type=Path, help="Use an existing source SRT instead of downloading captions.")
    parser.add_argument("--download-dir", type=Path, default=Path("downloads"))
    parser.add_argument("--output-dir", type=Path, default=Path("dub_outputs"))
    parser.add_argument("--caption-lang", default="en")
    parser.add_argument("--whisper-fallback", action="store_true")
    parser.add_argument("--whisper-model", default="small")
    parser.add_argument("--whisper-language")
    parser.add_argument("--limit", type=int, help="Process only the first N narration chunks for a cheap preview.")
    parser.add_argument("--preview-seconds", type=float, help="Trim final muxed video to this many seconds.")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--open-output", action="store_true")

    parser.add_argument("--text-engine", choices=["sarvam-chat", "ollama", "translate"], default="sarvam-chat")
    parser.add_argument("--chat-model", default="sarvam-m")
    parser.add_argument("--chat-temperature", type=float, default=0.25)
    parser.add_argument("--chat-reasoning-effort", choices=["low", "medium", "high"], default="low")
    parser.add_argument(
        "--curation-pass",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run a second LLM pass to simplify and fact-check narration before TTS.",
    )
    parser.add_argument("--curation-provider", choices=["sarvam", "ollama", "none"], default="sarvam")
    parser.add_argument("--curation-model", help="Model for --curation-provider ollama, for example llama3.1.")
    parser.add_argument("--ollama-model", help="Model for --text-engine ollama or Ollama curation, for example llama3.1.")
    parser.add_argument("--ollama-url", default="http://localhost:11434/api/generate")
    parser.add_argument("--target-hindi-words-per-second", type=float, default=2.9)
    parser.add_argument("--min-chunk-seconds", type=float, default=10.0)
    parser.add_argument("--max-chunk-seconds", type=float, default=18.0)
    parser.add_argument("--max-chunk-words", type=int, default=70)
    parser.add_argument("--narration-style", choices=["hinglish", "natural-hindi"], default="hinglish")
    parser.add_argument("--narration-tense", choices=["auto", "past", "present"], default="auto")
    parser.add_argument("--genre", choices=GENRES, default="auto")

    parser.add_argument("--tts-provider", choices=TTS_PROVIDERS, default="edge")
    parser.add_argument(
        "--mux-provider",
        choices=MUX_PROVIDERS,
        help="Which generated TTS provider track to mux into the final video. Defaults to the first requested provider.",
    )
    parser.add_argument("--sarvam-model", default="bulbul:v3")
    parser.add_argument("--sarvam-speaker", default="shubh")
    parser.add_argument("--sarvam-pace", type=float, default=1.05)
    parser.add_argument("--sarvam-temperature", type=float, default=0.7)
    parser.add_argument("--edge-voice", default="hi-IN-SwaraNeural")
    parser.add_argument("--edge-rate", default="+8%")
    parser.add_argument("--edge-pitch", default="+0Hz")
    parser.add_argument("--edge-volume", default="+0%")
    parser.add_argument("--clip-fit", choices=["pad", "stretch", "trim", "natural"], default="natural")
    parser.add_argument("--max-gap-seconds", type=float, default=1.0)
    return parser


def main() -> None:
    loaded_env = load_local_env()
    parser = build_parser()
    args = parser.parse_args()

    if not args.url and not (args.video_file and args.caption_file):
        parser.error("Provide a YouTube URL, or both --video-file and --caption-file.")

    download_dir = args.download_dir.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    for env_file in loaded_env:
        print(f"Loaded env file: {env_file}")

    if args.video_file and args.caption_file:
        video_path = safe_exists(args.video_file)
        caption_path = safe_exists(args.caption_file)
        video_id = ""
    else:
        download_video_and_captions, transcribe_with_whisper = import_downloader()
        print("Downloading video and captions...")
        video_path, video_id, _caption_path = download_video_and_captions(
            url=args.url.strip(),
            output_dir=download_dir,
            lang=args.caption_lang,
        )
        video_path = safe_exists(video_path)
        caption_path = find_source_caption(video_id, download_dir, args.caption_lang)

        if not caption_path:
            if not args.whisper_fallback:
                raise RuntimeError("No source captions found. Rerun with --whisper-fallback.")
            caption_path = transcribe_with_whisper(
                video_path=video_path,
                output_dir=download_dir,
                model_size=args.whisper_model,
                language=args.whisper_language,
            )
        caption_path = safe_exists(caption_path)

    print(f"Video: {video_path}")
    print(f"Source captions: {caption_path}")

    timeline_path = default_timeline_path(caption_path).resolve()
    narration_srt_path = default_srt_path(caption_path).resolve()
    cache_path = default_cache_path(caption_path).resolve()

    prepare_command = [
        sys.executable,
        str(SCRIPT_DIR / "prepare_hindi_narration.py"),
        str(caption_path),
        "--output-json",
        str(timeline_path),
        "--output-srt",
        str(narration_srt_path),
        "--cache-file",
        str(cache_path),
        "--text-engine",
        args.text_engine,
        "--chat-model",
        args.chat_model,
        "--chat-temperature",
        str(args.chat_temperature),
        "--chat-reasoning-effort",
        args.chat_reasoning_effort,
        "--curation-pass" if args.curation_pass else "--no-curation-pass",
        "--curation-provider",
        args.curation_provider,
        "--target-hindi-words-per-second",
        str(args.target_hindi_words_per_second),
        "--min-chunk-seconds",
        str(args.min_chunk_seconds),
        "--max-chunk-seconds",
        str(args.max_chunk_seconds),
        "--max-chunk-words",
        str(args.max_chunk_words),
        "--max-gap-seconds",
        str(args.max_gap_seconds),
        "--narration-style",
        args.narration_style,
        "--narration-tense",
        args.narration_tense,
        "--genre",
        args.genre,
    ]
    if args.curation_model:
        prepare_command.extend(["--curation-model", args.curation_model])
    if args.ollama_model:
        prepare_command.extend(["--ollama-model", args.ollama_model])
    if args.ollama_url:
        prepare_command.extend(["--ollama-url", args.ollama_url])
    if args.limit:
        prepare_command.extend(["--limit", str(args.limit)])
    if args.overwrite:
        prepare_command.append("--overwrite")
    run_command(prepare_command)

    tts_command = [
        sys.executable,
        str(SCRIPT_DIR / "tts_compare.py"),
        str(timeline_path),
        "--provider",
        args.tts_provider,
        "--output-dir",
        str(output_dir),
        "--sarvam-model",
        args.sarvam_model,
        "--sarvam-speaker",
        args.sarvam_speaker,
        "--sarvam-pace",
        str(args.sarvam_pace),
        "--sarvam-temperature",
        str(args.sarvam_temperature),
        "--edge-voice",
        args.edge_voice,
        "--edge-rate",
        args.edge_rate,
        "--edge-pitch",
        args.edge_pitch,
        "--edge-volume",
        args.edge_volume,
        "--clip-fit",
        args.clip_fit,
        "--max-gap-seconds",
        str(args.max_gap_seconds),
    ]
    if args.overwrite:
        tts_command.append("--overwrite")
    run_command(tts_command)

    tts_root = output_dir / timeline_path.stem
    requested_tts_providers = provider_list(args.tts_provider)
    mux_provider = args.mux_provider or requested_tts_providers[0]
    if mux_provider not in requested_tts_providers:
        raise RuntimeError(
            f"--mux-provider {mux_provider} was not generated by --tts-provider {args.tts_provider}."
        )
    audio_path = tts_root / mux_provider / f"{mux_provider}.aligned.mp3"
    audio_path = safe_exists(audio_path)

    final_name = f"{video_path.stem}.hi-hinglish-dub"
    if args.limit:
        final_name += f".preview-{args.limit}"
    final_output = (tts_root / f"{final_name}.mp4").resolve()
    preview_seconds = args.preview_seconds
    if preview_seconds is None and args.limit:
        preview_seconds = ffprobe_duration(audio_path) + 1.0
    mux_video_audio(video_path, audio_path, final_output, args.overwrite, preview_seconds)

    semantic_provider = "ollama" if args.text_engine == "ollama" else "sarvam"
    semantic_api = "generate" if args.text_engine == "ollama" else (
        "translate" if args.text_engine == "translate" else "chat_completions"
    )
    semantic_model = args.ollama_model or (
        "mayura:v1" if args.text_engine == "translate" else args.chat_model
    )

    manifest = {
        "video": str(video_path),
        "source_captions": str(caption_path),
        "hindi_timeline": str(timeline_path),
        "hindi_srt": str(narration_srt_path),
        "tts_audio": str(audio_path),
        "output_video": str(final_output),
        "semantic_adapter": {
            "provider": semantic_provider,
            "api": semantic_api,
            "model": semantic_model,
            "text_engine": args.text_engine,
            "genre": args.genre,
            "narration_tense": args.narration_tense,
            "role": "meaning-preserving Hindi/Hinglish narration rewrite with timing budgets",
        },
        "curation": {
            "enabled": args.curation_pass,
            "provider": args.curation_provider,
            "model": args.ollama_model or args.curation_model,
        },
        "tts": {
            "provider": args.tts_provider,
            "mux_provider": mux_provider,
            "sarvam_model": args.sarvam_model,
            "speaker": args.sarvam_speaker,
            "pace": args.sarvam_pace,
            "edge_voice": args.edge_voice,
            "edge_rate": args.edge_rate,
            "edge_pitch": args.edge_pitch,
            "edge_volume": args.edge_volume,
            "clip_fit": args.clip_fit,
            "max_gap_seconds": args.max_gap_seconds,
        },
    }
    manifest_path = tts_root / "dub_run_manifest.json"
    write_run_manifest(manifest_path, manifest)

    print("\nDone.")
    print(f"Hindi timeline: {timeline_path}")
    print(f"TTS audio: {audio_path}")
    print(f"Dubbed video: {final_output}")
    print(f"Run manifest: {manifest_path}")

    if args.open_output:
        subprocess.Popen(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "Start-Process -FilePath $args[0]",
                str(final_output),
            ]
        )


if __name__ == "__main__":
    main()
