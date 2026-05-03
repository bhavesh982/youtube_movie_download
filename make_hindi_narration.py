import argparse
import os
import subprocess
import sys
from pathlib import Path

from prepare_hindi_narration import GENRES
from tts_compare import load_local_env


SCRIPT_DIR = Path(__file__).resolve().parent
VOICE_MAP = {
    "female": "hi-IN-SwaraNeural",
    "male": "hi-IN-MadhurNeural",
}
PREFERRED_OLLAMA_MODELS = [
    "qwen2.5:7b",
    "qwen2.5:latest",
    "llama3.1:8b",
    "llama3.1:latest",
    "gemma3:4b",
    "gemma3:latest",
]


def is_url(value: str) -> bool:
    lowered = value.lower()
    return lowered.startswith("http://") or lowered.startswith("https://")


def run_capture(command: list[str]) -> str:
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        return ""
    return result.stdout


def available_ollama_models() -> set[str]:
    output = run_capture(["ollama", "list"])
    models: set[str] = set()
    for line in output.splitlines()[1:]:
        parts = line.split()
        if parts:
            models.add(parts[0])
    return models


def choose_engine(engine: str, ollama_model: str | None) -> tuple[str, str | None]:
    if engine != "auto":
        return engine, ollama_model

    models = available_ollama_models()
    for model in PREFERRED_OLLAMA_MODELS:
        if model in models:
            return "ollama", model

    if os.environ.get("SARVAM_API_KEY") or os.environ.get("SARVAM_API_SUBSCRIPTION_KEY"):
        return "sarvam", None

    raise RuntimeError(
        "No translation engine is ready. Either set SARVAM_API_KEY in .env, "
        "or run `ollama pull qwen2.5:7b` and pass --engine ollama."
    )


def shell_join(command: list[str]) -> str:
    return " ".join(f'"{part}"' if " " in part else part for part in command)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Simple video to Hindi narration maker. It creates Hindi narration text, "
            "Hindi SRT captions, Edge TTS audio, and a dubbed MP4."
        )
    )
    parser.add_argument("source", help="YouTube URL or local video file")
    parser.add_argument("--caption-file", type=Path, help="Required when source is a local video file.")
    parser.add_argument("--download-dir", type=Path, default=Path("downloads"))
    parser.add_argument("--output-dir", type=Path, default=Path("dub_outputs"))
    parser.add_argument("--caption-lang", default="en")
    parser.add_argument("--whisper-fallback", action="store_true")
    parser.add_argument("--whisper-model", default="small")
    parser.add_argument("--whisper-language")
    parser.add_argument("--limit", type=int, help="Use first N narration chunks for a quick preview.")
    parser.add_argument("--preview-seconds", type=float)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--open-output", action="store_true")
    parser.add_argument("--show-command", action="store_true", help="Print the underlying pipeline command and exit.")

    parser.add_argument(
        "--engine",
        choices=["auto", "sarvam", "ollama", "translate"],
        default="auto",
        help="Script translation/adaptation engine. Default auto prefers local qwen2.5 if installed, then Sarvam.",
    )
    parser.add_argument("--ollama-model", help="Example: qwen2.5:7b")
    parser.add_argument("--genre", choices=GENRES, default="auto")
    parser.add_argument("--style", choices=["hinglish", "natural-hindi"], default="hinglish")
    parser.add_argument("--tense", choices=["past", "present", "auto"], default="past")
    parser.add_argument("--voice", choices=["female", "male"], default="female")
    parser.add_argument("--edge-rate", default="+8%")
    parser.add_argument("--max-gap-seconds", type=float, default=1.0)
    return parser


def main() -> None:
    load_local_env()
    parser = build_parser()
    args = parser.parse_args()

    source = args.source.strip()
    command = [
        sys.executable,
        str(SCRIPT_DIR / "dub_youtube_hindi.py"),
    ]

    if is_url(source):
        command.append(source)
    else:
        video_path = Path(source).resolve()
        if not video_path.exists():
            raise FileNotFoundError(video_path)
        if not args.caption_file:
            parser.error("--caption-file is required when source is a local video file.")
        caption_path = args.caption_file.resolve()
        if not caption_path.exists():
            raise FileNotFoundError(caption_path)
        command.extend(["--video-file", str(video_path), "--caption-file", str(caption_path)])

    engine, ollama_model = choose_engine(args.engine, args.ollama_model)
    if engine == "ollama" and not ollama_model:
        raise RuntimeError("Pass --ollama-model, for example: --ollama-model qwen2.5:7b")
    if engine == "ollama" and not args.show_command:
        models = available_ollama_models()
        if str(ollama_model) not in models:
            raise RuntimeError(
                f"Ollama model '{ollama_model}' is not installed. "
                f"Run: ollama pull {ollama_model}"
            )

    if engine == "sarvam":
        command.extend(["--text-engine", "sarvam-chat", "--curation-provider", "sarvam"])
    elif engine == "ollama":
        command.extend(
            [
                "--text-engine",
                "ollama",
                "--ollama-model",
                str(ollama_model),
                "--curation-provider",
                "ollama",
            ]
        )
    elif engine == "translate":
        command.extend(["--text-engine", "translate", "--no-curation-pass", "--curation-provider", "none"])

    command.extend(
        [
            "--download-dir",
            str(args.download_dir),
            "--output-dir",
            str(args.output_dir),
            "--caption-lang",
            args.caption_lang,
            "--whisper-model",
            args.whisper_model,
            "--tts-provider",
            "edge",
            "--edge-voice",
            VOICE_MAP[args.voice],
            "--edge-rate",
            args.edge_rate,
            "--clip-fit",
            "natural",
            "--max-gap-seconds",
            str(args.max_gap_seconds),
            "--narration-style",
            args.style,
            "--narration-tense",
            args.tense,
            "--genre",
            args.genre,
        ]
    )

    if args.whisper_fallback:
        command.append("--whisper-fallback")
    if args.whisper_language:
        command.extend(["--whisper-language", args.whisper_language])
    if args.limit:
        command.extend(["--limit", str(args.limit)])
    if args.preview_seconds:
        command.extend(["--preview-seconds", str(args.preview_seconds)])
    if args.overwrite:
        command.append("--overwrite")
    if args.open_output:
        command.append("--open-output")

    print(f"Engine: {engine}" + (f" ({ollama_model})" if ollama_model else ""))
    print(f"Voice: {VOICE_MAP[args.voice]} at {args.edge_rate}")
    print(f"\n$ {shell_join(command)}")
    if args.show_command:
        return

    result = subprocess.run(command)
    if result.returncode != 0:
        raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
