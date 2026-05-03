import argparse
import asyncio
import base64
import json
import os
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any


SARVAM_TTS_URL = "https://api.sarvam.ai/text-to-speech"
ELEVENLABS_TTS_URL = "https://api.elevenlabs.io/v1/text-to-speech/{voice_id}"


def parse_env_value(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        return value[1:-1]
    return value


def load_env_file(path: Path) -> bool:
    if not path.exists():
        return False

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue

        name, value = line.split("=", 1)
        name = name.strip()
        if not name or name in os.environ:
            continue
        os.environ[name] = parse_env_value(value)

    return True


def load_local_env() -> list[Path]:
    script_env = Path(__file__).resolve().parent / ".env"
    cwd_env = Path.cwd() / ".env"
    candidates = [script_env]
    if cwd_env.resolve() != script_env.resolve():
        candidates.append(cwd_env)

    loaded: list[Path] = []
    for path in candidates:
        if load_env_file(path):
            loaded.append(path)
    return loaded


@dataclass
class TimelineCue:
    index: int
    start: str
    end: str
    duration_seconds: float
    text: str
    emotion: str | None = None

    @property
    def start_seconds(self) -> float:
        return timestamp_to_seconds(self.start)

    @property
    def end_seconds(self) -> float:
        return timestamp_to_seconds(self.end)


@dataclass
class ProviderResult:
    name: str
    output_dir: Path
    clips_dir: Path
    aligned_wav: Path | None
    aligned_mp3: Path | None
    manifest_path: Path


def timestamp_to_seconds(value: str) -> float:
    value = value.replace(",", ".")
    hours, minutes, seconds = value.split(":")
    whole_seconds, milliseconds = seconds.split(".")
    return (
        int(hours) * 3600
        + int(minutes) * 60
        + int(whole_seconds)
        + int(milliseconds) / 1000
    )


def load_timeline(path: Path, limit: int | None, start_index: int | None) -> list[TimelineCue]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    cues: list[TimelineCue] = []

    for item in payload:
        index = int(item["index"])
        if start_index and index < start_index:
            continue

        text = (
            item.get("paraphrased_text")
            or item.get("text")
            or item.get("original_text")
            or ""
        ).strip()
        if not text:
            continue

        duration = float(item.get("duration_seconds") or 0)
        if duration <= 0:
            duration = timestamp_to_seconds(item["end"]) - timestamp_to_seconds(item["start"])

        cues.append(
            TimelineCue(
                index=index,
                start=str(item["start"]),
                end=str(item["end"]),
                duration_seconds=max(0.01, duration),
                text=text,
                emotion=item.get("emotion"),
            )
        )

        if limit and len(cues) >= limit:
            break

    if not cues:
        raise ValueError(f"No usable timeline cues found in {path}")
    return cues


def read_env(names: list[str]) -> str | None:
    for name in names:
        value = os.environ.get(name)
        if value:
            return value
    return None


def post_json_bytes(url: str, headers: dict[str, str], payload: dict[str, Any]) -> bytes:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=180) as response:
            return response.read()
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} from {url}: {body}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Could not reach {url}: {exc}") from exc


def synthesize_sarvam(cue: TimelineCue, args: argparse.Namespace) -> bytes:
    api_key = read_env(["SARVAM_API_KEY", "SARVAM_API_SUBSCRIPTION_KEY"])
    if not api_key:
        raise RuntimeError("Set SARVAM_API_KEY before using --provider sarvam/both.")

    payload: dict[str, Any] = {
        "text": cue.text,
        "target_language_code": args.sarvam_language,
        "model": args.sarvam_model,
        "speaker": args.sarvam_speaker,
        "pace": args.sarvam_pace,
        "speech_sample_rate": args.sarvam_sample_rate,
        "output_audio_codec": args.sarvam_codec,
        "temperature": args.sarvam_temperature,
    }
    raw = post_json_bytes(
        SARVAM_TTS_URL,
        headers={
            "api-subscription-key": api_key,
            "Content-Type": "application/json",
        },
        payload=payload,
    )
    data = json.loads(raw.decode("utf-8"))
    audios = data.get("audios") or []
    if not audios:
        raise RuntimeError(f"Sarvam returned no audio for cue {cue.index}.")
    return base64.b64decode(audios[0])


def synthesize_elevenlabs(cue: TimelineCue, args: argparse.Namespace) -> bytes:
    api_key = read_env(["ELEVENLABS_API_KEY", "XI_API_KEY"])
    if not api_key:
        raise RuntimeError("Set ELEVENLABS_API_KEY before using --provider elevenlabs/both.")

    voice_id = args.elevenlabs_voice_id or os.environ.get("ELEVENLABS_VOICE_ID")
    if not voice_id:
        raise RuntimeError(
            "Pass --elevenlabs-voice-id or set ELEVENLABS_VOICE_ID before using ElevenLabs."
        )

    query = urllib.parse.urlencode({"output_format": args.elevenlabs_output_format})
    url = f"{ELEVENLABS_TTS_URL.format(voice_id=urllib.parse.quote(voice_id))}?{query}"

    payload: dict[str, Any] = {
        "text": cue.text,
        "model_id": args.elevenlabs_model,
        "language_code": args.elevenlabs_language,
        "voice_settings": {
            "stability": args.elevenlabs_stability,
            "similarity_boost": args.elevenlabs_similarity_boost,
            "style": args.elevenlabs_style,
            "use_speaker_boost": args.elevenlabs_speaker_boost,
        },
    }
    return post_json_bytes(
        url,
        headers={
            "xi-api-key": api_key,
            "Content-Type": "application/json",
            "Accept": "audio/mpeg",
        },
        payload=payload,
    )


async def edge_tts_bytes(
    text: str,
    voice: str,
    rate: str,
    pitch: str,
    volume: str,
) -> bytes:
    try:
        import edge_tts
    except Exception as exc:
        raise RuntimeError("Install Edge TTS first: pip install edge-tts") from exc

    communicate = edge_tts.Communicate(
        text=text,
        voice=voice,
        rate=rate,
        pitch=pitch,
        volume=volume,
    )
    chunks: list[bytes] = []
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            chunks.append(chunk["data"])
    return b"".join(chunks)


def synthesize_edge(cue: TimelineCue, args: argparse.Namespace) -> bytes:
    return asyncio.run(
        edge_tts_bytes(
            text=cue.text,
            voice=args.edge_voice,
            rate=args.edge_rate,
            pitch=args.edge_pitch,
            volume=args.edge_volume,
        )
    )


def clip_extension(provider: str, args: argparse.Namespace) -> str:
    if provider == "sarvam":
        return "wav" if args.sarvam_codec == "wav" else args.sarvam_codec
    if provider == "edge":
        return "mp3"
    if args.elevenlabs_output_format.startswith("mp3"):
        return "mp3"
    if args.elevenlabs_output_format.startswith("wav"):
        return "wav"
    if args.elevenlabs_output_format.startswith("pcm"):
        return "pcm"
    return "audio"


def synthesize_clip(provider: str, cue: TimelineCue, args: argparse.Namespace) -> bytes:
    if provider == "sarvam":
        return synthesize_sarvam(cue, args)
    if provider == "elevenlabs":
        return synthesize_elevenlabs(cue, args)
    if provider == "edge":
        return synthesize_edge(cue, args)
    raise ValueError(provider)


def generate_provider_clips(
    provider: str,
    cues: list[TimelineCue],
    root_dir: Path,
    args: argparse.Namespace,
) -> tuple[Path, Path, list[dict[str, Any]]]:
    provider_dir = root_dir / provider
    clips_dir = provider_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)

    extension = clip_extension(provider, args)
    manifest: list[dict[str, Any]] = []

    for position, cue in enumerate(cues, start=1):
        clip_path = clips_dir / f"cue_{cue.index:06d}.{extension}"
        if args.dry_run:
            status = "dry-run"
        elif clip_path.exists() and not args.overwrite:
            status = "cached"
        else:
            last_error: Exception | None = None
            for attempt in range(1, args.request_retries + 1):
                try:
                    audio = synthesize_clip(provider, cue, args)
                    last_error = None
                    break
                except Exception as exc:
                    last_error = exc
                    print(
                        f"{provider}: cue {cue.index} attempt "
                        f"{attempt}/{args.request_retries} failed: {exc}"
                    )
                    if attempt < args.request_retries:
                        time.sleep(min(15.0, attempt * 2.0))
            if last_error is not None:
                raise last_error
            clip_path.write_bytes(audio)
            status = "generated"
            if args.sleep_between_requests:
                time.sleep(args.sleep_between_requests)

        manifest.append(
            {
                "index": cue.index,
                "start": cue.start,
                "end": cue.end,
                "duration_seconds": cue.duration_seconds,
                "emotion": cue.emotion,
                "text": cue.text,
                "clip": str(clip_path),
                "status": status,
            }
        )
        print(f"{provider}: {position}/{len(cues)} cue {cue.index} {status}")

    provider_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = provider_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return provider_dir, clips_dir, manifest


def run_command(command: list[str]) -> None:
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"Command failed: {' '.join(command)}\n"
            f"STDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
        )


def ffprobe_duration(path: Path) -> float:
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"ffprobe failed for {path}: {result.stderr}")
    return float(result.stdout.strip())


def atempo_filter(speed_factor: float) -> str:
    factors: list[float] = []
    while speed_factor > 2.0:
        factors.append(2.0)
        speed_factor /= 2.0
    while speed_factor < 0.5:
        factors.append(0.5)
        speed_factor /= 0.5
    factors.append(speed_factor)
    return ",".join(f"atempo={factor:.6f}" for factor in factors)


def make_silence(path: Path, duration: float, sample_rate: int, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        return
    run_command(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"anullsrc=r={sample_rate}:cl=mono",
            "-t",
            f"{duration:.3f}",
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            str(path),
        ]
    )


def process_clip_to_duration(
    input_path: Path,
    output_path: Path,
    target_duration: float,
    sample_rate: int,
    overwrite: bool,
    fit_mode: str,
) -> float:
    if output_path.exists() and not overwrite:
        return ffprobe_duration(output_path)

    source_duration = ffprobe_duration(input_path)
    filters: list[str] = []
    if fit_mode != "natural" and target_duration > 0 and source_duration > 0:
        if fit_mode == "stretch":
            filters.append(atempo_filter(source_duration / target_duration))
        elif source_duration > target_duration:
            filters.append(atempo_filter(source_duration / target_duration))

    if fit_mode == "pad":
        filters.append("apad")

    if fit_mode in {"pad", "stretch"}:
        filters.append(f"atrim=0:{target_duration:.3f}")

    command = [
        "ffmpeg",
        "-y",
        "-i",
        str(input_path),
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
    ]
    if filters:
        filters.append("asetpts=N/SR/TB")
        command.extend(["-filter:a", ",".join(filters)])
    command.append(str(output_path))
    run_command(command)
    return ffprobe_duration(output_path)


def concat_file_line(path: Path) -> str:
    normalized = str(path.resolve()).replace("\\", "/").replace("'", "'\\''")
    return f"file '{normalized}'\n"


def compose_aligned_audio(
    provider: str,
    cues: list[TimelineCue],
    provider_dir: Path,
    clips_dir: Path,
    args: argparse.Namespace,
) -> tuple[Path, Path]:
    segments_dir = provider_dir / "segments"
    segments_dir.mkdir(parents=True, exist_ok=True)

    extension = clip_extension(provider, args)
    segment_paths: list[Path] = []
    timing_report: list[dict[str, Any]] = []
    cursor = 0.0

    for cue in cues:
        gap = max(0.0, cue.start_seconds - cursor)
        if args.max_gap_seconds is not None:
            gap = min(gap, max(0.0, args.max_gap_seconds))
        if gap >= 0.01:
            gap_path = segments_dir / f"gap_before_{cue.index:06d}.wav"
            make_silence(gap_path, gap, args.compose_sample_rate, args.overwrite)
            segment_paths.append(gap_path)

        clip_path = clips_dir / f"cue_{cue.index:06d}.{extension}"
        processed_path = segments_dir / f"cue_{cue.index:06d}.wav"
        processed_duration = process_clip_to_duration(
            clip_path,
            processed_path,
            cue.duration_seconds,
            args.compose_sample_rate,
            args.overwrite,
            args.clip_fit,
        )
        segment_paths.append(processed_path)
        actual_start = cursor + gap
        actual_end = actual_start + processed_duration
        timing_report.append(
            {
                "index": cue.index,
                "scheduled_start": cue.start,
                "scheduled_end": cue.end,
                "scheduled_duration_seconds": round(cue.duration_seconds, 3),
                "actual_start_seconds": round(actual_start, 3),
                "actual_end_seconds": round(actual_end, 3),
                "processed_duration_seconds": round(processed_duration, 3),
                "duration_delta_seconds": round(processed_duration - cue.duration_seconds, 3),
                "inserted_gap_seconds": round(gap, 3),
                "drift_from_scheduled_end_seconds": round(actual_end - cue.end_seconds, 3),
                "emotion": cue.emotion,
                "text": cue.text,
            }
        )
        cursor = actual_end

    concat_list = provider_dir / "concat.txt"
    concat_list.write_text("".join(concat_file_line(path) for path in segment_paths), encoding="utf-8")
    timing_report_path = provider_dir / "timing_report.json"
    timing_report_path.write_text(
        json.dumps(timing_report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    aligned_wav = provider_dir / f"{provider}.aligned.wav"
    aligned_mp3 = provider_dir / f"{provider}.aligned.mp3"
    run_command(
        [
            "ffmpeg",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_list),
            "-c",
            "copy",
            str(aligned_wav),
        ]
    )
    run_command(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(aligned_wav),
            "-codec:a",
            "libmp3lame",
            "-b:a",
            args.mp3_bitrate,
            str(aligned_mp3),
        ]
    )
    return aligned_wav, aligned_mp3


def relative_for_html(path: Path, root: Path) -> str:
    return urllib.parse.quote(str(path.relative_to(root)).replace("\\", "/"))


def write_comparison_html(root_dir: Path, results: list[ProviderResult]) -> Path:
    rows = []
    for result in results:
        if result.aligned_mp3 and result.aligned_mp3.exists():
            audio = (
                f'<audio controls preload="metadata" '
                f'src="{relative_for_html(result.aligned_mp3, root_dir)}"></audio>'
            )
        else:
            audio = "<span>Audio not composed yet</span>"
        rows.append(
            f"""
            <section>
              <h2>{result.name}</h2>
              {audio}
              <p>
                <a href="{relative_for_html(result.manifest_path, root_dir)}">manifest.json</a>
                &nbsp;|&nbsp;
                <a href="{relative_for_html(result.output_dir / "timing_report.json", root_dir)}">timing_report.json</a>
              </p>
            </section>
            """
        )

    html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>TTS Comparison</title>
  <style>
    body {{
      margin: 0;
      font-family: Segoe UI, Tahoma, sans-serif;
      background: #101418;
      color: #eef2f6;
      padding: 24px;
    }}
    main {{
      max-width: 960px;
      margin: 0 auto;
      display: grid;
      gap: 18px;
    }}
    section {{
      border: 1px solid #2d3742;
      border-radius: 8px;
      padding: 16px;
      background: #171d24;
    }}
    h1, h2 {{ margin: 0 0 12px; }}
    audio {{ width: 100%; }}
    a {{ color: #69b7ff; }}
  </style>
</head>
<body>
  <main>
    <h1>TTS Comparison</h1>
    {''.join(rows)}
  </main>
</body>
</html>
"""
    html_path = root_dir / "comparison.html"
    html_path.write_text(html, encoding="utf-8")
    return html_path


def provider_list(value: str) -> list[str]:
    if value == "both":
        return ["sarvam", "elevenlabs"]
    if value == "all":
        return ["edge", "sarvam", "elevenlabs"]
    return [value]


def main() -> None:
    loaded_env_files = load_local_env()

    parser = argparse.ArgumentParser(
        description="Generate side-by-side TTS outputs from a paraphrased timeline JSON."
    )
    parser.add_argument("timeline_json", type=Path, help="Input .paraphrased.timeline.json file")
    parser.add_argument(
        "--provider",
        choices=["edge", "sarvam", "elevenlabs", "both", "all"],
        default="edge",
        help="Which provider output to generate.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("tts_outputs"),
        help="Folder for provider outputs.",
    )
    parser.add_argument("--limit", type=int, help="Generate only the first N usable cues.")
    parser.add_argument("--start-index", type=int, help="Start from this caption index.")
    parser.add_argument("--overwrite", action="store_true", help="Regenerate existing clips/outputs.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Write manifests without calling either TTS API.",
    )
    parser.add_argument(
        "--no-compose",
        action="store_true",
        help="Only generate individual cue clips, not full aligned audio.",
    )
    parser.add_argument(
        "--sleep-between-requests",
        type=float,
        default=0.0,
        help="Optional pause between API calls to reduce rate-limit pressure.",
    )
    parser.add_argument(
        "--request-retries",
        type=int,
        default=5,
        help="Retry transient provider/API failures this many times per cue.",
    )

    parser.add_argument("--sarvam-model", default="bulbul:v3")
    parser.add_argument("--sarvam-language", default="hi-IN")
    parser.add_argument("--sarvam-speaker", default="shubh")
    parser.add_argument("--sarvam-pace", type=float, default=1.05)
    parser.add_argument("--sarvam-temperature", type=float, default=0.6)
    parser.add_argument("--sarvam-sample-rate", type=int, default=24000)
    parser.add_argument("--sarvam-codec", default="wav")

    parser.add_argument("--elevenlabs-model", default="eleven_v3")
    parser.add_argument("--elevenlabs-language", default="hi")
    parser.add_argument("--elevenlabs-voice-id", default=os.environ.get("ELEVENLABS_VOICE_ID"))
    parser.add_argument("--elevenlabs-output-format", default="mp3_44100_128")
    parser.add_argument("--elevenlabs-stability", type=float, default=0.5)
    parser.add_argument("--elevenlabs-similarity-boost", type=float, default=0.8)
    parser.add_argument("--elevenlabs-style", type=float, default=0.35)
    parser.add_argument(
        "--elevenlabs-speaker-boost",
        action=argparse.BooleanOptionalAction,
        default=True,
    )

    parser.add_argument("--edge-voice", default="hi-IN-SwaraNeural")
    parser.add_argument("--edge-rate", default="+8%")
    parser.add_argument("--edge-pitch", default="+0Hz")
    parser.add_argument("--edge-volume", default="+0%")

    parser.add_argument("--compose-sample-rate", type=int, default=24000)
    parser.add_argument("--mp3-bitrate", default="192k")
    parser.add_argument(
        "--clip-fit",
        choices=["pad", "stretch", "trim", "natural"],
        default="natural",
        help=(
            "How to fit generated clips into timeline windows. pad preserves exact "
            "timing with silence, stretch time-stretches speech, trim avoids padding, "
            "natural keeps the TTS speed unchanged."
        ),
    )
    parser.add_argument(
        "--max-gap-seconds",
        type=float,
        default=1.0,
        help="Cap inserted silence before a cue. Useful for continuous narration previews.",
    )
    args = parser.parse_args()

    timeline_path = args.timeline_json.resolve()
    cues = load_timeline(timeline_path, limit=args.limit, start_index=args.start_index)
    root_dir = (args.output_dir / timeline_path.stem).resolve()
    root_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loaded {len(cues)} timeline cues from {timeline_path}")
    print(f"Output root: {root_dir}")
    for env_file in loaded_env_files:
        print(f"Loaded env file: {env_file}")

    results: list[ProviderResult] = []
    for provider in provider_list(args.provider):
        provider_dir, clips_dir, _manifest = generate_provider_clips(
            provider=provider,
            cues=cues,
            root_dir=root_dir,
            args=args,
        )
        manifest_path = provider_dir / "manifest.json"
        aligned_wav = None
        aligned_mp3 = None
        if not args.dry_run and not args.no_compose:
            aligned_wav, aligned_mp3 = compose_aligned_audio(
                provider=provider,
                cues=cues,
                provider_dir=provider_dir,
                clips_dir=clips_dir,
                args=args,
            )
            print(f"{provider}: aligned WAV saved: {aligned_wav}")
            print(f"{provider}: aligned MP3 saved: {aligned_mp3}")

        results.append(
            ProviderResult(
                name=provider,
                output_dir=provider_dir,
                clips_dir=clips_dir,
                aligned_wav=aligned_wav,
                aligned_mp3=aligned_mp3,
                manifest_path=manifest_path,
            )
        )

    html_path = write_comparison_html(root_dir, results)
    print(f"Comparison page saved: {html_path}")


if __name__ == "__main__":
    main()
