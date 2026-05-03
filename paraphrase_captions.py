import argparse
import json
import os
import re
import textwrap
import urllib.error
import urllib.request
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Iterable


SRT_TIME_RE = re.compile(
    r"^(?P<start>\d{2}:\d{2}:\d{2}[,.]\d{3})\s*-->\s*"
    r"(?P<end>\d{2}:\d{2}:\d{2}[,.]\d{3})(?P<settings>.*)$"
)
WORD_RE = re.compile(r"\b[\w']+\b", re.UNICODE)


@dataclass
class CaptionCue:
    index: int
    start: str
    end: str
    settings: str
    text: str

    @property
    def duration_seconds(self) -> float:
        return max(0.0, timestamp_to_seconds(self.end) - timestamp_to_seconds(self.start))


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


def count_words(text: str) -> int:
    return len(WORD_RE.findall(text))


def target_words_for(cue: CaptionCue, word_buffer: int, max_words_per_second: float) -> int:
    original_words = count_words(cue.text)
    duration_budget = max(2, round(cue.duration_seconds * max_words_per_second))
    relaxed_original = original_words + word_buffer
    return max(2, min(relaxed_original, max(original_words, duration_budget)))


def normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def trim_to_word_budget(text: str, target_words: int, add_ellipsis: bool) -> str:
    cleaned = normalize_whitespace(text)
    if not cleaned:
        return ""

    if target_words <= 0:
        return "..." if add_ellipsis else ""

    if count_words(cleaned) <= target_words:
        return cleaned

    tokens = cleaned.split(" ")
    kept: list[str] = []
    words_used = 0

    for token in tokens:
        has_word = bool(WORD_RE.search(token))
        if has_word and words_used >= target_words:
            break
        kept.append(token)
        if has_word:
            words_used += 1

    trimmed = " ".join(kept).rstrip(" ,;:")
    if not trimmed:
        return ""

    if add_ellipsis and not trimmed.endswith("..."):
        return f"{trimmed}..."
    return trimmed


def estimate_tts_seconds(text: str, max_words_per_second: float) -> float:
    if max_words_per_second <= 0:
        return 0.0
    return count_words(normalize_whitespace(text)) / max_words_per_second


def fit_text_to_timing(
    cue: CaptionCue,
    text: str,
    word_buffer: int,
    max_words_per_second: float,
    strict_timing: bool,
    add_ellipsis_on_trim: bool,
) -> str:
    cleaned = normalize_whitespace(text)
    if not cleaned:
        return ""

    target_words = target_words_for(cue, word_buffer, max_words_per_second)
    if strict_timing:
        timing_cap = max(0, int(cue.duration_seconds * max_words_per_second))
        target_words = min(target_words, timing_cap)

    fitted = trim_to_word_budget(cleaned, target_words, add_ellipsis_on_trim)

    if strict_timing and cue.duration_seconds > 0 and max_words_per_second > 0:
        while fitted and estimate_tts_seconds(fitted, max_words_per_second) > cue.duration_seconds:
            next_budget = count_words(fitted) - 1
            fitted = trim_to_word_budget(fitted, next_budget, add_ellipsis_on_trim)

    return fitted


def parse_srt(path: Path) -> list[CaptionCue]:
    raw = path.read_text(encoding="utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
    blocks = re.split(r"\n\s*\n", raw.strip())
    cues: list[CaptionCue] = []

    for block_number, block in enumerate(blocks, start=1):
        lines = [line.rstrip() for line in block.splitlines()]
        if not lines:
            continue

        time_line_index = 0
        if re.fullmatch(r"\d+", lines[0].strip()):
            time_line_index = 1

        if time_line_index >= len(lines):
            raise ValueError(f"Caption block {block_number} is missing a timestamp line.")

        match = SRT_TIME_RE.match(lines[time_line_index].strip())
        if not match:
            raise ValueError(
                f"Caption block {block_number} has an invalid timestamp line: "
                f"{lines[time_line_index]}"
            )

        text = "\n".join(lines[time_line_index + 1 :]).strip()
        cues.append(
            CaptionCue(
                index=len(cues) + 1,
                start=match.group("start").replace(".", ","),
                end=match.group("end").replace(".", ","),
                settings=match.group("settings").rstrip(),
                text=text,
            )
        )

    return cues


def wrap_caption_text(text: str, width: int) -> str:
    cleaned = normalize_whitespace(text)
    if not cleaned:
        return ""
    return "\n".join(textwrap.wrap(cleaned, width=width, break_long_words=False))


def write_srt(cues: list[CaptionCue], paraphrased: dict[int, str], path: Path, line_width: int) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for cue in cues:
            f.write(f"{cue.index}\n")
            f.write(f"{cue.start} --> {cue.end}{cue.settings}\n")
            f.write(f"{wrap_caption_text(paraphrased[cue.index], line_width)}\n\n")


def write_timeline_json(
    cues: list[CaptionCue],
    paraphrased: dict[int, str],
    path: Path,
    word_buffer: int,
    max_words_per_second: float,
    strict_timing: bool,
) -> None:
    timeline = []
    for cue in cues:
        target_words = target_words_for(cue, word_buffer, max_words_per_second)
        strict_target_words = target_words
        if strict_timing:
            strict_target_words = min(
                target_words,
                max(0, int(cue.duration_seconds * max_words_per_second)),
            )

        paraphrased_text = paraphrased[cue.index]
        original_words = count_words(cue.text)
        paraphrased_words = count_words(paraphrased_text)
        estimated_tts = estimate_tts_seconds(paraphrased_text, max_words_per_second)
        overrun_seconds = max(0.0, estimated_tts - cue.duration_seconds)
        stretch_ratio = (
            estimated_tts / cue.duration_seconds if cue.duration_seconds > 0 else None
        )

        timeline.append(
            {
                "index": cue.index,
                "start": cue.start,
                "end": cue.end,
                "duration_seconds": round(cue.duration_seconds, 3),
                "target_words": target_words,
                "original_words": original_words,
                "paraphrased_words": paraphrased_words,
                "fits_target_words": paraphrased_words <= strict_target_words,
                "estimated_tts_seconds": round(estimated_tts, 3),
                "overrun_seconds": round(overrun_seconds, 3),
                "stretch_ratio_for_tts": round(stretch_ratio, 3) if stretch_ratio is not None else None,
                "original_text": cue.text,
                "paraphrased_text": paraphrased_text,
            }
        )
    path.write_text(json.dumps(timeline, ensure_ascii=False, indent=2), encoding="utf-8")


def clean_model_text(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^```(?:json|text)?", "", text, flags=re.IGNORECASE).strip()
    text = re.sub(r"```$", "", text).strip()
    if (text.startswith('"') and text.endswith('"')) or (
        text.startswith("'") and text.endswith("'")
    ):
        text = text[1:-1].strip()
    return text


def parse_json_results(raw_text: str, batch: list[dict]) -> dict[int, str]:
    cleaned = clean_model_text(raw_text)
    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("[")
        end = cleaned.rfind("]")
        if start == -1 or end == -1 or end <= start:
            raise
        payload = json.loads(cleaned[start : end + 1])

    if isinstance(payload, dict) and "captions" in payload:
        payload = payload["captions"]
    if not isinstance(payload, list):
        raise ValueError("Model response must be a JSON list.")

    expected_indexes = {item["index"] for item in batch}
    results: dict[int, str] = {}
    for item in payload:
        if not isinstance(item, dict) or "index" not in item or "text" not in item:
            raise ValueError("Each JSON result must contain index and text.")
        index = int(item["index"])
        if index in expected_indexes:
            results[index] = clean_model_text(str(item["text"]))

    missing = expected_indexes - set(results)
    if missing:
        raise ValueError(f"Model response did not include captions: {sorted(missing)}")
    return results


def build_prompt(batch: list[dict], style: str, language: str) -> str:
    return (
        "Paraphrase these subtitle captions for a timed voice-over.\n"
        "Rules:\n"
        "- Keep the same meaning, names, numbers, and order.\n"
        "- Do not merge, split, add, remove, or summarize captions.\n"
        "- Keep each rewritten caption concise enough for the same start/end time.\n"
        "- The rewritten text for each caption must not exceed target_words.\n"
        "- Return only valid JSON, with no Markdown.\n\n"
        f"Language: {language}\n"
        f"Style: {style}\n\n"
        'Return shape: [{"index": 1, "text": "rewritten caption"}]\n\n'
        f"Captions:\n{json.dumps(batch, ensure_ascii=False, indent=2)}"
    )


class CopyParaphraser:
    name = "copy"
    model = "copy"

    def paraphrase_batch(self, batch: list[dict], style: str, language: str) -> dict[int, str]:
        return {item["index"]: item["text"] for item in batch}


class OpenAIParaphraser:
    name = "openai"

    def __init__(self, model: str, temperature: float):
        self.model = model
        self.temperature = temperature
        try:
            from openai import OpenAI
        except Exception as exc:
            raise RuntimeError(
                "The OpenAI SDK is not installed. Run: pip install -r requirements.txt"
            ) from exc
        self.client = OpenAI()

    def paraphrase_batch(self, batch: list[dict], style: str, language: str) -> dict[int, str]:
        completion = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You rewrite subtitle captions into original, natural phrasing "
                        "while preserving timing constraints. Return strict JSON only."
                    ),
                },
                {"role": "user", "content": build_prompt(batch, style, language)},
            ],
            temperature=self.temperature,
        )
        content = completion.choices[0].message.content or ""
        return parse_json_results(content, batch)


class OllamaParaphraser:
    name = "ollama"

    def __init__(self, model: str, temperature: float, url: str):
        self.model = model
        self.temperature = temperature
        self.url = url

    def paraphrase_batch(self, batch: list[dict], style: str, language: str) -> dict[int, str]:
        payload = {
            "model": self.model,
            "prompt": build_prompt(batch, style, language),
            "stream": False,
            "format": "json",
            "options": {"temperature": self.temperature},
        }
        request = urllib.request.Request(
            self.url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=180) as response:
                response_payload = json.loads(response.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"Could not reach Ollama at {self.url}. Start Ollama and pull the model first."
            ) from exc

        content = response_payload.get("response", "")
        return parse_json_results(content, batch)


def cache_key(cue: CaptionCue, provider_name: str, model: str, style: str, language: str) -> str:
    payload = {
        "provider": provider_name,
        "model": model,
        "style": style,
        "language": language,
        "start": cue.start,
        "end": cue.end,
        "text": cue.text,
    }
    return sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def load_cache(path: Path | None) -> dict[str, str]:
    if not path or not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def save_cache(path: Path | None, cache: dict[str, str]) -> None:
    if path:
        path.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")


def chunked(items: list[CaptionCue], size: int) -> Iterable[list[CaptionCue]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def paraphrase_cues(
    cues: list[CaptionCue],
    provider,
    style: str,
    language: str,
    batch_size: int,
    cache_file: Path | None,
    word_buffer: int,
    max_words_per_second: float,
    strict_timing: bool,
    add_ellipsis_on_trim: bool,
) -> dict[int, str]:
    cache = load_cache(cache_file)
    paraphrased: dict[int, str] = {}
    pending: list[CaptionCue] = []

    for cue in cues:
        key = cache_key(cue, provider.name, provider.model, style, language)
        if key in cache:
            paraphrased[cue.index] = fit_text_to_timing(
                cue=cue,
                text=cache[key],
                word_buffer=word_buffer,
                max_words_per_second=max_words_per_second,
                strict_timing=strict_timing,
                add_ellipsis_on_trim=add_ellipsis_on_trim,
            )
        else:
            pending.append(cue)

    total_pending = len(pending)
    done_pending = 0

    for cue_batch in chunked(pending, batch_size):
        batch_payload = [
            {
                "index": cue.index,
                "duration_seconds": round(cue.duration_seconds, 3),
                "target_words": target_words_for(cue, word_buffer, max_words_per_second),
                "text": cue.text,
            }
            for cue in cue_batch
        ]
        batch_results = provider.paraphrase_batch(batch_payload, style, language)

        for cue in cue_batch:
            raw_text = normalize_whitespace(batch_results[cue.index])
            if not raw_text:
                raise ValueError(f"Provider returned empty text for caption {cue.index}.")

            fitted_text = fit_text_to_timing(
                cue=cue,
                text=raw_text,
                word_buffer=word_buffer,
                max_words_per_second=max_words_per_second,
                strict_timing=strict_timing,
                add_ellipsis_on_trim=add_ellipsis_on_trim,
            )
            paraphrased[cue.index] = fitted_text
            cache[cache_key(cue, provider.name, provider.model, style, language)] = fitted_text

        done_pending += len(cue_batch)
        save_cache(cache_file, cache)
        print(f"Paraphrased {done_pending}/{total_pending} uncached captions...")

    return paraphrased


def default_output_path(input_path: Path, suffix: str) -> Path:
    return input_path.with_name(f"{input_path.stem}{suffix}")


def build_provider(args):
    if args.provider == "copy":
        return CopyParaphraser()

    if not args.model:
        raise SystemExit(f"--model is required when --provider {args.provider} is used.")

    if args.provider == "openai":
        return OpenAIParaphraser(args.model, args.temperature)
    if args.provider == "ollama":
        return OllamaParaphraser(args.model, args.temperature, args.ollama_url)

    raise SystemExit(f"Unsupported provider: {args.provider}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Paraphrase an SRT file while keeping the original caption timeline exactly intact."
        )
    )
    parser.add_argument("srt_file", type=Path, help="Input .srt subtitle file")
    parser.add_argument(
        "--provider",
        choices=["copy", "openai", "ollama"],
        default="copy",
        help="Paraphrasing backend. Use copy for a no-API dry run.",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("OPENAI_MODEL") or os.environ.get("OLLAMA_MODEL"),
        help="Model name for openai or ollama providers. Can also use OPENAI_MODEL/OLLAMA_MODEL.",
    )
    parser.add_argument(
        "--output-srt",
        type=Path,
        help="Output paraphrased .srt path. Default: input.paraphrased.srt",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        help="Output timed script JSON path. Default: input.paraphrased.timeline.json",
    )
    parser.add_argument(
        "--cache-file",
        type=Path,
        help="Optional JSON cache file. Default: input.paraphrase-cache.json",
    )
    parser.add_argument(
        "--style",
        default="clear, natural spoken narration",
        help="Paraphrase style instruction.",
    )
    parser.add_argument(
        "--language",
        default="same language as the original captions",
        help="Output language instruction.",
    )
    parser.add_argument("--batch-size", type=int, default=8, help="Captions per model call.")
    parser.add_argument("--temperature", type=float, default=0.4, help="Model temperature.")
    parser.add_argument("--line-width", type=int, default=42, help="SRT line wrap width.")
    parser.add_argument(
        "--word-buffer",
        type=int,
        default=2,
        help="Extra words allowed beyond the original caption word count.",
    )
    parser.add_argument(
        "--max-words-per-second",
        type=float,
        default=2.7,
        help="Soft timing budget used in the paraphrase prompt.",
    )
    parser.add_argument(
        "--strict-timing",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enforce per-cue timing fit using max words per second.",
    )
    parser.add_argument(
        "--add-ellipsis-on-trim",
        action="store_true",
        help="Append ... when text is trimmed to fit the timing budget.",
    )
    parser.add_argument(
        "--ollama-url",
        default="http://localhost:11434/api/generate",
        help="Ollama generate endpoint.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite output files if they already exist.",
    )
    args = parser.parse_args()

    input_path = args.srt_file.resolve()
    if not input_path.exists():
        raise FileNotFoundError(input_path)

    output_srt = (args.output_srt or default_output_path(input_path, ".paraphrased.srt")).resolve()
    output_json = (
        args.output_json or default_output_path(input_path, ".paraphrased.timeline.json")
    ).resolve()
    cache_file = (
        args.cache_file or default_output_path(input_path, ".paraphrase-cache.json")
    ).resolve()

    for path in [output_srt, output_json]:
        if path.exists() and not args.overwrite:
            raise FileExistsError(f"{path} already exists. Use --overwrite to replace it.")

    cues = parse_srt(input_path)
    if not cues:
        raise ValueError(f"No captions found in {input_path}")

    provider = build_provider(args)
    print(f"Loaded {len(cues)} captions from {input_path}")
    print(f"Using provider={provider.name} model={provider.model}")

    paraphrased = paraphrase_cues(
        cues=cues,
        provider=provider,
        style=args.style,
        language=args.language,
        batch_size=max(1, args.batch_size),
        cache_file=cache_file,
        word_buffer=args.word_buffer,
        max_words_per_second=args.max_words_per_second,
        strict_timing=args.strict_timing,
        add_ellipsis_on_trim=args.add_ellipsis_on_trim,
    )

    write_srt(cues, paraphrased, output_srt, args.line_width)
    write_timeline_json(
        cues,
        paraphrased,
        output_json,
        word_buffer=args.word_buffer,
        max_words_per_second=args.max_words_per_second,
        strict_timing=args.strict_timing,
    )

    print(f"Paraphrased SRT saved: {output_srt}")
    print(f"Timed script JSON saved: {output_json}")
    print(f"Cache saved: {cache_file}")


if __name__ == "__main__":
    main()
