import argparse
import json
import time
from pathlib import Path
from typing import Any

from prepare_hindi_narration import (
    EMOTIONS,
    SARVAM_CHAT_URL,
    parse_chat_json,
    polish_hindi_text,
    spoken_word_count,
)
from tts_compare import load_local_env, post_json_bytes, read_env


def target_words_for_refinement(current_words: int, scheduled: float, actual: float) -> int:
    if actual <= 0:
        return current_words
    ratio = scheduled / actual
    if actual > scheduled:
        return max(5, round(current_words * ratio * 0.92))
    return max(current_words + 1, round(current_words * ratio * 0.96))


def rewrite_for_duration(
    item: dict[str, Any],
    report: dict[str, Any],
    target_words: int,
    args: argparse.Namespace,
) -> str:
    api_key = read_env(["SARVAM_API_KEY", "SARVAM_API_SUBSCRIPTION_KEY"])
    if not api_key:
        raise RuntimeError("Set SARVAM_API_KEY before using Sarvam chat refinement.")

    prompt = {
        "source_english": item.get("original_text", ""),
        "current_hindi": item.get("paraphrased_text", ""),
        "emotion": item.get("emotion", "neutral"),
        "scheduled_duration_seconds": report["scheduled_duration_seconds"],
        "actual_tts_seconds": report["processed_duration_seconds"],
        "target_hindi_words": target_words,
        "allowed_emotions": EMOTIONS,
        "rules": [
            "Rewrite the Hindi dubbing line to better fit the scheduled duration.",
            "Keep the same meaning, names, facts, and emotion.",
            "Preserve the same casual bol-chaal Hindi/Hinglish style as the current line.",
            "Write like a friend explaining a movie recap, not like a formal teacher.",
            "Make it a little exciting and punchy, like a suspenseful movie recap.",
            "Use Hindi for everyday words: इंसान, शरीर, कमरा, सफर, कब्ज़ा, असर, कहानी.",
            "English fantasy/movie terms like scene, heaven, hell, Purgatory, archangel, fallen angel are okay.",
            "Keep the narration in past tense throughout.",
            "Avoid present-tense recap wording like dekhta hai, pata chalta hai, jaata hai, shuru hoti hai, karta hai.",
            "Use one complete flowing sentence when possible.",
            "Do not add stage directions, labels, brackets, or explanations.",
            "Return only JSON.",
        ],
        "return_shape": {"hindi": "rewritten Hindi line"},
    }
    raw = post_json_bytes(
        SARVAM_CHAT_URL,
        headers={
            "api-subscription-key": api_key,
            "Content-Type": "application/json",
        },
        payload={
            "model": args.chat_model,
            "temperature": args.chat_temperature,
            "reasoning_effort": args.chat_reasoning_effort,
            "max_tokens": args.chat_max_tokens,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a Hindi dubbing timing editor. Rewrite only the Hindi "
                        "line to match duration. Return strict JSON only."
                    ),
                },
                {"role": "user", "content": json.dumps(prompt, ensure_ascii=False)},
            ],
        },
    )
    data = json.loads(raw.decode("utf-8"))
    content = data["choices"][0]["message"].get("content") or ""
    payload = parse_chat_json(content)
    hindi = polish_hindi_text(str(payload.get("hindi") or ""))
    if not hindi:
        raise RuntimeError(f"Empty refined Hindi for cue {item.get('index')}")
    return hindi


def write_srt_from_timeline(items: list[dict[str, Any]], path: Path, line_width: int) -> None:
    from paraphrase_captions import wrap_caption_text

    with path.open("w", encoding="utf-8", newline="\n") as file:
        for item in items:
            file.write(f"{item['index']}\n")
            file.write(f"{item['start']} --> {item['end']}\n")
            file.write(f"{wrap_caption_text(item['paraphrased_text'], line_width)}\n\n")


def main() -> None:
    load_local_env()
    parser = argparse.ArgumentParser(
        description="Refine Hindi narration lines using a TTS timing_report.json."
    )
    parser.add_argument("timeline_json", type=Path)
    parser.add_argument("timing_report_json", type=Path)
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--output-srt", type=Path)
    parser.add_argument("--line-width", type=int, default=42)
    parser.add_argument("--tolerance-seconds", type=float, default=0.75)
    parser.add_argument("--only-overlong", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--chat-model", default="sarvam-m")
    parser.add_argument("--chat-temperature", type=float, default=0.2)
    parser.add_argument(
        "--chat-reasoning-effort",
        choices=["low", "medium", "high"],
        default="low",
    )
    parser.add_argument("--chat-max-tokens", type=int, default=1800)
    parser.add_argument("--sleep-between-requests", type=float, default=0.0)
    args = parser.parse_args()

    timeline_path = args.timeline_json.resolve()
    report_path = args.timing_report_json.resolve()
    output_json = (args.output_json or timeline_path).resolve()
    output_srt = args.output_srt.resolve() if args.output_srt else None

    items = json.loads(timeline_path.read_text(encoding="utf-8"))
    reports = {
        int(item["index"]): item
        for item in json.loads(report_path.read_text(encoding="utf-8"))
    }

    changed = 0
    for item in items:
        report = reports.get(int(item["index"]))
        if not report:
            continue

        delta = float(report["duration_delta_seconds"])
        should_refine = abs(delta) > args.tolerance_seconds
        if args.only_overlong and delta <= args.tolerance_seconds:
            should_refine = False
        if not should_refine:
            continue

        current_words = spoken_word_count(item["paraphrased_text"])
        target_words = target_words_for_refinement(
            current_words=current_words,
            scheduled=float(report["scheduled_duration_seconds"]),
            actual=float(report["processed_duration_seconds"]),
        )
        try:
            item["paraphrased_text"] = rewrite_for_duration(item, report, target_words, args)
        except Exception as exc:
            print(f"skipped cue {item['index']}: {exc}")
            continue
        item["paraphrased_words"] = spoken_word_count(item["paraphrased_text"])
        item["target_hindi_words"] = target_words
        item["refined_from_tts_seconds"] = report["processed_duration_seconds"]
        changed += 1
        print(
            f"refined cue {item['index']}: {current_words} -> "
            f"{item['paraphrased_words']} words"
        )
        if args.sleep_between_requests:
            time.sleep(args.sleep_between_requests)

    output_json.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Refined {changed} cues")
    print(f"Timeline saved: {output_json}")

    if output_srt:
        write_srt_from_timeline(items, output_srt, args.line_width)
        print(f"SRT saved: {output_srt}")


if __name__ == "__main__":
    main()
