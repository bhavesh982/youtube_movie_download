import argparse
import hashlib
import json
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from paraphrase_captions import (
    CaptionCue,
    count_words,
    normalize_whitespace,
    parse_srt,
    timestamp_to_seconds,
    wrap_caption_text,
)
from tts_compare import load_local_env, post_json_bytes, read_env


SARVAM_TRANSLATE_URL = "https://api.sarvam.ai/translate"
SARVAM_CHAT_URL = "https://api.sarvam.ai/v1/chat/completions"
SENTENCE_END_RE = re.compile(r"[.!?\u0964][\"')\]]*$")
EMOTIONS = ["neutral", "tense", "angry", "sad", "fearful", "dramatic", "urgent"]
GENRES = ["auto", "movie-recap", "explainer", "tutorial", "news", "gaming", "podcast"]
ALLOWED_ROMAN_WORDS = {
    "ahrian",
    "aiel",
    "akrian",
    "amiel",
    "ameiel",
    "ameieliel",
    "amitiel",
    "asmodius",
    "asodias",
    "asodius",
    "athereal",
    "baleiel",
    "baliel",
    "balon",
    "ethereal",
    "divine",
    "drugged",
    "fallen",
    "gabriel",
    "god",
    "heaven",
    "hell",
    "jade",
    "lilith",
    "michael",
    "modius",
    "moolok",
    "motel",
    "message",
    "vision",
    "plan",
    "attack",
    "power",
    "healing",
    "gun",
    "guns",
    "note",
    "prostitution",
    "purgatory",
    "raphael",
    "samiel",
    "samuel",
    "scene",
    "souls",
    "uriel",
    "angel",
    "angels",
    "archangel",
    "archangels",
    "beaten",
    "last",
    "realm",
    "seven",
}
FORBIDDEN_ROMAN_WORDS = {
    "ab",
    "aur",
    "beech",
    "dekha",
    "dekhta",
    "donon",
    "hai",
    "hain",
    "hota",
    "hoti",
    "hua",
    "jaata",
    "jata",
    "jahan",
    "kahani",
    "karta",
    "karti",
    "ke",
    "liye",
    "mein",
    "nahi",
    "nahin",
    "par",
    "pata",
    "phir",
    "pure",
    "shuru",
    "tab",
    "tha",
    "thi",
    "the",
    "toh",
    "usko",
    "ye",
}


@dataclass
class TimedToken:
    text: str
    start_seconds: float
    end_seconds: float


@dataclass
class NarrationCue:
    index: int
    start_seconds: float
    end_seconds: float
    original_text: str
    translated_text: str = ""
    emotion: str = "neutral"
    target_words: int = 0
    min_words: int = 0
    max_words: int = 0

    @property
    def duration_seconds(self) -> float:
        return max(0.01, self.end_seconds - self.start_seconds)


def spoken_word_count(text: str) -> int:
    return len(normalize_whitespace(text).split())


def seconds_to_timestamp(value: float) -> str:
    value = max(0.0, value)
    whole_ms = int(round(value * 1000))
    hours, remainder = divmod(whole_ms, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    seconds, milliseconds = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{milliseconds:03d}"


def cue_effective_end(cues: list[CaptionCue], index: int) -> float:
    cue = cues[index]
    start = timestamp_to_seconds(cue.start)
    end = timestamp_to_seconds(cue.end)
    if index + 1 < len(cues):
        next_start = timestamp_to_seconds(cues[index + 1].start)
        if next_start > start:
            return next_start
    return max(end, start + 0.25)


def build_timed_tokens(cues: list[CaptionCue]) -> list[TimedToken]:
    tokens: list[TimedToken] = []
    for index, cue in enumerate(cues):
        words = normalize_whitespace(cue.text).split()
        if not words:
            continue

        start = timestamp_to_seconds(cue.start)
        end = cue_effective_end(cues, index)
        duration = max(0.1, end - start)
        slice_seconds = duration / len(words)

        for position, word in enumerate(words):
            token_start = start + position * slice_seconds
            token_end = start + (position + 1) * slice_seconds
            tokens.append(TimedToken(word, token_start, token_end))
    return tokens


def split_sentence_cues(tokens: list[TimedToken]) -> list[NarrationCue]:
    cues: list[NarrationCue] = []
    current: list[TimedToken] = []

    for token in tokens:
        current.append(token)
        if SENTENCE_END_RE.search(token.text):
            cues.append(tokens_to_cue(len(cues) + 1, current))
            current = []

    if current:
        cues.append(tokens_to_cue(len(cues) + 1, current))
    return cues


def tokens_to_cue(index: int, tokens: list[TimedToken]) -> NarrationCue:
    text = normalize_whitespace(" ".join(token.text for token in tokens))
    return NarrationCue(
        index=index,
        start_seconds=tokens[0].start_seconds,
        end_seconds=tokens[-1].end_seconds,
        original_text=text,
    )


def group_short_cues(
    sentence_cues: list[NarrationCue],
    min_seconds: float,
    max_seconds: float,
    max_words: int,
) -> list[NarrationCue]:
    grouped: list[NarrationCue] = []
    current: list[NarrationCue] = []

    def flush() -> None:
        if not current:
            return
        grouped.append(
            NarrationCue(
                index=len(grouped) + 1,
                start_seconds=current[0].start_seconds,
                end_seconds=current[-1].end_seconds,
                original_text=normalize_whitespace(" ".join(cue.original_text for cue in current)),
            )
        )
        current.clear()

    for cue in sentence_cues:
        candidate_text = normalize_whitespace(
            " ".join([*(item.original_text for item in current), cue.original_text])
        )
        candidate_duration = cue.end_seconds - (current[0].start_seconds if current else cue.start_seconds)
        too_large = current and (
            candidate_duration > max_seconds or count_words(candidate_text) > max_words
        )
        if too_large:
            flush()

        current.append(cue)
        current_duration = current[-1].end_seconds - current[0].start_seconds
        current_words = count_words(" ".join(item.original_text for item in current))
        if current_duration >= min_seconds and current_words >= 8 and SENTENCE_END_RE.search(cue.original_text):
            flush()

    flush()
    return grouped


def smooth_cue_gaps(cues: list[NarrationCue], max_gap_seconds: float) -> None:
    for index, cue in enumerate(cues[:-1]):
        next_start = cues[index + 1].start_seconds
        if next_start <= cue.end_seconds:
            cue.end_seconds = max(cue.start_seconds + 0.25, next_start)
            continue

        gap = next_start - cue.end_seconds
        if gap > max_gap_seconds:
            cue.end_seconds = max(cue.start_seconds + 0.25, next_start - max_gap_seconds)


def set_word_budget(cue: NarrationCue, args: argparse.Namespace) -> None:
    target = max(6, round(cue.duration_seconds * args.target_hindi_words_per_second))
    cue.target_words = target
    cue.min_words = max(5, round(target * 0.78))
    cue.max_words = max(cue.min_words + 2, round(target * 1.08))


def suggest_emotion(text: str) -> str:
    lowered = text.lower()
    if any(word in lowered for word in ["enraged", "angry", "snaps", "killing", "kill him"]):
        return "angry"
    if any(word in lowered for word in ["beaten", "drugged", "forced", "prostitution"]):
        return "sad"
    if any(word in lowered for word in ["hell", "war", "control", "dark", "struggles", "disrespect"]):
        return "tense"
    if any(word in lowered for word in ["journey", "discovers", "revelation"]):
        return "dramatic"
    return "neutral"


def polish_hindi_text(text: str) -> str:
    replacements = {
        "वेश्या जी रहा है": "prostitution करने पर मजबूर था",
        "वेश्यावृत्ति": "prostitution",
        "prostitution में मजबूर है": "prostitution करने पर मजबूर है",
        "human body": "इंसान के शरीर",
        "human form": "इंसानी रूप",
        "motel room": "motel के कमरे",
        "underground lair": "छुपे हुए ठिकाने",
        "underground ठिकाने": "छुपे हुए ठिकाने",
        "अंडरग्राउंड लायर": "छुपे हुए ठिकाने",
        "अंडरग्राउंड ठिकाने": "छुपे हुए ठिकाने",
        "भूमिगत गुफा": "छुपे हुए ठिकाने",
        "underground": "छुपा हुआ",
        "lair": "ठिकाना",
        "leader": "सरगना",
        "लीडर": "सरगना",
        "divine warrior": "divine योद्धा",
        "उसकी साथी फेरील को": "उसके साथी angel ने उसे",
        "साथी फेरील": "साथी angel",
        "फेरील": "angel",
        "वेश्यावृत्ति में धकेल दिया गया": "prostitution में धकेल दिया गया",
        "जब उसके साथी angel ने उसे मोटल के कमरे में पीटा हुआ और नशे में देखा, तब पता चला कि नर्क का असर कितना फैला हुआ था। सारी कहानी heaven और hell के बीच Purgatory पर छाई लड़ाई से शुरू हुई थी, जहाँ आत्माओं को फँसा रखा गया था।": "जब उसके साथी angel ने उसे मोटल के कमरे में पीटा हुआ और नशे में देखा, तो समझ आया कि hell का असर बहुत दूर तक फैल चुका था। कहानी यहीं से शुरू हुई थी, Purgatory पर heaven और hell की जंग से।",
        "जब उसके साथी स्वर्गदूत ने उसे मोटल के कमरे में पीटा हुआ और नशे में देखा, तो समझ आया कि नर्क का असर कितना फैला था। पूरी कहानी स्वर्ग और नरक के बीच Purgatory की लड़ाई से शुरू हुई थी, जहाँ आत्माएँ फँसी थीं।": "जब उसके साथी angel ने उसे मोटल के कमरे में पीटा हुआ और नशे में देखा, तो समझ आया कि hell का असर बहुत दूर तक फैल चुका था। कहानी यहीं से शुरू हुई थी, Purgatory पर heaven और hell की जंग से।",
        "दोनों तरफ से सात-सात योद्धा भेजे गए, heaven के archangels और hell के fallen angels के साथ। Purgatory में जाने के लिए, उन्हें इंसानी रूप लेना पड़ा।": "दोनों तरफ से सात-सात योद्धा भेजे गए, heaven के archangels और hell के fallen angels, जिन्हें Purgatory में जाने के लिए इंसानी रूप लेना पड़ा।",
        "Gabriel, सातों archangels में सबसे आख़िरी, Purgatory में उतरा, और पाया कि hell ने सब कुछ कब्ज़ा कर लिया था। वो जगह अब एक अँधेरे, गंदे शहर में बदल चुकी थी।": "फिर Gabriel, आख़िरी archangel, Purgatory में उतरा और देखा कि hell ने पूरा कब्ज़ा कर लिया था। पूरी जगह अँधेरे, गंदे शहर में बदल चुकी थी।",
        "ये कहानी heaven और hell के बीच की लड़ाई से शुरू हुई थी। Amiel, एक archangel, इंसान का शरीर में फँस गया और Purgatory के इस भयानक दुनिया में, उसे जबरदस्ती": "Amiel, heaven का एक archangel, heaven और hell की जंग में फँस गया था। Purgatory की सड़ी दुनिया में उसे इंसान का शरीर मिला और जबरदस्ती prostitution में धकेल दिया गया।",
        "जब Amiel का साथी उसे एक मोटल कमरे में पीटा हुआ और नशे में देखा, तो पता चला कि hell ने Purgatory पर कब्ज़ा कर लिया है। ये कहानी heaven और hell के बीच की लड़ाई से शुरू हुई थी, जहाँ souls फँसे हुए हैं।": "जब साथी angel ने उसे motel के कमरे में पीटा हुआ और नशे में देखा, तो साफ हो गया कि hell दूर तक फैल चुका था। असली जंग Purgatory और फँसी आत्माओं के लिए शुरू हुई थी।",
        "दोनों तरफ से सात योद्धे भेजे गए, heaven के archangels और hell के fallen angels। Purgatory में प्रवेश करने के लिए उन्हें इंसानी रूप लेना पड़ा।": "दोनों तरफ सात-सात योद्धा भेजे गए थे: heaven के archangels और hell के fallen angels। Purgatory जाने को सबको इंसानी रूप लेना पड़ा।",
        "Gabriel, सातवाँ archangel, Purgatory में गया और पाया कि hell ने वहाँ पर कब्ज़ा कर लिया था, जिससे पूरा realm एक अँधेरा, बदनाम शहर बन गया था।": "फिर आख़िरी archangel Gabriel, Purgatory में उतरा और देखा कि hell ने पूरा कब्ज़ा कर लिया था। वो पूरी जगह अँधेरे, गंदे शहर में बदल चुकी थी।",
        "शुरुआत में उसे इंसान का शरीर संभालने में दिक्कत हुई, पर फिर उसने सफर शुरू किया। फिर दृश्य बदल गया एक भूगर्भी गुफा में, जहाँ गिरे हुए देवदूतों में एसोडियस, बैलोन, बैलियल और उनका सरदार सैमियल मौजूद थे, तनावपूर्ण माहौल छाया हुआ।": "शुरुआत में Gabriel को इंसान का शरीर संभालना मुश्किल लगा, पर जल्द ही वो तैयार हुआ और सफर शुरू कर दिया। उधर एक छुपे हुए ठिकाने में Asodius, Balon, Baliel और उनका सरगना Samiel, कई fallen angels के साथ इकट्ठे हो चुके थे।",
        "body": "शरीर",
        "human": "इंसान",
        "room": "कमरा",
        "journey": "सफर",
        "control": "कब्ज़ा",
        "power": "power",
        "story": "कहानी",
        "entry": "दाखिला",
        "की लड़ाई की है": "की लड़ाई से शुरू हुई थी",
        "अब Purgatory की सड़ी दुनिया में फँसा है": "Purgatory की सड़ी दुनिया में फँस गया था",
        "मजबूर किया जा रहा है": "मजबूर कर दिया गया था",
        "देखता है": "देखा",
        "पता चलता है": "पता चला",
        "शुरू होती है": "शुरू हुई थी",
        "सबसे आख़िरी है": "सबसे आख़िरी था",
        "Purgatory में जाता है": "Purgatory में गया",
        "और पाता है": "और उसे पता चला",
        "ले लिया है": "ले लिया था",
        "बन गया है": "बन चुका था",
        "फँसा है": "फँस गया था",
        "जी रहा है": "जी रहा था",
        "scene कटता है": "scene कट गया",
        "scene बदलता है": "scene बदल गया",
        "बदलता है": "बदल गया",
        "वो संभलता है और journey पर निकल पड़ता है": "वो संभला और journey पर निकल पड़ा",
        "निकलता है": "निकल पड़ा",
        "शुरू करता है": "शुरू किया",
        "करता है": "किया",
        "होता है": "हुआ",
        "दिखता है": "दिखा",
        "रहता है": "रहता था",
        "इकट्ठा होते हैं": "इकट्ठे थे",
        "इकट्ठे होते हैं": "इकट्ठे थे",
        "मौजूद हैं": "मौजूद थे",
        "फैला हुआ है": "फैला हुआ था",
        "बेचे गए": "भेजे गए",
        "सड़ते हुए दुनिया": "सड़ती हुई दुनिया",
        "फंसे हुए थे": "फँसे हुए थे",
        "मुश्किल होता है": "मुश्किल हुआ",
        "वो collect करता है": "वो खुद को संभालता है",
        "scene कट जाता है": "scene कट गया",
        "इकट्ठे हैं": "इकट्ठे थे",
        "हेल का असर": "hell का असर",
        "पीटे-धोए": "पीटा हुआ",
        "जो human body में फँसकर Purgatory में prostitution करता है, और उसकी त्रासदी है जो उसे control से बाहर कर देती है": "जो अब इंसान के शरीर में फँसा है और Purgatory की गंदी दुनिया में जबरदस्ती prostitution में धकेल दिया गया है",
        "कितना गहरा तक": "कितनी दूर तक",
        "बुरा city": "गंदी city",
        "ये कहानी heaven और hell के बीच Purgatory और उसमें फंसे souls के लिए लड़े हुए शुरू होती है": "सब कुछ तब शुरू हुआ जब heaven और hell, Purgatory और वहाँ फँसी souls के लिए लड़ रहे थे",
        "दोनों तरफ से सात-सात योद्धा तय हुए हैं, heaven के archangels और hell के fallen angels के साथ": "दोनों तरफ से सात-सात warriors भेजे गए हैं, heaven से archangels और hell से fallen angels",
        "human body adjust": "इंसान के शरीर में adjust",
        "लेकिन जल्द ही वो control में आकर अपना journey start करता है": "लेकिन फिर वो खुद को संभालता है और सफर शुरू कर देता है",
        "शुरुआत में उसे इंसान का शरीर संभालना मुश्किल लगा, पर जल्द ही वो तैयार हुआ और अपना सफर शुरू किया। फिर एक अंडरग्राउंड लायर में, Asodius, Balon, Baliel और उनके लीडर Samiel के साथ कई फॉलन एंजल्स इकट्ठे हुए।": "शुरुआत में उसे इंसान का शरीर संभालना मुश्किल लगा, पर जल्द ही वो तैयार हुआ और सफर शुरू कर दिया। उधर छुपे हुए ठिकाने में, Asodius, Balon, Baliel और उनका सरगना Samiel, कई fallen angels के साथ इकट्ठे हो चुके थे।",
        "सात-सात योद्धे": "सात-सात योद्धा",
        "गिरा हुआ देवदूत": "गिरे हुए देवदूत",
        "कई गिरा हुआ देवदूत": "कई गिरे हुए देवदूत",
        "गिरे हुए देवदूतों": "fallen angels",
        "गिरे हुए देवदूत": "fallen angels",
        "उसे असम्मान कर रहा है": "उसका अपमान कर रहा है",
        "संख्या छह रह गई": "संख्या घटकर छह रह गई",
        "फंसे आत्माओं": "फँसी आत्माओं",
        "फंसा है": "फँसा है",
        "कब्ज़ा कर लिया है": "कब्ज़ा कर लिया था",
        "कब्जा कर लिया है": "कब्ज़ा कर लिया था",
        "आत्माएँ फँसी हैं": "आत्माएँ फँसी थीं",
        "आत्माएं फँसी हैं": "आत्माएँ फँसी थीं",
        "ये कहानी heaven और hell के बीच के सफर की है": "असली कहानी heaven और hell की जंग से शुरू हुई थी",
        "इंसानी रूप धारण करना पड़ा": "इंसानी रूप लेना पड़ा",
        "मोटल": "motel",
        "पाता है": "देखा",
        "दाखिल होने के लिए": "जाने के लिए",
        "जहां": "जहाँ",
        "वह": "वो",
        "इंसानों की आत्माएँ": "आत्माएँ",
        "सातों archangels में सबसे आख़िरी, Purgatory में उतरा, और देखा": "आख़िरी archangel, Purgatory में उतरा और देखा",
        "इंसान का शरीर पहनकर": "इंसान का शरीर लेकर",
        "Purgatory में फँस गया।": "Purgatory में फँस गया था।",
        "जब एक angel उसे": "जब एक angel ने उसे",
        "टूटी-फूटी हालत": "बुरी हालत",
        "तब पता चला": "तब समझ आया",
        "दृश्य बदल गया": "scene बदल गया",
        "pure": "पूरे",
        "firearms": "बंदूकें",
        "firearm": "बंदूक",
        "तोपियाँ": "बंदूकें",
        "टोपीयाँ": "बंदूकें",
        "टोपी": "बंदूक",
        "healing असर": "healing power",
        "healing शक्ति": "healing power",
        "आत्मा गायब हो जाएँगी": "आत्मा पूरी तरह खत्म हो जाएगी",
        "वोाँ": "वहाँ",
        "वोीं": "वहीं",
        "माइकल की बंदूकें": "Michael की बंदूकें",
        "यूरियल": "Uriel",
        "गैब्रियल": "Gabriel",
        "सैमुअल": "Samuel",
        "सैमिएल": "Samiel",
        "एरियन": "Arian",
        "आर्केंजल्स": "archangels",
        "एंजेलिक प्रेजेंस": "angel presence",
    }
    polished = text
    for old, new in replacements.items():
        polished = polished.replace(old, new)
    polished = re.sub(r"\s*\(\d+(?:\.\d+)?s\)", "", polished)
    polished = polished.replace("...", "").replace("…", "")
    return normalize_whitespace(polished)


def validate_narration_text(text: str, args: argparse.Namespace) -> list[str]:
    errors: list[str] = []
    lowered = text.lower()

    present_markers = [
        " dekhta hai",
        " pata chalta hai",
        " jaata hai",
        " jata hai",
        " hota hai",
        " hoti hai",
        " karta hai",
        " karti hai",
        " milta hai",
        " hain",
        " hai",
        "देखता है",
        "पता चलता है",
        "जाता है",
        "जाती है",
        "होता है",
        "होती है",
        "करता है",
        "करती है",
        "मिलता है",
    ]
    # Past tense is guided by prompt + polish rules. Do not hard-fail a full run
    # on tense alone; retries should be saved for malformed or romanized output.
    _has_present_tense = args.narration_tense == "past" and any(
        marker in lowered for marker in present_markers
    )

    if "..." in text or "…" in text or re.search(r"\(\d+(?:\.\d+)?s\)", text):
        errors.append("truncated or timing text found")

    if args.narration_style == "hinglish":
        disallowed = set()
        for word in re.findall(r"[A-Za-z]{3,}", text):
            lowered_word = word.lower()
            if lowered_word in FORBIDDEN_ROMAN_WORDS:
                disallowed.add(lowered_word)
            elif lowered_word in ALLOWED_ROMAN_WORDS:
                continue
            elif word[:1].isupper():
                continue
        disallowed = sorted(disallowed)
        if disallowed:
            errors.append(f"romanized Hindi words found: {', '.join(disallowed[:8])}")

    return errors


def glossary_for_style(style: str) -> dict[str, str]:
    if style == "hinglish":
        return {
            "Amiel": "Amiel",
            "Gabriel": "Gabriel",
            "Samiel": "Samiel",
            "Baliel": "Baliel",
            "Asodius": "Asodius",
            "Balon": "Balon",
            "heaven": "heaven",
            "hell": "hell",
            "purgatory": "Purgatory",
            "archangel": "archangel",
            "fallen angel": "fallen angel",
            "human": "इंसान",
            "human body": "इंसान का शरीर",
            "human form": "इंसानी रूप",
            "body": "शरीर",
            "room": "कमरा",
            "journey": "सफर",
            "control": "कब्ज़ा",
            "power": "असर",
            "story": "कहानी",
        }
    return {
        "Amiel": "अमियल",
        "Gabriel": "गैब्रियल",
        "Samiel": "सैमिएल",
        "Baliel": "बालिएल",
        "Asodius": "असोदियस",
        "Balon": "बालोन",
        "purgatory": "पर्गेटरी",
        "archangel": "महादूत",
        "fallen angel": "गिरा हुआ देवदूत",
    }


def style_rules(style: str) -> list[str]:
    if style == "hinglish":
        return [
            "Write like a friend casually explaining the video, not like a professor.",
            "You are not translating subtitles word-for-word. You are adapting the meaning into a simple Hindi/Hinglish voice-over script.",
            "Use very simple bol-chaal Hindi/Hinglish. A tired viewer should understand it in one listen.",
            "Prefer short direct words. Simple English/Hinglish terms are okay when they are what people actually say.",
            "Use Hindi for common Hindi words: इंसान, शरीर, कमरा, सफर, कब्ज़ा, कहानी, सरगना, ठिकाना; do not write human, room, journey, story, leader, lair.",
            "Keep natural domain words in English when they sound natural, for example scene, message, vision, plan, attack, power, healing, gun, note, app, login, settings, level, match, market.",
            "Match the source tone and genre. Do not force movie-recapping drama onto tutorials, news, podcasts, or explainers.",
            "Keep the subject clear. Do not overuse वह/उसने if it can confuse who did what.",
            "Use Hindi connective words like ये, उसको, फिर, लेकिन, तब, और, तो where natural.",
            "Never romanize Hindi words. Write Hindi words in Devanagari, for example write 'ये कहानी heaven और hell के बीच शुरू होती है', not 'Ye kahani heaven aur hell ke beech shuru hoti hai'.",
            "Only English/movie terms should stay in Roman script.",
            "Roman words such as ye, kahani, aur, ke, beech, shuru, hoti, hai, jahan, liye, donon are forbidden; write those in Devanagari.",
            "Avoid shuddh/formal words like rahasyodghatan, niyati, trasadi, manaviy, atyadhik, shaktiheen, dridh, and prakat unless absolutely needed.",
            "Do not make forced harm sound voluntary; use words like forced, जबरदस्ती, मजबूर, or धकेल दिया गया when the source says forced.",
            "The tone should feel local, easy, and spoken, like a YouTube movie recap.",
            "Use Devanagari for Hindi words and Roman script only for natural English/Hinglish words.",
        ]
    return [
        "Use grammatically correct, natural Hindi.",
        "Use Devanagari Hindi. Avoid Hinglish except proper names or unavoidable film terms.",
    ]


def genre_rules(genre: str) -> list[str]:
    profiles = {
        "auto": [
            "Infer the genre from the source chunk and adapt the tone accordingly.",
            "If the genre is unclear, use neutral simple explanatory Hinglish.",
            "Never use a dramatic movie-recap tone unless the source is actually a movie/story recap.",
        ],
        "movie-recap": [
            "Genre: movie or story recap.",
            "Sound like a friend narrating the plot clearly with some suspense and energy.",
            "Preserve plot order, character names, actions, reveals, and cause-effect.",
            "Use past-tense recap style unless the source describes a permanent rule.",
        ],
        "explainer": [
            "Genre: explainer or educational video.",
            "Use calm, simple explanatory Hinglish. Prioritize understanding over drama.",
            "Define technical ideas in easy words when needed, but do not add new claims.",
            "Keep examples and comparisons clear and short.",
        ],
        "tutorial": [
            "Genre: tutorial or how-to.",
            "Use direct step-by-step Hinglish. Make actions and UI terms clear.",
            "Keep commands, filenames, menu names, code terms, settings, and numbers accurate.",
            "Use present/imperative style when the source is instructing the viewer.",
        ],
        "news": [
            "Genre: news or current affairs.",
            "Use neutral, factual Hinglish. Do not add hype, jokes, or opinion.",
            "Preserve names, places, numbers, dates, attributions, and uncertainty.",
            "Keep claims cautious when the source says allegedly, reportedly, may, or could.",
        ],
        "gaming": [
            "Genre: gaming video or stream.",
            "Use energetic gamer Hinglish, but keep gameplay facts clear.",
            "Keep game terms, character names, items, levels, ranks, and moves accurate.",
            "Do not over-explain obvious gameplay moments.",
        ],
        "podcast": [
            "Genre: podcast, interview, or conversation.",
            "Keep the conversational flow natural and easy to listen to.",
            "Preserve speaker intent, opinions, jokes, questions, and answers without making it sound scripted.",
            "Avoid adding dramatic narration that was not in the conversation.",
        ],
    }
    return profiles.get(genre, profiles["auto"])


def tense_rules(genre: str, narration_tense: str) -> list[str]:
    if narration_tense == "past":
        return [
            "Use past tense consistently because this is a recap. Prefer tha/thi/the, hua, gaya, kar raha tha, kar diya, ho gaya.",
            "Do not write present-tense recap lines like 'dekhta hai', 'pata chalta hai', 'jaata hai', 'shuru hoti hai', or 'ban gaya hai'. Use 'dekha', 'pata chala', 'gaya', 'shuru hui thi', and 'ban chuka tha'.",
        ]
    if narration_tense == "present":
        return [
            "Use present tense consistently where natural.",
            "For tutorials, instructions, explainers, and live commentary, present/imperative phrasing is allowed.",
        ]
    if genre == "movie-recap":
        return [
            "Use past-tense recap style because this is a story recap.",
            "Use present tense only for permanent rules or general facts.",
        ]
    if genre == "tutorial":
        return [
            "Use present or imperative style when explaining steps to the viewer.",
            "Do not force past tense onto instructions.",
        ]
    if genre in {"explainer", "news", "podcast", "gaming"}:
        return [
            "Use the tense that matches the source: present for current facts/live explanation, past for completed events.",
            "Keep tense consistent inside each chunk.",
        ]
    return [
        "Use the tense that best matches the inferred genre and source meaning.",
        "Keep tense consistent inside each chunk.",
    ]


def cache_key(cue: NarrationCue, args: argparse.Namespace) -> str:
    payload = {
        "text": cue.original_text,
        "duration_seconds": round(cue.duration_seconds, 3),
        "target_words": cue.target_words,
        "min_words": cue.min_words,
        "max_words": cue.max_words,
        "text_engine": args.text_engine,
        "source_language_code": args.source_language,
        "target_language_code": args.target_language,
        "model": args.translation_model,
        "mode": args.translation_mode,
        "speaker_gender": args.speaker_gender,
        "numerals_format": args.numerals_format,
        "output_script": args.output_script,
        "chat_model": args.chat_model,
        "chat_temperature": args.chat_temperature,
        "chat_reasoning_effort": args.chat_reasoning_effort,
        "chat_max_tokens": args.chat_max_tokens,
        "chat_retries": args.chat_retries,
        "ollama_model": args.ollama_model,
        "ollama_url": args.ollama_url,
        "narration_style": args.narration_style,
        "narration_tense": args.narration_tense,
        "genre": args.genre,
        "curation_pass": args.curation_pass,
        "curation_provider": args.curation_provider,
        "curation_model": args.curation_model,
        "prompt_version": 16,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def load_cache(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def save_cache(path: Path, cache: dict[str, str]) -> None:
    path.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")


def translate_with_sarvam(text: str, args: argparse.Namespace) -> str:
    api_key = read_env(["SARVAM_API_KEY", "SARVAM_API_SUBSCRIPTION_KEY"])
    if not api_key:
        raise RuntimeError("Set SARVAM_API_KEY before translating with Sarvam.")

    payload: dict[str, Any] = {
        "input": text,
        "source_language_code": args.source_language,
        "target_language_code": args.target_language,
        "speaker_gender": args.speaker_gender,
        "mode": args.translation_mode,
        "model": args.translation_model,
        "numerals_format": args.numerals_format,
    }
    if args.output_script:
        payload["output_script"] = args.output_script

    raw = post_json_bytes(
        SARVAM_TRANSLATE_URL,
        headers={
            "api-subscription-key": api_key,
            "Content-Type": "application/json",
        },
        payload=payload,
    )
    data = json.loads(raw.decode("utf-8"))
    translated = normalize_whitespace(str(data.get("translated_text") or ""))
    if not translated:
        raise RuntimeError("Sarvam returned an empty translation.")
    return translated


def clean_json_text(text: str) -> str:
    cleaned = text.strip()
    cleaned = re.sub(r"^<think>.*?</think>", "", cleaned, flags=re.DOTALL).strip()
    cleaned = re.sub(r"^```(?:json)?", "", cleaned, flags=re.IGNORECASE).strip()
    cleaned = re.sub(r"```$", "", cleaned).strip()
    return cleaned


def parse_chat_json(text: str) -> dict[str, Any]:
    cleaned = clean_json_text(text)
    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise
        payload = json.loads(cleaned[start : end + 1])
    if not isinstance(payload, dict):
        raise ValueError("Sarvam chat response must be a JSON object.")
    return payload


def ollama_model_name(args: argparse.Namespace) -> str:
    model = args.ollama_model or args.curation_model
    if not model:
        raise RuntimeError(
            "Set --ollama-model before using --text-engine ollama or --curation-provider ollama."
        )
    return model


def post_ollama_generate(prompt: str, args: argparse.Namespace, temperature: float) -> str:
    model = ollama_model_name(args)
    request = urllib.request.Request(
        args.ollama_url,
        data=json.dumps(
            {
                "model": model,
                "prompt": prompt,
                "stream": False,
                "format": "json",
                "options": {"temperature": temperature},
            }
        ).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=300) as response:
            response_payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        raise RuntimeError(
            f"Could not reach Ollama at {args.ollama_url}. Start Ollama and pull {model} first."
        ) from exc
    return str(response_payload.get("response") or "")


def build_rewrite_prompt(
    cue: NarrationCue,
    suggested_emotion: str,
    args: argparse.Namespace,
) -> dict[str, Any]:
    return {
        "source_english": cue.original_text,
        "target_language": (
            "casual Hindi/Hinglish movie recap"
            if args.narration_style == "hinglish"
            else "Hindi, Devanagari script"
        ),
        "target_duration_seconds": round(cue.duration_seconds, 3),
        "target_hindi_words": cue.target_words,
        "minimum_hindi_words": cue.min_words,
        "maximum_hindi_words": cue.max_words,
        "word_count_note": "Count words by spaces in the Hindi sentence.",
        "suggested_emotion": suggested_emotion,
        "narration_style": args.narration_style,
        "narration_tense": args.narration_tense,
        "genre": args.genre,
        "glossary": glossary_for_style(args.narration_style),
        "allowed_emotions": EMOTIONS,
        "rules": [
            "Write natural spoken Hindi narration for a video voice-over.",
            *style_rules(args.narration_style),
            *genre_rules(args.genre),
            "Keep the core meaning, names, plot order, and important facts.",
            "Do not add names, characters, facts, or plot details that are not in the source.",
            "The glossary is only for spelling terms that already appear in the source.",
            "Prefer full complete sentences. Do not stop mid-sentence.",
            "Use one flowing sentence when possible; for chunks above 8 seconds, use at most two sentences.",
            "Keep each chunk as one connected thought group, like a human narrator talking through the scene.",
            "Use small natural pauses through commas, not hard stop-start delivery after every short idea.",
            *tense_rules(args.genre, args.narration_tense),
            "Example movie recap style: 'Gabriel Purgatory में गया, और उसको पता चला कि hell ने पहले ही कब्ज़ा कर लिया था.'",
            "Example tutorial style: 'अब settings खोलो, फिर language option में Hindi select कर लो.'",
            "Avoid extra filler, repeated phrases, and unnecessary internal full stops.",
            "If the source is too long for the duration, compress the wording naturally.",
            "If the source is too short for the duration, add a short natural connective phrase.",
            "If you use glossary terms, write them exactly as the glossary says.",
            "Do not include labels, brackets, stage directions, or SSML in the narration.",
            "Pick one emotion that matches the scene.",
            "Prefer the suggested emotion unless the source clearly demands another allowed emotion.",
            "Return only JSON.",
        ],
        "return_shape": {"emotion": "tense", "hindi": "spoken Hindi narration"},
    }


def parse_rewrite_payload(
    content: str,
    cue: NarrationCue,
    suggested_emotion: str,
    provider_name: str,
) -> tuple[str, str]:
    payload = parse_chat_json(content)
    emotion = normalize_whitespace(str(payload.get("emotion") or "neutral")).lower()
    if emotion not in EMOTIONS:
        emotion = "neutral"
    if suggested_emotion != "neutral":
        emotion = suggested_emotion
    hindi = normalize_whitespace(str(payload.get("hindi") or ""))
    if not hindi:
        raise RuntimeError(f"{provider_name} returned empty Hindi text for cue {cue.index}.")
    return hindi, emotion


def rewrite_with_sarvam_chat(cue: NarrationCue, args: argparse.Namespace) -> tuple[str, str]:
    api_key = read_env(["SARVAM_API_KEY", "SARVAM_API_SUBSCRIPTION_KEY"])
    if not api_key:
        raise RuntimeError("Set SARVAM_API_KEY before using Sarvam chat narration.")

    suggested_emotion = suggest_emotion(cue.original_text)
    user_prompt = build_rewrite_prompt(cue, suggested_emotion, args)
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
                        "You are a casual Hindi/Hinglish movie recap dubbing adapter. "
                        "You fit narration to timing budgets and choose understated emotional tone. "
                        "Return strict JSON only."
                    ),
                },
                {"role": "user", "content": json.dumps(user_prompt, ensure_ascii=False)},
            ],
        },
    )
    data = json.loads(raw.decode("utf-8"))
    content = data["choices"][0]["message"].get("content") or ""
    return parse_rewrite_payload(content, cue, suggested_emotion, "Sarvam chat")


def rewrite_with_ollama(cue: NarrationCue, args: argparse.Namespace) -> tuple[str, str]:
    suggested_emotion = suggest_emotion(cue.original_text)
    user_prompt = build_rewrite_prompt(cue, suggested_emotion, args)
    prompt = (
        "You are a casual Hindi/Hinglish dubbing adapter. "
        "Preserve the source meaning, use simple bol-chaal wording, fit the timing budget, "
        "and return strict JSON only.\n\n"
        f"{json.dumps(user_prompt, ensure_ascii=False)}"
    )
    content = post_ollama_generate(prompt, args, temperature=args.chat_temperature)
    return parse_rewrite_payload(content, cue, suggested_emotion, "Ollama")


def build_curation_prompt(
    cue: NarrationCue,
    draft_hindi: str,
    emotion: str,
    args: argparse.Namespace,
) -> dict[str, Any]:
    max_words = max(cue.max_words + 4, round(cue.max_words * 1.15))
    return {
        "source_english": cue.original_text,
        "draft_hinglish": draft_hindi,
        "target_duration_seconds": round(cue.duration_seconds, 3),
        "target_words": cue.target_words,
        "maximum_words": max_words,
        "current_emotion": emotion,
        "genre": args.genre,
        "narration_tense": args.narration_tense,
        "allowed_emotions": EMOTIONS,
        "job": (
            "Curate this draft into a very simple, easy-to-understand Hindi/Hinglish "
            "movie recap line. The draft may contain translation mistakes."
        ),
        "rules": [
            "Preserve the source meaning exactly. Fix any wrong object, name, action, or relationship from the draft.",
            "Use simple bol-chaal wording, not textbook Hindi. It should sound like a friend explaining the scene.",
            *genre_rules(args.genre),
            "Use short direct sentences. Keep who-did-what clear; repeat the name if pronouns become confusing.",
            "Do not add plot facts, names, motives, or explanations that are not in the source.",
            "Keep important domain words in easy Hinglish when natural: scene, heaven, hell, Purgatory, archangel, fallen angel, prostitution, message, vision, plan, attack, power, healing, gun, note, app, login, settings, level, match, market.",
            "Use everyday Hindi for common words: इंसान, शरीर, कमरा, सफर, कब्ज़ा, कहानी, ठिकाना, सरगना.",
            "Avoid formal words like रहस्योद्घाटन, नियति, त्रासदी, अत्यधिक, शक्तिहीन, दृढ़, प्रकट, धारण, चेतावनी if a simpler word works.",
            "Specific checks: firearms/guns means बंदूकें, not टोपी/तोपियाँ. Human desires means इंसानी चाहतें. Healing power should be healing power.",
            "Write Hindi words in Devanagari. Keep character names in Roman script.",
            *tense_rules(args.genre, args.narration_tense),
            "Do not include labels, brackets, explanations, markdown, or SSML.",
            "Return strict JSON only.",
        ],
        "return_shape": {"emotion": emotion or "tense", "hindi": "simple curated Hinglish"},
    }


def parse_curated_payload(content: str, cue: NarrationCue, emotion: str) -> tuple[str, str]:
    payload = parse_chat_json(content)
    curated = normalize_whitespace(str(payload.get("hindi") or ""))
    if not curated:
        raise RuntimeError(f"Curator returned empty Hindi text for cue {cue.index}.")
    curated_emotion = normalize_whitespace(str(payload.get("emotion") or emotion)).lower()
    if curated_emotion not in EMOTIONS:
        curated_emotion = emotion
    return curated, curated_emotion


def curate_with_ollama(
    cue: NarrationCue,
    draft_hindi: str,
    emotion: str,
    args: argparse.Namespace,
) -> tuple[str, str]:
    user_prompt = build_curation_prompt(cue, draft_hindi, emotion, args)
    prompt = (
        "You are a strict Hindi/Hinglish movie recap script editor. "
        "Fix confusing translation and make it very easy to understand. "
        "Return strict JSON only.\n\n"
        f"{json.dumps(user_prompt, ensure_ascii=False)}"
    )
    content = post_ollama_generate(prompt, args, temperature=min(args.chat_temperature, 0.2))
    return parse_curated_payload(content, cue, emotion)


def curate_with_sarvam_chat(
    cue: NarrationCue,
    draft_hindi: str,
    emotion: str,
    args: argparse.Namespace,
) -> tuple[str, str]:
    if not args.curation_pass or args.curation_provider == "none":
        return draft_hindi, emotion
    if args.curation_provider == "ollama":
        return curate_with_ollama(cue, draft_hindi, emotion, args)

    api_key = read_env(["SARVAM_API_KEY", "SARVAM_API_SUBSCRIPTION_KEY"])
    if not api_key:
        raise RuntimeError("Set SARVAM_API_KEY before using Sarvam chat narration.")

    user_prompt = build_curation_prompt(cue, draft_hindi, emotion, args)

    raw = post_json_bytes(
        SARVAM_CHAT_URL,
        headers={
            "api-subscription-key": api_key,
            "Content-Type": "application/json",
        },
        payload={
            "model": args.chat_model,
            "temperature": min(args.chat_temperature, 0.2),
            "reasoning_effort": args.chat_reasoning_effort,
            "max_tokens": args.chat_max_tokens,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a strict Hindi/Hinglish movie recap script editor. "
                        "Your job is clarity and factual faithfulness, not literal translation. "
                        "Return strict JSON only."
                    ),
                },
                {"role": "user", "content": json.dumps(user_prompt, ensure_ascii=False)},
            ],
        },
    )
    data = json.loads(raw.decode("utf-8"))
    content = data["choices"][0]["message"].get("content") or ""
    return parse_curated_payload(content, cue, emotion)


def generate_hindi_cues(cues: list[NarrationCue], args: argparse.Namespace, cache_path: Path) -> None:
    cache = load_cache(cache_path)
    uncached = 0

    for cue in cues:
        set_word_budget(cue, args)
        key = cache_key(cue, args)
        if key in cache:
            entry = cache[key]
            if isinstance(entry, dict):
                cue.translated_text = polish_hindi_text(str(entry.get("text") or ""))
                cue.emotion = normalize_whitespace(str(entry.get("emotion") or "neutral")).lower()
            else:
                cue.translated_text = polish_hindi_text(str(entry))
                cue.emotion = "neutral"
            print(f"{args.text_engine}: {cue.index}/{len(cues)} cached")
            continue

        if args.text_engine in {"sarvam-chat", "ollama"}:
            last_error: Exception | None = None
            for attempt in range(1, args.chat_retries + 1):
                try:
                    if args.text_engine == "ollama":
                        cue.translated_text, cue.emotion = rewrite_with_ollama(cue, args)
                    else:
                        cue.translated_text, cue.emotion = rewrite_with_sarvam_chat(cue, args)
                    cue.translated_text = polish_hindi_text(cue.translated_text)
                    cue.translated_text, cue.emotion = curate_with_sarvam_chat(
                        cue,
                        cue.translated_text,
                        cue.emotion,
                        args,
                    )
                    cue.translated_text = polish_hindi_text(cue.translated_text)
                    validation_errors = validate_narration_text(cue.translated_text, args)
                    if validation_errors:
                        raise ValueError("; ".join(validation_errors))
                    last_error = None
                    break
                except Exception as exc:
                    last_error = exc
                    print(
                        f"{args.text_engine}: cue {cue.index} attempt "
                        f"{attempt}/{args.chat_retries} failed: {exc}"
                    )
                    if attempt < args.chat_retries:
                        time.sleep(min(10.0, attempt * 2.0))
            if last_error is not None:
                raise last_error
        else:
            cue.translated_text = translate_with_sarvam(cue.original_text, args)
            cue.emotion = "neutral"
        cue.translated_text = polish_hindi_text(cue.translated_text)

        cache[key] = {
            "text": cue.translated_text,
            "emotion": cue.emotion,
            "target_words": cue.target_words,
            "min_words": cue.min_words,
            "max_words": cue.max_words,
        }
        uncached += 1
        print(f"{args.text_engine}: {cue.index}/{len(cues)} generated")
        save_cache(cache_path, cache)
        if args.sleep_between_requests:
            time.sleep(args.sleep_between_requests)

    if uncached == 0:
        save_cache(cache_path, cache)


def write_timeline(cues: list[NarrationCue], path: Path) -> None:
    payload = []
    for cue in cues:
        start = seconds_to_timestamp(cue.start_seconds)
        end = seconds_to_timestamp(cue.end_seconds)
        payload.append(
            {
                "index": cue.index,
                "start": start,
                "end": end,
                "duration_seconds": round(cue.duration_seconds, 3),
                "original_words": spoken_word_count(cue.original_text),
                "paraphrased_words": spoken_word_count(cue.translated_text),
                "emotion": cue.emotion,
                "target_hindi_words": cue.target_words,
                "min_hindi_words": cue.min_words,
                "max_hindi_words": cue.max_words,
                "original_text": cue.original_text,
                "paraphrased_text": cue.translated_text,
            }
        )
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_srt(cues: list[NarrationCue], path: Path, line_width: int) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as file:
        for cue in cues:
            file.write(f"{cue.index}\n")
            file.write(f"{seconds_to_timestamp(cue.start_seconds)} --> {seconds_to_timestamp(cue.end_seconds)}\n")
            file.write(f"{wrap_caption_text(cue.translated_text, line_width)}\n\n")


def default_output_path(input_path: Path, suffix: str) -> Path:
    return input_path.with_name(f"{input_path.stem}{suffix}")


def main() -> None:
    loaded_env_files = load_local_env()

    parser = argparse.ArgumentParser(
        description="Build a sentence-level Hindi narration timeline from overlapping SRT captions."
    )
    parser.add_argument("srt_file", type=Path, help="Original SRT subtitle file")
    parser.add_argument("--output-json", type=Path, help="Output .hi.narration.timeline.json path")
    parser.add_argument("--output-srt", type=Path, help="Output .hi.narration.srt path")
    parser.add_argument("--cache-file", type=Path, help="Translation cache path")
    parser.add_argument("--limit", type=int, help="Translate only the first N narration cues")
    parser.add_argument("--source-language", default="auto")
    parser.add_argument("--target-language", default="hi-IN")
    parser.add_argument(
        "--narration-style",
        choices=["hinglish", "natural-hindi"],
        default="hinglish",
        help="Speech register for Sarvam chat narration.",
    )
    parser.add_argument(
        "--narration-tense",
        choices=["auto", "past", "present"],
        default="auto",
        help="Narration tense to keep consistent across cues.",
    )
    parser.add_argument(
        "--genre",
        choices=GENRES,
        default="auto",
        help="Genre profile for tone, vocabulary, and tense handling.",
    )
    parser.add_argument(
        "--text-engine",
        choices=["sarvam-chat", "ollama", "translate"],
        default="sarvam-chat",
        help="Use Sarvam chat, local Ollama, or direct Sarvam translation.",
    )
    parser.add_argument("--chat-model", default="sarvam-m")
    parser.add_argument("--chat-temperature", type=float, default=0.25)
    parser.add_argument(
        "--chat-reasoning-effort",
        choices=["low", "medium", "high"],
        default="low",
    )
    parser.add_argument("--chat-max-tokens", type=int, default=1800)
    parser.add_argument("--chat-retries", type=int, default=5)
    parser.add_argument(
        "--curation-pass",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run a second LLM pass to simplify and fact-check the Hinglish script.",
    )
    parser.add_argument(
        "--curation-provider",
        choices=["sarvam", "ollama", "none"],
        default="sarvam",
        help="Provider for the curation pass.",
    )
    parser.add_argument(
        "--curation-model",
        help="Model for --curation-provider ollama, for example llama3.1.",
    )
    parser.add_argument(
        "--ollama-model",
        help="Model for --text-engine ollama or Ollama curation, for example llama3.1.",
    )
    parser.add_argument(
        "--ollama-url",
        default="http://localhost:11434/api/generate",
        help="Ollama generate endpoint for local narration/curation.",
    )
    parser.add_argument("--translation-model", default="mayura:v1")
    parser.add_argument("--translation-mode", default="classic-colloquial")
    parser.add_argument("--speaker-gender", choices=["Male", "Female"], default="Male")
    parser.add_argument("--numerals-format", choices=["international", "native"], default="international")
    parser.add_argument("--output-script", choices=["roman", "fully-native", "spoken-form-in-native"])
    parser.add_argument("--min-chunk-seconds", type=float, default=10.0)
    parser.add_argument("--max-chunk-seconds", type=float, default=18.0)
    parser.add_argument("--max-chunk-words", type=int, default=70)
    parser.add_argument("--max-gap-seconds", type=float, default=1.0)
    parser.add_argument(
        "--target-hindi-words-per-second",
        type=float,
        default=2.7,
        help="Script budget before TTS. Lower values create shorter Hindi lines.",
    )
    parser.add_argument("--line-width", type=int, default=42)
    parser.add_argument("--sleep-between-requests", type=float, default=0.0)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    input_path = args.srt_file.resolve()
    if not input_path.exists():
        raise FileNotFoundError(input_path)

    output_json = (
        args.output_json or default_output_path(input_path, ".hi.narration.timeline.json")
    ).resolve()
    output_srt = (args.output_srt or default_output_path(input_path, ".hi.narration.srt")).resolve()
    cache_file = (
        args.cache_file or default_output_path(input_path, ".hi.narration-cache.json")
    ).resolve()

    for path in [output_json, output_srt]:
        if path.exists() and not args.overwrite:
            raise FileExistsError(f"{path} already exists. Use --overwrite to replace it.")

    cues = parse_srt(input_path)
    tokens = build_timed_tokens(cues)
    sentence_cues = split_sentence_cues(tokens)
    narration_cues = group_short_cues(
        sentence_cues,
        min_seconds=args.min_chunk_seconds,
        max_seconds=args.max_chunk_seconds,
        max_words=args.max_chunk_words,
    )
    smooth_cue_gaps(narration_cues, args.max_gap_seconds)
    if args.limit:
        narration_cues = narration_cues[: args.limit]

    print(f"Loaded {len(cues)} source captions from {input_path}")
    print(f"Built {len(narration_cues)} complete-sentence narration cues")
    for env_file in loaded_env_files:
        print(f"Loaded env file: {env_file}")

    generate_hindi_cues(narration_cues, args, cache_file)
    write_timeline(narration_cues, output_json)
    write_srt(narration_cues, output_srt, args.line_width)

    print(f"Hindi narration timeline saved: {output_json}")
    print(f"Hindi narration SRT saved: {output_srt}")
    print(f"Translation cache saved: {cache_file}")


if __name__ == "__main__":
    main()
