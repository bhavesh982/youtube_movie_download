import re
from pathlib import Path

from paraphrase_captions import normalize_whitespace, parse_srt, timestamp_to_seconds, write_srt


PHRASE_REPLACEMENTS = [
    ("तो आज मैं एक्सप्लेन करने वाला हूं", "आज मैं आपको सुनाने वाला हूं"),
    ("सबसे खौफनाक मूवी", "सबसे रूह कंपा देने वाली movie"),
    ("यह मूवी इतनी डरावनी है", "यह movie इतनी खौफनाक है"),
    ("अपने आसपास कुछ अजीब सा महसूस होने", "अपने आसपास एक अजीब सी ठंडक"),
    ("यह कहानी है एक बच्ची की", "यह दहशत भरी कहानी है एक छोटी बच्ची की"),
    ("लगेगा। यह कहानी", "महसूस होगी। यह कहानी"),
    ("लगेगा। यह दहशत", "महसूस होगी। यह दहशत"),
    ("जिसके अंदर आ जाता है एक शैतान", "जिसके शरीर में उतर आता है एक शैतानी साया"),
    ("पूरे गांव में क्या-क्या आतंक", "पूरे गांव में कैसा खौफनाक आतंक"),
    ("रोंगटे खड़े कर देता है", "रूह तक जमा देता है"),
    ("एक सच्ची घटना पर आधारित है", "एक ऐसी घटना से जुड़ी है जिसे लोग आज भी डरकर याद करते हैं"),
    ("सच्ची घटना पर आधारित है", "ऐसी घटना से जुड़ी है जिसे लोग आज भी डरकर याद करते हैं"),
    ("अंधेरा होते ही", "शाम ढलते ही"),
    ("बच्चों को घरों में बंद कर दिया जाता है", "बच्चों को घरों के अंदर कैद कर दिया जाता है"),
    ("रात में खेतों के बीच", "रात के अंधेरे में खेतों के बीच"),
    ("एक बच्ची भटकती है", "एक छोटी बच्ची का साया भटकता है"),
    ("अंदर तक हिला देगी", "अंदर तक सिहरा देगी"),
    ("छोटे से शांत से गांव", "बाहर से शांत दिखने वाले छोटे से गांव"),
    ("सख्त लहजे में चेतावनी", "डरे हुए सख्त लहजे में चेतावनी"),
    ("अंधेरा होने वाला है", "अंधेरा घिरने वाला है"),
    ("चारों तरफ अंधेरा छा जाता है", "चारों तरफ ऐसा अंधेरा फैल जाता है जैसे खेत सांस रोककर खड़े हों"),
    ("अजीब सी बच्ची", "बेहद अजीब और डरावनी बच्ची"),
    ("डरावने साए", "काले साए"),
    ("खौफनाक मंजर", "रूह जमा देने वाला मंजर"),
    ("रूह तक कांप उठती है", "रूह शरीर छोड़ने को हो जाती है"),
    ("मौत नहीं हो जाती", "सांस हमेशा के लिए बंद नहीं हो जाती"),
    ("जान बचाकर", "अपनी जान बचाने के लिए"),
    ("ढेर सारा खून", "हर तरफ खून ही खून"),
    ("सड़ी गली लाश", "सड़ी-गली, बेजान लाश"),
    ("होश उड़ जाते हैं", "पैरों तले जमीन खिसक जाती है"),
    ("काले जादू", "काले और शैतानी जादू"),
    ("भयानक सौदा", "रूह कंपा देने वाला शैतानी सौदा"),
    ("शैतान की बेटी", "शैतान की औलाद"),
    ("खौफनाक रिचुअल", "काला और खौफनाक रिचुअल"),
    ("शैतानी शक्तियों", "नर्क जैसी शैतानी शक्तियों"),
    ("डर जाती है", "सहम जाती है"),
    ("डर के मारे", "दहशत के मारे"),
    ("पूरी तरह घबरा", "पूरी तरह दहशत में"),
    ("आत्मा", "भटकती आत्मा"),
    ("कब्जा", "काला कब्जा"),
    ("कत्ल", "बेरहम कत्ल"),
    ("हत्या", "खौफनाक हत्या"),
    ("बेहोश", "बेसुध"),
    ("दर्दनाक", "बेहद दर्दनाक"),
]

WORD_REPLACEMENTS = {
    "डरावनी": "खौफनाक",
    "डरावना": "खौफनाक",
    "मूवी": "movie",
    "वीडियो": "video",
}


def scary_line(text: str) -> str:
    text = text.replace("[संगीत]", "")
    text = normalize_whitespace(text)
    if not text:
        return ""

    for old, new in PHRASE_REPLACEMENTS:
        text = text.replace(old, new)
    for old, new in WORD_REPLACEMENTS.items():
        text = re.sub(rf"(?<!\w){re.escape(old)}(?!\w)", new, text)
    text = text.replace("महसूस होने लगेगा", "महसूस होने लगेगी")
    text = text.replace("दहशत में जाता है", "दहशत में आ जाता है")
    text = text.replace("किसी इंसान जैसी कप", "किसी इंसान जैसी कम")
    return normalize_whitespace(text.replace("। ।", "।"))


def main() -> None:
    src = next(Path("downloads").glob("*abNG-Hra9L8*.hi-orig.srt"))
    stem = src.with_suffix("").name
    out_srt = src.with_name(stem + ".scary-paraphrased.srt")
    out_txt = src.with_name(stem + ".scary-script.txt")
    preview_txt = src.with_name(stem + ".scary-preview.txt")

    cues = parse_srt(src)
    paraphrased = {cue.index: scary_line(cue.text) for cue in cues}
    write_srt(cues, paraphrased, out_srt, 46)

    blocks = []
    current = []
    current_start = 0.0
    last_seen = set()
    for cue in cues:
        start = timestamp_to_seconds(cue.start)
        line = paraphrased[cue.index]
        if not line:
            continue
        fingerprint = re.sub(r"\W+", "", line)[:35]
        if fingerprint in last_seen:
            continue
        last_seen.add(fingerprint)
        if start - current_start > 90 and current:
            blocks.append(normalize_whitespace(" ".join(current)))
            current = []
            current_start = start
            last_seen = {fingerprint}
        current.append(line)
    if current:
        blocks.append(normalize_whitespace(" ".join(current)))

    opening = [
        "TITLE: सुमाला - वह बच्ची जिसके अंदर शैतान उतर आया",
        "",
        (
            "आज की कहानी इंडोनेशिया के उस गांव से शुरू होती है, जहां शाम ढलते ही "
            "दरवाजे बंद कर दिए जाते हैं। वजह सिर्फ अंधेरा नहीं, बल्कि खेतों के बीच "
            "भटकती एक बच्ची का साया है। लोग कहते हैं, अगर वह तुम्हें दिख जाए, तो "
            "वापस लौटना तुम्हारे हाथ में नहीं रहता।"
        ),
        "",
    ]
    script_text = "\n\n".join(opening + blocks)
    script_text = script_text.replace("ठंडक लगेगा", "ठंडक महसूस होगी")
    script_text = script_text.replace("महसूस होने लगेगा", "महसूस होगी")
    script_text = script_text.replace("दहशत में जाता है", "दहशत में आ जाता है")
    out_txt.write_text(script_text, encoding="utf-8")
    preview_txt.write_text("\n\n".join(opening + blocks[:3]), encoding="utf-8")

    print(f"Source: {src}")
    print(f"Wrote SRT: {out_srt}")
    print(f"Wrote script: {out_txt}")
    print(f"Wrote preview: {preview_txt}")
    print(f"Cues: {len(cues)}")
    print(f"Blocks: {len(blocks)}")


if __name__ == "__main__":
    main()
