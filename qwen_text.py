"""Post-processing for Qwen3-ASR output.

Kept separate from text_utils so the Whisper pipeline is unchanged. Whisper's
loop-detection rules (word_repeat, phrase_repeat, ...) are NOT applied: Qwen3
does not loop the way Whisper does, and those rules discarded a correct 67 s
English transcript ("... the Jira search ... the Jira search ...").

Defaults match the Whisper output style the user is used to:
  - standalone fillers removed (嗯 / 呃 / um ...), but never inside words
    (额外) and never sentence particles (好啊),
  - no space between CJK and Latin text ("这个commit的情况").
"""

from __future__ import annotations

import re

from text_utils import (
    OVERLAP_STRIP_CHARS,
    _HALLUCINATION_PHRASES,
    _HALLUCINATION_SUBSTRINGS,
    convert_t2s,
)

_CJK = r"\u4e00-\u9fff\u3400-\u4dbf"
_CJK_PUNCT = r"\u3000-\u303f\uff00-\uffef"
_PUNCT = r"，。、；：！？,.;:!?"

# Bare hesitation fillers only (not 啊 — usually a sentence particle).
_FILLER = r"(?:嗯|呃|额|唔|um|uh|uhm|erm|hmm)"
_FILLER_RE = re.compile(
    rf"(?:(?<=^)|(?<=[\s{_PUNCT}]))(?:{_FILLER})+(?=[\s{_PUNCT}]|$)[{_PUNCT}]?\s*",
    re.IGNORECASE,
)

_SPACE_CJK_LATIN = re.compile(rf"(?<=[{_CJK}{_CJK_PUNCT}])\s+(?=[A-Za-z0-9])")
_SPACE_LATIN_CJK = re.compile(rf"(?<=[A-Za-z0-9.,!?;:'\"%)\]])\s+(?=[{_CJK}{_CJK_PUNCT}])")
_SPACE_CJK_CJK = re.compile(rf"(?<=[{_CJK}{_CJK_PUNCT}])\s+(?=[{_CJK}{_CJK_PUNCT}])")

# Whisper's list misses this outro hallucination seen in real comparisons.
_EXTRA_PHRASES = {"谢谢大家", "谢谢观看", "感谢观看"}


# ── Stutter repeats ("我我我们", "I I", "被借走，被借走") ──
# Only repeats that sit right next to each other. Chinese has many normal
# reduplications (看看, 找找, 整整, 慢慢, 大段大段, 什么什么), so 1- and 2-character
# repeats are collapsed only for words that are never doubled on purpose.
_STUTTER_CHARS = "我你他她它们这那会不没去在要就也都把被跟有让"
_STUTTER_WORDS = ("这个", "那个", "就是", "然后", "我们", "你们", "他们", "她们", "它们",
                  "我的", "你的", "他的", "给我", "可以", "因为", "所以", "但是", "如果",
                  "这样", "那样", "还是", "已经", "应该")
# grammatical ("had had", "that that") or emphasis ("very very important")
_KEEP_DOUBLED_EN = {"had", "that", "very", "really", "so", "bye", "ha"}
_NUMERALS = set("零一二三四五六七八九十百千万两")
_SEP = r"[，,、 ]"
_CLAUSE_END = rf"(?=[{_PUNCT}\s]|$)"
# Back to back: always a stutter. With a comma between: only when the clause
# ends after the repeat ("被借走，被借走，"), not "一个座位，一个座位对应…".
_REPEAT_PHRASE = re.compile(rf"([{_CJK}]{{3,8}})(?:\1)+")
_REPEAT_PHRASE_SEP = re.compile(rf"([{_CJK}]{{3,8}})(?:{_SEP}\1)+{_CLAUSE_END}")
_REPEAT_WORD = re.compile(rf"({'|'.join(_STUTTER_WORDS)})(?:{_SEP}?\1)+")
_REPEAT_CHAR = re.compile(rf"([{_STUTTER_CHARS}])\1+")
_REPEAT_EN = re.compile(r"\b([A-Za-z]+)(?:\s+\1\b)+", re.IGNORECASE)


def _keep_first_en(m: re.Match) -> str:
    word = m.group(1)
    if word.lower() in _KEEP_DOUBLED_EN or (len(word) == 1 and word.lower() not in "ai"):
        return m.group(0)                      # "A P P" spelled out is not a stutter
    return word


def _keep_first_cjk(m: re.Match) -> str:
    phrase = m.group(1)
    if sum(ch in _NUMERALS for ch in phrase) >= 2:
        return m.group(0)                      # 五月十九、五月二十 is a list, not a stutter
    return phrase


def collapse_repeats(text: str) -> str:
    """Remove stutter repeats from a final transcript; keep normal reduplication."""
    out = _REPEAT_PHRASE.sub(_keep_first_cjk, text)
    out = _REPEAT_PHRASE_SEP.sub(_keep_first_cjk, out)
    out = _REPEAT_WORD.sub(r"\1", out)
    out = _REPEAT_CHAR.sub(r"\1", out)
    return _REPEAT_EN.sub(_keep_first_en, out)


def strip_fillers(text: str) -> str:
    return _FILLER_RE.sub("", text).strip()


def tighten_spacing(text: str) -> str:
    text = _SPACE_CJK_LATIN.sub("", text)
    text = _SPACE_LATIN_CJK.sub("", text)
    return _SPACE_CJK_CJK.sub("", text)


def is_qwen_hallucination(text: str) -> bool:
    bare = text.lower().strip(" .!,。，！?？")
    if bare in _HALLUCINATION_PHRASES or bare in _EXTRA_PHRASES:
        return True
    return any(sub in text for sub in _HALLUCINATION_SUBSTRINGS)


# People repeat 2-4 times on purpose ("silly, silly, silly", "no no no");
# a looping decoder repeats dozens of times (2026-10-29: 我们 x ~225).
LOOP_MIN_REPEATS = 6
SHORT_UNIT_MIN_REPEATS = 12   # 1-2 chars: 哈哈哈哈哈哈 / 对对对对对对 are speech
_LOOP_MAX_UNIT = 80
_TAIL_PUNCT = " ,，。.!！?？"


def trim_runaway_loop(text: str) -> str:
    """Cut a tail repeated LOOP_MIN_REPEATS+ times down to one copy.

    Replaces Whisper's strip_trailing_repetition for Qwen3: that rule deleted
    any tail repeated 3+ times, so "Silly, silly, silly." became ""
    (2026-11-07). Matching ignores case, spaces and punctuation, like it did.
    """
    stripped = text.rstrip()
    norm, pos = [], []                       # normalized char -> index in stripped
    for i, ch in enumerate(stripped):
        if ch not in OVERLAP_STRIP_CHARS:
            norm.append(ch.lower())
            pos.append(i)
    norm_s = "".join(norm)
    best = None                              # (start of the repeated run, end of first copy)
    for unit_len in range(1, min(_LOOP_MAX_UNIT, len(norm_s) // LOOP_MIN_REPEATS) + 1):
        unit = norm_s[-unit_len:]
        start = len(norm_s)
        count = 0
        while start >= unit_len and norm_s[start - unit_len:start] == unit:
            count += 1
            start -= unit_len
        needed = SHORT_UNIT_MIN_REPEATS if unit_len <= 2 else LOOP_MIN_REPEATS
        if count >= needed and (best is None or start < best[0]):
            best = (start, start + unit_len)
    if best is None:
        return text
    first_end = best[1]
    kept = stripped[:pos[first_end - 1] + 1].rstrip()   # text up to the end of one copy
    tail = stripped[len(stripped.rstrip(_TAIL_PUNCT)):].strip()
    return kept + tail[:1]                   # keep the sentence's final punctuation


# English mode (Language menu): ASCII punctuation, basic sentence case.
_CJK_TO_ASCII = str.maketrans({
    "，": ",", "。": ".", "！": "!", "？": "?", "：": ":", "；": ";", "、": ",",
    "（": "(", "）": ")", "“": '"', "”": '"', "‘": "'", "’": "'", "「": '"', "」": '"',
    "\u3000": " ",
})
# Spacing is only added around punctuation that was CJK: ASCII in the decode
# ("Node.js", "3.5", "e.g.") is left exactly as it is.
_CJK_CLOSE = "，。！？：；、）”’」"
_SPACE_BEFORE_CJK_PUNCT = re.compile(rf" +(?=[{_CJK_CLOSE}])")
_SPACE_AFTER_CJK_PUNCT = re.compile(rf"([{_CJK_CLOSE}])(?=[A-Za-z0-9（(“‘「])")
_SPACE_BEFORE_CJK_OPEN = re.compile(r"(?<=[^\s（“‘「(])([（“‘「])")
_MULTI_SPACE = re.compile(r" {2,}")
_SENTENCE_START = re.compile(r"(^|[.!?]\s+)([a-z])([A-Za-z]*)")


def _capitalize(m: re.Match) -> str:
    lead, first, rest = m.groups()
    if any(c.isupper() for c in rest):   # iPhone, eBay: leave brand casing alone
        return m.group(0)
    return lead + first.upper() + rest


def english_cleanup(text: str) -> str:
    """CJK punctuation -> ASCII (with a space before a following word),
    single spaces, and a capital letter at each sentence start."""
    text = _SPACE_BEFORE_CJK_PUNCT.sub("", text or "")
    text = _SPACE_AFTER_CJK_PUNCT.sub(r"\1 ", text)
    text = _SPACE_BEFORE_CJK_OPEN.sub(r" \1", text)
    text = _MULTI_SPACE.sub(" ", text.translate(_CJK_TO_ASCII)).strip()
    return _SENTENCE_START.sub(_capitalize, text)


def cleanup_language(setting: str | None, detected: str | None) -> str:
    """Cleanup to apply to one result. English mode follows what the model
    detected: Chinese speech keeps the mixed-mode (Chinese) cleanup, so it is
    shown as spoken; English or unknown gets the English cleanup. Every other
    setting keeps the mixed-mode cleanup, whatever was detected."""
    if setting == "en":
        return "en+zh" if detected == "zh" else "en"
    return "en+zh"


def script_cleanup(text: str, language: str | None = None) -> str:
    """Raw-decode cleanup: English cleanup for "en", else Traditional -> Simplified."""
    if language == "en":
        return english_cleanup(text)
    return convert_t2s(text)


def postprocess(text: str, strip_filler_words: bool = True, tight: bool = True,
                collapse: bool = False, language: str = "en+zh") -> str:
    """language="en" skips convert_t2s and applies english_cleanup last;
    "en+zh" (default) is the original Chinese-first output, unchanged."""
    english = language == "en"
    text = (text or "").strip()
    if not english:
        text = convert_t2s(text)
    text = trim_runaway_loop(text)
    if strip_filler_words:
        text = strip_fillers(text)
    if collapse:
        text = collapse_repeats(text)
    if tight:
        text = tighten_spacing(text)
    if english:
        text = english_cleanup(text)
    text = text.strip()
    if not text.strip(_PUNCT + " "):
        return ""
    if is_qwen_hallucination(text):
        return ""
    return text
