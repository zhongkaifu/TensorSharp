"""Scorers of the multimodal suite: every answer is checked by program against a value the generator knows.

The suite asks for short answers ("Answer with only the number, in digits."), and a scorer has to decide what still counts
as that answer. The rules below follow from the tasks, not from any model's habits, and are the same for every engine:

  ocr         An exact transcription. Scored after: Unicode NFKC, a surrounding code fence / quotes / asterisks / backticks
              removed (a wrapper around the answer is not part of the transcription), every whitespace run collapsed to
              one space (line breaks in the picture are layout), and ONE final period dropped from both sides (terminal
              punctuation is not scored). Case and inner punctuation count. With zh=True the Chinese normalizer is used
              instead: NFKC (full-width forms become ASCII), then every whitespace, punctuation and symbol character
              is dropped, because Chinese text has no meaningful spacing and its punctuation has interchangeable
              full-width and half-width forms.
  cer         Character error rate of the same normalized strings: edit distance / reference length, clipped to 1.
  text        The answer contains the expected text as whole words, case-insensitively (labels and codes: an answer
              "The code is QX7-4821-MB." names the code). Chinese (zh=True): substring of the Chinese-normalized answer.
  choice      A closed set (colors, shapes, on/off, tab names, weekdays): the answer must name the expected option and
              no other option of the set, as whole words (aliases such as gray / grey count as the same option). An
              answer that lists several candidates is wrong.
  number      The LAST standalone number in the answer equals the expected one (the convention of
              eng/validation/openai-task-eval.py). Thousands separators are read; a number glued to letters ("Q3") is
              not a number. Without any digits, an English number word (zero .. twenty) or a simple Chinese numeral is
              read instead. The generator never asks for the value that comes last in reading order, so a dump of every
              number in the picture does not pass.
  digits      A spoken digit string: number words become digits, everything that is not a digit is dropped, and the
              result must equal the expected string.
  transcript  A spoken sentence: NFKC, case-insensitive, punctuation dropped, whitespace collapsed, then equal.

Every scorer returns (ok, why); `why` is a short human-readable reason kept in the sample row.
"""
from __future__ import annotations

import re
import unicodedata

_FENCE = re.compile(r"^```[A-Za-z0-9_-]*[ \t]*\n?|\n?```$")
_WRAPPERS = "`*\"'“”‘’ \t\r\n"
_NUMBER = re.compile(r"(?<![A-Za-z0-9_.,])[-−]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?![A-Za-z0-9_])")
_WORDS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
          "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
          "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20}
_ZH_DIGITS = {"零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}


def nfkc(text: str) -> str:
    return unicodedata.normalize("NFKC", text or "")


def unwrap(text: str) -> str:
    """The answer without a surrounding code fence, quotes, asterisks or backticks."""
    text = nfkc(text).strip()
    text = _FENCE.sub("", text).strip()
    return text.strip(_WRAPPERS)


def normalize_ocr(text: str) -> str:
    """Case-sensitive: wrapper removed, whitespace collapsed, one final period dropped."""
    text = re.sub(r"\s+", " ", unwrap(text)).strip()
    return text[:-1].rstrip() if text.endswith(".") else text


def normalize_zh(text: str) -> str:
    """NFKC, then only letters, marks and digits are kept (no whitespace, punctuation or symbols); case-insensitive."""
    return "".join(ch for ch in nfkc(text) if unicodedata.category(ch)[0] in "LMN").casefold()


def normalize_text(text: str) -> str:
    """Case-insensitive, wrapper removed, whitespace collapsed, curly quotes made straight."""
    text = unwrap(text).replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", text).strip().casefold()


def normalize_transcript(text: str) -> str:
    text = "".join(" " if unicodedata.category(ch)[0] in "PS" else ch for ch in nfkc(text))
    return re.sub(r"\s+", " ", text).strip().casefold()


def edit_distance(a: str, b: str) -> int:
    """Levenshtein distance (insert, delete, substitute = 1 each)."""
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        current = [i]
        for j, cb in enumerate(b, start=1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


def cer(answer: str, expected: str, zh: bool = False) -> float:
    """Character error rate of the normalized transcription, clipped to 1."""
    normalize = normalize_zh if zh else normalize_ocr
    reference = normalize(expected)
    return min(1.0, edit_distance(normalize(answer), reference) / max(1, len(reference)))


def _has_word(haystack: str, needle: str) -> bool:
    """`needle` occurs in `haystack` and is not glued to an ASCII letter or digit on either side. Non-ASCII needles
    (Chinese) are plain substrings: that script has no word boundaries."""
    if not needle:
        return False
    if all(ord(ch) < 128 for ch in needle):
        return re.search(r"(?<![a-z0-9])" + re.escape(needle) + r"(?![a-z0-9])", haystack) is not None
    return needle in haystack


def numbers(text: str) -> list:
    """Standalone numbers of the text, in order."""
    found = []
    for match in _NUMBER.finditer(nfkc(text)):
        found.append(float(match.group(0).replace(",", "").replace("−", "-")))
    return found


def _word_number(text: str):
    words = re.findall(r"[a-z]+", nfkc(text).casefold())
    spoken = [_WORDS[w] for w in words if w in _WORDS]
    if spoken:
        return float(spoken[-1])
    runs = re.findall("[零〇一二两三四五六七八九十]+", nfkc(text))
    if runs:
        run = runs[-1]
        if "十" in run:
            tens, _, ones = run.partition("十")
            if len(tens) > 1 or len(ones) > 1:
                return None
            return float((_ZH_DIGITS[tens] if tens else 1) * 10 + (_ZH_DIGITS[ones] if ones else 0))
        if len(run) == 1:
            return float(_ZH_DIGITS[run])
    return None


def score_number(answer: str, expected, tolerance: float = 1e-6) -> tuple:
    found = numbers(answer)
    got = found[-1] if found else _word_number(answer)
    if got is None:
        return False, f"no number in the answer, want {expected}"
    return abs(got - float(expected)) <= tolerance, f"got {got:g}, want {float(expected):g}"


def score_ocr(answer: str, expected: str, zh: bool = False) -> tuple:
    normalize = normalize_zh if zh else normalize_ocr
    got, want = normalize(answer), normalize(expected)
    if got == want:
        return True, "exact"
    return False, f"edit distance {edit_distance(got, want)} over {len(want)} characters"


def score_text(answer: str, expected: str, zh: bool = False) -> tuple:
    if zh:
        ok = normalize_zh(expected) in normalize_zh(answer)
    else:
        ok = _has_word(normalize_text(answer), normalize_text(expected))
    return ok, "contains the expected text" if ok else f"the expected text {expected!r} is not in the answer"


def score_choice(answer: str, expected: str, options, aliases=None) -> tuple:
    """options: the canonical names of the closed set; aliases: {canonical: [other spellings]}."""
    aliases = aliases or {}
    latin, chinese = normalize_text(answer), normalize_zh(answer)
    named = []
    for option in options:
        spellings = [option] + list(aliases.get(option, []))
        if any(_has_word(latin, normalize_text(s)) if all(ord(c) < 128 for c in s) else normalize_zh(s) in chinese
               for s in spellings):
            named.append(option)
    if named == [expected]:
        return True, f"names {expected}"
    return False, f"names {named or 'no option'}, want only {expected}"


def score_digits(answer: str, expected: str) -> tuple:
    text = nfkc(answer).casefold()
    for word, value in _WORDS.items():
        if value < 10:
            text = re.sub(r"(?<![a-z])" + word + r"(?![a-z])", str(value), text)
    got = "".join(ch for ch in text if ch.isdigit())
    return got == str(expected), f"got {got or 'no digits'}, want {expected}"


def score_transcript(answer: str, expected: str) -> tuple:
    got, want = normalize_transcript(answer), normalize_transcript(expected)
    if got == want:
        return True, "exact"
    return False, f"edit distance {edit_distance(got, want)} over {len(want)} characters"


SCORERS = {"ocr": score_ocr, "text": score_text, "choice": score_choice, "number": score_number,
           "digits": score_digits, "transcript": score_transcript}


def score(scorer: str, answer: str, expected, **args) -> tuple:
    """(ok, why) of `answer` under the named scorer; args are the scorer's keyword arguments from the manifest."""
    if scorer not in SCORERS:
        raise ValueError(f"unknown scorer {scorer!r} (have {sorted(SCORERS)})")
    return SCORERS[scorer](answer or "", expected, **args)
