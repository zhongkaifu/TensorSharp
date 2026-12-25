"""Matching of recognized text against the strings a prompt asked for (score.py's OCR score). Standard library only."""
import unicodedata


def normalize(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    return "".join(ch for ch in text if unicodedata.category(ch)[0] in ("L", "N"))


def substring_distance(needle, hay):
    """Smallest edit distance between `needle` and any substring of `hay` (Sellers)."""
    if not needle:
        return 0
    previous = [0] * (len(hay) + 1)
    for i, a in enumerate(needle, 1):
        current = [i] + [0] * len(hay)
        for j, b in enumerate(hay, 1):
            current[j] = min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (a != b))
        previous = current
    return min(previous)


def ocr_scores(expected, lines):
    hay = normalize("".join(line["text"] for line in lines))
    per = []
    for item in expected:
        spellings = item if isinstance(item, list) else [item]
        best = None
        for spelling in spellings:
            needle = normalize(spelling)
            distance = substring_distance(needle, hay)
            similarity = max(0.0, 1.0 - distance / max(1, len(needle)))
            candidate = {"expected": spellings[0], "matched_spelling": spelling, "exact": needle in hay, "similarity": similarity}
            if best is None or (candidate["exact"], candidate["similarity"]) > (best["exact"], best["similarity"]):
                best = candidate
        per.append(best)
    return {"ocr_exact": sum(p["exact"] for p in per) / len(per), "ocr_similarity": sum(p["similarity"] for p in per) / len(per),
            "ocr_strings": per, "ocr_text": [line["text"] for line in lines]}
