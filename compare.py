"""Reproduce the matched pilot comparison offline from the published logs."""
import json
from collections import Counter
from pathlib import Path

from metrics import report


def load(*files):
    rows = {}
    for file in files:
        for line in (Path(__file__).parent / "results" / file).read_text().splitlines():
            row = json.loads(line)
            key = row["sha256"]
            if key in rows or "error" in row:
                raise ValueError(f"Duplicate or failed input in {file}: {key}")
            rows[key] = row
    return rows


def compare(vita, sarvam):
    if vita.keys() != sarvam.keys() or len(vita) != 200:
        raise ValueError("Expected 200 matched inputs")
    counts = Counter()
    pooled = []
    for key, v in vita.items():
        s = sarvam[key]
        if any(v[k] != s[k] for k in ("kind", "source", "lang", "words", "chars")):
            raise ValueError(f"Reference metadata differs for {key}")
        counts["sarvam_faster"] += s["ms"] < v["ms"]
        if v["kind"] == "speech":
            winner = "tie" if v["we"] == s["we"] else min((s, v), key=lambda r: r["we"])["path"]
            counts["speech_word_edits_" + winner] += 1
            for row in (v, s):
                pooled.append(dict(row, lang="all", source="pooled"))
                counts[row["path"] + "_above_3000ms"] += row["ms"] > 3000
                counts[row["path"] + "_edits_exceed_words"] += row["we"] > row["words"]
    return dict(pairs=counts, speech=report(pooled))


if __name__ == "__main__":
    print(json.dumps(compare(load("vita-t4.jsonl"),
                             load("sarvam-speech.jsonl", "sarvam-vision.jsonl")), indent=2))
