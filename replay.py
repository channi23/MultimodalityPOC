"""Offline policy replay. A reference mismatch is a proxy, never a user action."""
import json
import random

from compare import compare, load
from metrics import percent
from study import CFG, PATHS, gate, route, summary


def replay(vita, sarvam, arm, seed=42):
    rng = random.Random(seed)
    rows = []
    misses = 0
    for key, v in vita.items():
        pair = dict(vita=v, sarvam=sarvam[key])
        kind = v["kind"]
        r = route(rows, arm, v["lang"], kind, False, 1.0, 1.0, rng)
        path = r["path"]
        selected = pair[path]
        raw = selected["confidence"]
        if raw is None:
            past = [x["label"] for x in rows if x["path"] == path and x["kind"] == kind]
            if len(past) >= CFG["minimum_labels"]:
                raw = (1 + sum(past)) / (2 + len(past))
        gate(r, raw)
        metric = "we" if kind == "speech" else "mismatch"
        winner = min(PATHS, key=lambda p: (pair[p][metric], pair[p]["ms"]))
        misses += r["router"] != winner
        if r["shadow"]:
            r["winner"] = winner
        times = {p: pair[p]["ms"] for p in (PATHS if r["shadow"] else [path])}
        r.update(times=times, elapsed_ms=sum(times.values()), participant=None,
                 label=1 - selected["mismatch"])
        rows.append(r)
    stats = summary(rows)[arm]
    stats["participants"] = 0
    stats["auto_mismatch_pct"] = stats.pop("correction_pct")
    stats["auto_mismatches"] = sum(1-r["label"] for r in rows if r["auto"])
    stats["all_pairs_regret_pct"] = percent(misses, len(rows))
    stats["shadow_misses"] = sum(r["router"] != r["winner"] for r in rows if r["shadow"])
    stats["vita_selected"] = sum(r["path"] == "vita" for r in rows)
    stats["automatic_by_kind"] = {
        kind: sum(r["auto"] for r in rows if r["kind"] == kind)
        for kind in ("speech", "image")
    }
    return stats


if __name__ == "__main__":
    a = load("vita-t4.jsonl")
    b = load("sarvam-speech.jsonl", "sarvam-vision.jsonl")
    compare(a, b)
    print(json.dumps({arm: replay(a, b, arm) for arm in ("fixed", "adaptive", "api-only")}, indent=2))
