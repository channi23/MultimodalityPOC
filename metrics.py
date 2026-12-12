import math
import statistics
import unicodedata


def normalize(s):
    return " ".join(
        "".join(
            " " if unicodedata.category(c)[0] in "PS" else c
            for c in unicodedata.normalize("NFC", s.casefold())
        ).split()
    )


def edit(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        row = [i]
        for j, y in enumerate(b, 1):
            row.append(min(prev[j] + 1, row[-1] + 1, prev[j - 1] + (x != y)))
        prev = row
    return prev[-1]


def errors(ref, hyp):
    a, b = normalize(ref), normalize(hyp)
    if not a:
        raise ValueError("Empty reference")
    return dict(
        words=len(a.split()),
        chars=len(a),
        we=edit(a.split(), b.split()),
        ce=edit(a, b),
        mismatch=int(a != b),
    )


def latency(values):
    if not values:
        return {}
    return dict(
        median_ms=round(statistics.median(values), 3),
        p95_ms=round(sorted(values)[math.ceil(0.95 * len(values)) - 1], 3),
    )


def percent(n, d):
    return round(n * 100 / d, 3) if d else None


def report(rows):
    result = {}
    for key in sorted({(r["path"], r["kind"], r["lang"], r["source"]) for r in rows}):
        group = [
            r for r in rows if (r["path"], r["kind"], r["lang"], r["source"]) == key
        ]
        ok = [r for r in group if "error" not in r]
        total = lambda k: sum(r[k] for r in ok)
        stats = dict(
            success=len(ok),
            failed=len(group) - len(ok),
            **latency([r["ms"] for r in ok]),
        )
        if key[1] == "speech":
            stats.update(
                words=total("words"),
                word_edits=total("we"),
                wer_pct=percent(total("we"), total("words")),
                cer_pct=percent(total("ce"), total("chars")),
            )
        else:
            stats.update(exact_pct=percent(len(ok) - total("mismatch"), len(ok)))
        result["/".join(key)] = stats
    return result


if __name__ == "__main__":
    import sys, json
    from pathlib import Path

    rows = [
        json.loads(line)
        for file in sys.argv[1:]
        for line in Path(file).read_text().splitlines()
    ]
    if not rows:
        raise SystemExit("Provide benchmark JSONL files")
    print(json.dumps(report(rows), indent=2))
