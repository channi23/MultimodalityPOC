import argparse
import hashlib
import json
import os
import random
import time
import traceback
from pathlib import Path

from metrics import errors, report
from providers import load, timed


def main():
    p = argparse.ArgumentParser()
    p.add_argument("path", choices=["vita", "sarvam", "baseline"])
    p.add_argument("groups", nargs="+", choices=["images", "hi", "te", "en"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--shuffle-seed", type=int, help="Mix inputs reproducibly before timing"
    )
    a = p.parse_args()
    data = Path("data")
    items = [
        row
        for group in a.groups
        for row in json.loads((data / f"{group}.json").read_text())
    ]
    if a.shuffle_seed is not None:
        random.Random(a.shuffle_seed).shuffle(items)
    model = load(a.path)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    failures = 0
    with a.out.open("x") as out:
        for item in items:
            blob = (data / item["file"]).read_bytes()
            row = dict(
                path=a.path,
                sha256=hashlib.sha256(blob).hexdigest(),
                **{k: item[k] for k in ("kind", "lang", "source")},
            )
            if a.path == "vita":
                row["path"] = "vita-" + os.getenv("VITA_PRECISION", "fp16")
            t = time.perf_counter()
            try:
                text, conf, ms = timed(model, item["kind"], item["lang"], blob)
                row.update(ms=ms, confidence=conf, **errors(item["reference"], text))
                failures = 0
            except Exception as exc:
                if a.path == "vita" and failures == 0:
                    traceback.print_exc(limit=8)
                row.update(
                    error=type(exc).__name__,
                    status=getattr(exc, "status_code", None)
                    or getattr(getattr(exc, "response", None), "status_code", None),
                    ms=1000 * (time.perf_counter() - t),
                )
                failures += 1
            rows.append(row)
            print(json.dumps(row), file=out, flush=True)
            if len(rows) % 10 == 0:
                print(f"{len(rows)}/{len(items)}", flush=True)
            if failures >= 3:
                break
    print(json.dumps(report(rows), indent=2))
    if any("error" in r for r in rows):
        raise SystemExit("Incomplete run. Check error records.")


if __name__ == "__main__":
    main()
