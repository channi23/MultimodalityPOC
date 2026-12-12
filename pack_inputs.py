"""Build or verify a private Colab input bundle using only measured inputs."""

import hashlib
import json
import sys
import zipfile
from pathlib import Path


def pack(verify=False):
    expected = {}
    for file in ("sarvam-speech", "sarvam-vision"):
        for line in Path(f"results/{file}.jsonl").read_text().splitlines():
            r = json.loads(line)
            expected[r["sha256"]] = (r["kind"], r["lang"])
    assert len(expected) == 200
    paths = []
    for group in ("images", "en", "hi", "te"):
        manifest = Path(f"data/{group}.json")
        paths.append(manifest)
        entries = json.loads(manifest.read_text())
        assert len(entries) == 50
        for item in entries:
            name = item["file"]
            if Path(name).name != name or Path(name).suffix not in {".wav", ".png"}:
                raise ValueError("Unexpected input filename")
            path = Path("data") / name
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            assert expected.pop(digest) == (item["kind"], item["lang"])
            paths.append(path)
    assert not expected
    print("Verified 200 matched inputs")
    if not verify:
        with zipfile.ZipFile(
            "data/vita-inputs.zip", "w", zipfile.ZIP_DEFLATED
        ) as archive:
            for path in paths:
                archive.write(path)


if __name__ == "__main__":
    pack("--verify" in sys.argv)
