"""Prepare paired, reproducible input manifests without redistributing recordings."""

import argparse
import io
import json
import os
from pathlib import Path

import pyarrow.parquet as pq
import requests
import soundfile as sf
from PIL import Image, ImageDraw, ImageFont

ROOT = Path("data")
INDIC = "ai4bharat/IndicVoices/resolve/c96f9088f138cf89d419da7e8e643e1f05c00a87"
EN = "openslr/librispeech_asr/resolve/71cacbfb7e2354c4226d01e70d77d5fca3d04ba1/all/test.clean/0000.parquet"


def get_file(lang):
    path = ROOT / f"{lang}.parquet"
    if path.exists():
        return path
    headers = {}
    if lang == "en":
        source = EN
    else:
        token = os.getenv("HF_TOKEN")
        env_file = Path(__file__).with_name(".env")
        if not token and env_file.is_file():
            token = next(
                (
                    line.partition("=")[2].strip()
                    for line in env_file.read_text().splitlines()
                    if line.startswith("HF_TOKEN=")
                ),
                None,
            )
        if not token:
            raise SystemExit(
                "Set HF_TOKEN after accepting IndicVoices access conditions."
            )
        headers["Authorization"] = "Bearer " + token
        source = (
            INDIC
            + "/"
            + {"hi": "hindi", "te": "telugu"}[lang]
            + "/valid-00000-of-00001.parquet"
        )
    with requests.get(
        "https://huggingface.co/datasets/" + source,
        headers=headers,
        stream=True,
        timeout=90,
    ) as response:
        response.raise_for_status()
        tmp = path.with_suffix(".part")
        with tmp.open("wb") as out:
            for block in response.iter_content(1024**2):
                out.write(block)
        tmp.replace(path)
    return path


def items(group, n):
    if group == "images":
        for i in range(n):
            text = f"Order {4021 + i}    Room {100 + i * 7 % 89}"
            img = Image.new("RGB", (720, 210), "white")
            ImageDraw.Draw(img).text(
                (32, 65),
                text,
                font=ImageFont.load_default(size=30 + i % 14),
                fill="black",
            )
            name = f"order-{i}.png"
            img.save(ROOT / name)
            yield dict(
                file=name,
                kind="image",
                lang="en",
                reference=text,
                source="synthetic-orders",
            )
        return
    count = 0
    table = pq.ParquetFile(get_file(group))
    speakers = table.read(columns=["speaker_id"])["speaker_id"].to_pylist()
    by_speaker = {}
    for i, speaker in enumerate(speakers):
        by_speaker.setdefault(speaker, []).append(i)
    import random

    rng = random.Random(42)
    pools = list(by_speaker.values())
    rng.shuffle(pools)
    for pool in pools:
        rng.shuffle(pool)
    selected = set()
    while len(selected) < n and any(pools):
        for pool in pools:
            if pool:
                selected.add(pool.pop())
            if len(selected) == n:
                break
    # Replace ineligible rows with later eligible rows.
    offset = 0
    remaining = 0
    for batch in table.iter_batches(16):
        for row in batch.to_pylist():
            offset += 1
            if offset - 1 in selected:
                remaining += 1
            if not remaining:
                continue
            ref = (row.get("text") or row.get("verbatim") or "").strip()
            if not ref:
                continue
            sound = row.get("audio") or row["audio_filepath"]
            samples, sr = sf.read(io.BytesIO(sound["bytes"]), always_2d=True)
            if not 1 <= len(samples) / sr <= 25:
                continue
            name = f"{group}-{count}.wav"
            sf.write(ROOT / name, samples.mean(axis=1), sr, subtype="PCM_16")
            yield dict(
                file=name,
                kind="speech",
                lang=group,
                reference=ref,
                source="LibriSpeech-test-clean"
                if group == "en"
                else "IndicVoices-valid",
                seconds=len(samples) / sr,
                speaker=str(row.get("speaker_id", "")),
            )
            remaining -= 1
            count += 1
            if count == n:
                return
    raise ValueError("Not enough eligible clips")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("groups", nargs="+", choices=["images", "en", "hi", "te"])
    p.add_argument("-n", type=int, default=50)
    a = p.parse_args()
    ROOT.mkdir(exist_ok=True)
    for group in a.groups:
        rows = list(items(group, a.n))
        (ROOT / f"{group}.json").write_text(
            json.dumps(rows, ensure_ascii=False, indent=2)
        )
        print(
            group,
            len(rows),
            round(sum(r.get("seconds", 0) for r in rows), 2),
            "seconds",
        )
