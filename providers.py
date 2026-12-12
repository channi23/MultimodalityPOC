import io
import os
import subprocess
import tempfile
import time
import zipfile
from functools import lru_cache
from pathlib import Path

import requests
from sarvamai import SarvamAI

env_file = Path(__file__).with_name(".env")
if env_file.exists() and not os.getenv("SARVAM_API_KEY"):
    for line in env_file.read_text().splitlines():
        if line.startswith("SARVAM_API_KEY="):
            os.environ["SARVAM_API_KEY"] = line.partition("=")[2].strip()
            break


@lru_cache(maxsize=1)
def speech_client():
    return SarvamAI(api_subscription_key=os.environ["SARVAM_API_KEY"], timeout=60)


def sarvam(kind, lang, blob):
    headers = {"api-subscription-key": os.environ["SARVAM_API_KEY"]}

    def call(method, path, **kwargs):
        r = requests.request(
            method,
            "https://api.sarvam.ai/" + path,
            headers=headers,
            timeout=60,
            **kwargs,
        )
        r.raise_for_status()
        return r

    if kind == "speech":
        result = speech_client().speech_to_text.transcribe(
            file=("clip.wav", blob, "audio/wav"),
            model="saaras:v3",
            language_code=lang + "-IN",
            mode="transcribe",
        )
        return result.transcript, None
    job = call(
        "POST",
        "doc-ai/v1/job/parse",
        files={"file": ("page.png", blob, "image/png")},
        data={"language": lang + "-IN", "output_format": "md"},
    ).json()["job_id"]
    base = f"doc-ai/v1/job/{job}/"
    until = time.monotonic() + 180
    while time.monotonic() < until:
        status = call("GET", base + "status").json()["status"]
        if status == "completed":
            with zipfile.ZipFile(
                io.BytesIO(call("GET", base + "results?format=md").content)
            ) as archive:
                return archive.read(
                    next(n for n in archive.namelist() if n.endswith(".md"))
                ).decode().strip(), None
        if status not in {"pending", "running", "accepted"}:
            raise RuntimeError("OCR failed")
        time.sleep(0.5)
    raise TimeoutError


def baseline(kind, lang, blob):
    if lang != "en":
        raise ValueError("English only")
    if kind == "image":
        r = subprocess.run(
            ["tesseract", "stdin", "stdout", "--psm", "7"],
            input=blob,
            capture_output=True,
            check=True,
            timeout=60,
        )
    else:
        with tempfile.TemporaryDirectory() as d:
            wav = Path(d) / "clip.wav"
            wav.write_bytes(blob)
            r = subprocess.run(
                [
                    os.getenv("WHISPER_CLI", "data/build/bin/whisper-cli"),
                    "-m",
                    os.getenv("WHISPER_MODEL", "data/base.en.bin"),
                    "-f",
                    str(wav),
                    "-nt",
                    "-np",
                    "-t",
                    "4",
                    "-ng",
                ],
                capture_output=True,
                check=True,
                timeout=120,
            )
    return r.stdout.decode().strip(), None


def load(path):
    if path == "baseline":
        return baseline
    if path == "sarvam":
        if not os.getenv("SARVAM_API_KEY"):
            raise ValueError("Missing SARVAM_API_KEY")
        return sarvam
    if path == "vita":
        from local_vita import Vita

        return Vita()
    raise ValueError(path)


def timed(model, kind, lang, blob):
    start = time.perf_counter()
    text, confidence = model(kind, lang, blob)
    return text, confidence, (time.perf_counter() - start) * 1000
