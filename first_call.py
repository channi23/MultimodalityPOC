from pathlib import Path

from providers import load, timed

clip = Path(__file__).parent / "data/en-0.wav"
try:
    text, _, ms = timed(load("sarvam"), "speech", "en", clip.read_bytes())
except Exception as exc:
    raise SystemExit(f"{type(exc).__name__} {getattr(exc, 'status_code', '')}") from None
print(text)
print(f"{ms:.0f} ms")
