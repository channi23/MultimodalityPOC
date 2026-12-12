"""Time a short in-memory image sequence without a camera or cloud API."""
import io
import json
import sys
import time
from collections import deque
from pathlib import Path

from PIL import Image

from metrics import latency
from providers import load


def sample(engine="baseline"):
    if engine not in ("baseline", "vita"):
        raise ValueError("Use baseline or vita")
    model = load(engine)
    data = Path("data")
    items = json.loads((data / "images.json").read_text())[:10]
    frames = [(data / item["file"]).read_bytes() for item in items]
    window = deque(maxlen=4)
    times = []
    for frame in frames:
        start = time.perf_counter()
        buf = io.BytesIO()
        Image.open(io.BytesIO(frame)).convert("RGB").save(buf, "PNG")
        window.append(buf.getvalue())
        if engine == "vita":
            model("camera", "en", list(window))
        else:
            model("image", "en", window[-1])
        times.append((time.perf_counter() - start) * 1000)
    return dict(engine=engine, source="synthetic-orders", live=False,
                frame_ms=times, **latency(times))


if __name__ == "__main__":
    print(json.dumps(sample(*sys.argv[1:]), indent=2))
