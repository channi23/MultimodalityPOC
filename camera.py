"""Explicitly started local-only rolling camera benchmark."""

import json
import time
from collections import deque

import cv2

from metrics import latency
from providers import load


def run(model, n=50):
    cap = cv2.VideoCapture(0)
    window = deque(maxlen=4)
    times = []
    try:
        while len(times) < n:
            start = time.perf_counter()
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError("No camera frame. Check camera access.")
            window.append(cv2.imencode(".png", frame)[1].tobytes())
            text, _ = model("camera", "en", list(window))
            elapsed = time.perf_counter() - start
            times.append(1000 * elapsed)
            print(json.dumps(dict(frame=len(times), seconds=elapsed)), flush=True)
            cv2.putText(
                frame,
                text[:60],
                (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 0),
                2,
            )
            cv2.imshow("VITA - q to exit", frame)
            if cv2.waitKey(1) == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
    print(json.dumps(dict(frames=len(times), **latency(times))))


if __name__ == "__main__":
    run(load("vita"))
