"""Single workstation, sequential participant study."""

import io
import json
import os
import re
import time
from pathlib import Path

import streamlit as st
from PIL import Image

from providers import load, timed
from study import CFG, PATHS, finish, gate, route, summary

st.set_page_config(page_title="Undo | Multimodal study")
st.title("Undo")
st.caption("Speech and image transcription · reversible notes")
s = st.session_state
s.setdefault("note", "")
s.setdefault("pending", None)
s.setdefault("revision", 0)


@st.cache_resource
def model(name):
    return load(name)


def save(event, reference=""):
    p = s.pending
    r = finish(
        p["record"], event, time.monotonic() - p["start"], p["outputs"], reference
    )
    if event == "undo":
        s.note = p["before"]
    if event == "accept":
        s.note = p["outputs"][r["path"]]
    if event == "reject" and reference.strip():
        s.note = reference
    path = Path(p["log"])
    path.parent.mkdir(exist_ok=True)
    with path.open("a") as f:
        print(json.dumps(r), file=f)
    s.pending = None
    s.revision += 1
    st.rerun()


@st.fragment(run_every=0.5)
def automatic():
    p = s.pending
    remaining = CFG["window_s"] - (time.monotonic() - p["start"])
    if st.button("Undo"):
        save("undo")
    if remaining <= 0:
        save("keep", s.note)
    st.caption(f"Keeping automatically in {remaining:.1f} seconds")


if s.pending:
    p = s.pending
    if p["record"]["auto"]:
        st.success("Note updated")
        st.write(s.note)
        automatic()
    else:
        st.subheader("Replace the note with this text?")
        proposal = p["outputs"][p["record"]["path"]]
        st.write(proposal)
        if st.button("Accept", type="primary"):
            save("accept", proposal)
        correction = st.text_input("Optional corrected text", key=f"fix{s.revision}")
        if st.button("Reject"):
            save("reject", correction)
    st.stop()

mode = st.sidebar.radio("Session", ["Practice", "Local baseline", "Study"])
if s.get("last") != mode:
    s.note = ""
    s.last = mode
st.subheader("Current note")
st.write(s.note or "No text yet")
if st.button("Clear note"):
    s.note = ""
    st.rerun()
if mode == "Local baseline":
    st.caption("English only · Whisper base.en and Tesseract · excluded from study")
    file = st.file_uploader("WAV or PNG", type=["wav", "png"])
    if file and st.button("Transcribe"):
        try:
            s.note, _, s.ms = timed(
                model("baseline"),
                "speech" if file.name.lower().endswith(".wav") else "image",
                "en",
                file.getvalue(),
            )
            st.rerun()
        except Exception as exc:
            st.error(f"Check baseline setup ({type(exc).__name__})")
    if "ms" in s:
        st.caption(f"Last request {s.ms:.0f} ms")
    st.stop()

practice = mode == "Practice"
log = Path("runs/practice.jsonl" if practice else "runs/study.jsonl")
rows = (
    [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
)
arm = st.sidebar.selectbox("Policy", ["fixed", "adaptive", "api-only"])
participant = st.sidebar.text_input(
    "Anonymous participant code", value="demo" if practice else ""
)
if not re.fullmatch("[a-zA-Z0-9_-]{1,32}", participant):
    st.info("Enter a participant code in the sidebar.")
    st.stop()
lang = st.selectbox("Language", ["en", "hi", "te"])
kind = st.radio("Input", ["speech", "image"], horizontal=True)
if practice:
    st.info("Simulated predictions and timing. Practice events are stored separately.")
    a = st.text_input("Local prediction", "Order 42")
    b = st.text_input("Cloud prediction", "Order 43")
    raw = st.slider("Simulated confidence", 0.0, 1.0, 0.85)
    online = True
    compute = 0.8
else:
    st.caption(
        "Use non-sensitive inputs. With cloud enabled, even a local selection may be paired with a Sarvam request."
    )
    online = (
        st.slider("Network availability", 0.0, 1.0, 1.0)
        if os.getenv("SARVAM_API_KEY")
        else 0.0
    )
    compute = (
        st.slider(
            "Local compute availability",
            0.0,
            1.0,
            1.0 if os.getenv("VITA_PATH") else 0.0,
        )
        if os.getenv("VITA_PATH")
        else 0.0
    )
    file = st.file_uploader(
        "Upload one clip or page",
        type=["wav"] if kind == "speech" else ["png", "jpg", "jpeg"],
        key=f"input{s.revision}",
    )
    if not file:
        st.stop()
    if kind == "speech":
        st.audio(file)
    else:
        st.image(file)
private = st.checkbox("Keep on device", value=True)
history = [r for r in rows if r["arm"] == arm]
if st.button("Process", type="primary"):
    try:
        r = route(history, arm, lang, kind, private, online, compute)
        names = [r["path"]] + (
            [p for p in PATHS if p != r["path"]] if r["shadow"] else []
        )
        if practice:
            values = {"vita": (a, raw, 800), "sarvam": (b, raw, 400)}
        else:
            blob = file.getvalue()
            if kind == "image":
                buf = io.BytesIO()
                Image.open(io.BytesIO(blob)).convert("RGB").save(buf, "PNG")
                blob = buf.getvalue()
            values = {p: timed(model(p), kind, lang, blob) for p in names}
        chosen = r["path"]
        raw = values[chosen][1]
        r["proxy"] = "simulated" if practice else "token_probability"
        if raw is None:
            past = [
                x["label"] for x in history if x["path"] == chosen and x["kind"] == kind
            ]
            raw = (
                (1 + sum(past)) / (2 + len(past))
                if len(past) >= CFG["minimum_labels"]
                else None
            )
            r["proxy"] = "historical_acceptance"
        gate(r, raw)
        times = {p: values[p][2] for p in names}
        r.update(participant=participant, times=times, elapsed_ms=sum(times.values()))
        s.pending = dict(
            record=r,
            outputs={p: values[p][0] for p in names},
            before=s.note,
            start=time.monotonic(),
            log=str(log),
        )
        if r["auto"]:
            s.note = values[chosen][0]
        st.rerun()
    except Exception as exc:
        st.error(
            f"Request unavailable ({type(exc).__name__}). Check provider setup and privacy settings."
        )
with st.expander("Completed events"):
    st.json(summary(rows))
