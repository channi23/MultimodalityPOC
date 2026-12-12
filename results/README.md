# English pilot · 12 December 2026

| CPU baseline | Inputs | Median | p95 | Quality |
|---|---:|---:|---:|---|
| whisper.cpp v1.7.6 base.en | 50 WAV clips | 394.743 ms | 640.310 ms | 3.206% WER, 1.595% CER |
| Tesseract 5.5.1, PSM 7 | 50 PNGs | 58.454 ms | 60.909 ms | 98% normalized exact match |

All 100 requests completed. [Raw measurements](baseline.jsonl) · [Machine](hardware.json) · [LaTeX section](pilot.tex)

Apple M4, 10 CPU cores (4 performance and 6 efficiency), 10 GPU cores, 16 GB shared memory. Inference used CPU only. A separate 10 MB Cloudflare download measured 29.37 Mbps including connection setup. Network performance did not affect local inference.

We measured sequential wall time from in-memory bytes to returned text including CLI startup and model loading on every call. The speech timer includes temporary WAV creation and cleanup. No UI time or source downloads are included. p95 is observation 48 of 50 after sorting. Whisper used four threads and greedy/default CLI decoding with GPU off. Python 3.14.2, Pillow 13.0.0, SoundFile 0.14.0. The raw log includes input hashes and edit counts. No user media or transcripts are committed.

The [LibriSpeech](https://www.openslr.org/12/) test-clean sample spans 40 speakers and 368.4 seconds (998 reference words, 32 word edits). Credit V. Panayotov, G. Chen, D. Povey and S. Khudanpur, *LibriSpeech: An ASR corpus based on public domain audio books*, ICASSP 2015. We discarded a sequential selection pilot because it represented a single speaker. The reported run uses seed 42 and round-robin speaker sampling. Generated 720 × 210 English order labels vary numbers and font size. One template cannot represent natural scenes.

The paper's VITA and Sarvam cells remain unmeasured. There are no participant observations, live camera measurements, Indic results or fine-tuning claims. The pilot cannot support H1–H3 or replace Table III's assumed utilities. When incorporating the LaTeX section, update the paper's statement that there are no results to refer specifically to the proposed system.
