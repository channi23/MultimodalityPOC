# English pilot · 12 December 2026

| CPU baseline | Inputs | Median | p95 | Quality |
|---|---:|---:|---:|---|
| whisper.cpp v1.7.6 base.en | 50 WAV clips | 394.743 ms | 640.310 ms | 3.206% WER, 1.595% CER |
| Tesseract 5.5.1, PSM 7 | 50 PNGs | 58.454 ms | 60.909 ms | 98% normalized exact match |

All 100 requests completed. [Raw measurements](baseline.jsonl) · [Machine](hardware.json) · [LaTeX section](pilot.tex)

Apple M4, 10 CPU cores (4 performance and 6 efficiency), 10 GPU cores, 16 GB shared memory. Inference used CPU only. A separate 10 MB Cloudflare download measured 29.37 Mbps including connection setup. Network performance did not affect local inference.

We measured sequential wall time from in-memory bytes to returned text including CLI startup and model loading on every call. The speech timer includes temporary WAV creation and cleanup. No UI time or source downloads are included. p95 is observation 48 of 50 after sorting. Whisper used four threads and greedy/default CLI decoding with GPU off. Python 3.14.2, Pillow 13.0.0, SoundFile 0.14.0. The raw log includes input hashes and edit counts. No user media or transcripts are committed.

The [LibriSpeech](https://www.openslr.org/12/) test-clean sample spans 40 speakers and 368.4 seconds (998 reference words, 32 word edits). Credit V. Panayotov, G. Chen, D. Povey and S. Khudanpur, *LibriSpeech: An ASR corpus based on public domain audio books*, ICASSP 2015. We discarded a sequential selection pilot because it represented a single speaker. The reported run uses seed 42 and round-robin speaker sampling. Generated 720 × 210 English order labels vary numbers and font size. One template cannot represent natural scenes.

## Sarvam Saaras v3 speech · 12 December 2026

| Language | Clips / speakers | Audio (s) | Median ms | p95 ms | Word edits / words | WER | CER |
|---|---:|---:|---:|---:|---:|---:|---:|
| English | 50 / 40 | 368.40 | 363.990 | 574.295 | 25 / 998 | 2.505% | 1.139% |
| Hindi | 50 / 50 | 398.06 | 384.023 | 681.127 | 209 / 902 | 23.171% | 10.940% |
| Telugu | 50 / 49 | 384.26 | 387.395 | 1203.953 | 145 / 582 | 24.914% | 7.702% |
| Pooled | 150 | 1150.72 | 375.035 | 731.544 | 379 / 2482 | 15.270% | 6.177% |

[Per-request measurements](sarvam-speech.jsonl). All requests completed. The earlier smoke test is excluded. We verified 150 distinct SHA-256 hashes, reference lengths and the input order. English uses the same 50 files as the local pilot. Hindi and Telugu use validation clips from [IndicVoices](https://huggingface.co/datasets/ai4bharat/IndicVoices), AI4Bharat, *IndicVoices: Towards building an Inclusive Multilingual Speech Dataset for Indian Languages* (2024), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Audio was converted to mono PCM16 WAV at 16 kHz. Recordings and transcripts are excluded from Git.

The client sent one request at a time through sarvamai 0.1.50 in transcribe mode, specifying en-IN, hi-IN or te-IN. Timing includes SDK work, network and service time through transcript return, with first-call initialization included and a reused client thereafter. We used the same normalization as the pilot and measured character edits on Unicode code points including spaces. Pooled errors use total edits divided by total reference units. The timing values are computed over individual calls. English and Indic corpora differ in speech content and transcription conventions, so the gap cannot be attributed solely to language. User correction rates, adaptive routing, VITA and camera performance remain unmeasured.

Recompute from logs without spending credits with `python metrics.py results/sarvam-speech.jsonl`. To repeat the live run with fresh API usage, prepare the data as documented and run `python bench.py sarvam en hi te --shuffle-seed 42 --out runs/repeat.jsonl`.

## Sarvam Vision OCR · 12 December 2026

| Path | Completed | Normalized exact match | Median ms | p95 ms |
|---|---:|---:|---:|---:|
| Tesseract CPU | 50/50 | 49/50 (98%) | 58.454 | 60.909 |
| Sarvam Vision | 50/50 | 50/50 (100%) | 1283.677 | 1623.698 |

[Per-image measurements](sarvam-vision.jsonl). One preliminary request using the first image was excluded. We verified all 50 unique PNG hashes against the Tesseract run. Each request submitted a single English page to Sarvam Document AI Parse using en-IN and Markdown output. The client checked status immediately, waited 500 ms between pending responses and fetched the Markdown ZIP. Wall time includes submission, network, queueing, polling and extraction. These are client-observed times, not isolated model inference times. The Tesseract run was conducted separately. Normalization follows the speech pilot. The one-label difference on a shared synthetic template is insufficient to establish superiority on unseen documents or camera scenes.

Recompute with `python metrics.py results/baseline.jsonl results/sarvam-vision.jsonl`. A fresh live run uses API credits via `python bench.py sarvam images --out runs/vision.jsonl`.
