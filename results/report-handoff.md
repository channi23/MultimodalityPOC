# Building Intelligent User Interfaces: Integrating Cloud-Native Vision and Speech AI Services into Responsive Applications

**Evaluation handoff for the conference paper** · [LaTeX insert](pilot.tex) · [Detailed methods](README.md) · [Source code](../README.md)

Sarvam recorded lower latency on all 200 paired inputs and lower pooled word error (15.27% versus 71.19%). Both paths correctly read all 50 synthetic labels. In an offline replay, adaptation left the confirmation rate unchanged at 79%. No human participants took part. Live VITA camera latency and actual undo rates remain unmeasured.

## 1. Experimental setup and sample

| Component | Configuration |
|---|---|
| [VITA-1.5](https://huggingface.co/VITA-MLLM/VITA-1.5) | [Google Colab](../VITA_Colab.ipynb), Linux, NVIDIA Tesla T4 with 15,360 MiB VRAM, Intel Xeon 2.00 GHz, 12.7 GiB host RAM. 4-bit NF4 language backbone, FP16 computation, greedy decoding, 128 new tokens maximum. [Hardware log](vita-hardware.json) |
| Sarvam client and CPU baselines | Apple M4, 10 CPU cores, 10 GPU cores, 16 GB unified memory. Sarvam Saaras v3 transcription and Sarvam Vision Document AI Parse via SDK/client requests. Provider hardware unknown. [Hardware log](hardware.json) |
| Connectivity | Separate 10 MB Cloudflare download on the Mac measured 29.37 Mbps including connection setup. No simultaneous bandwidth measurement during inference or Colab network measurement. |
| English speech | 50 [LibriSpeech test-clean](https://www.openslr.org/12/) clips from 40 speakers, 998 reference words |
| Hindi speech | 50 [IndicVoices validation](https://huggingface.co/datasets/ai4bharat/IndicVoices) clips from 50 speakers, 902 words |
| Telugu speech | 50 IndicVoices validation clips from 49 speakers, 582 words |
| Images | 50 synthetic English order labels, 720 × 210 PNG, one template |
| Sample size | 200 unique inputs, 200 successful requests per path, 400 total measured VITA and Sarvam requests. Three languages. The three policies reused these inputs for 600 offline decisions. Dataset speakers were not study participants. |

We matched inputs by SHA-256. Audio was mono 16 kHz PCM. Requests ran sequentially in separate runs. VITA timing starts with bytes in memory and includes preprocessing, generation and confidence scoring, excluding upload and model loading. Sarvam includes network and service time. Document parsing includes upload, queueing, polling at 500 ms intervals and result retrieval. These are deployment-specific timings. VITA ran on a remote GPU, so the results do not establish on-device performance.

## 2. Measured response times and recognition quality

All latencies are in milliseconds. P95 is the nearest-rank 95th percentile, the cutoff for the slowest 5%. Pooled speech statistics use all 150 requests.

| Workload | VITA median | VITA P95 | Sarvam median | Sarvam P95 |
|---|---:|---:|---:|---:|
| English speech | 1,905 | 3,275 | 364 | 574 |
| Hindi speech | 6,979 | 7,938 | 384 | 681 |
| Telugu speech | 7,001 | 7,883 | 387 | 1,204 |
| **All speech** | **4,423** | **7,834** | **375** | **732** |
| **Image OCR** | **2,335** | **2,522** | **1,284** | **1,624** |

| Speech | VITA word edits | VITA WER | VITA CER | Sarvam word edits | Sarvam WER | Sarvam CER |
|---|---:|---:|---:|---:|---:|---:|
| English | 61 | 6.11% | 3.80% | 25 | 2.51% | 1.14% |
| Hindi | 1,057 | 117.18% | 92.82% | 209 | 23.17% | 10.94% |
| Telugu | 649 | 111.51% | 84.10% | 145 | 24.91% | 7.70% |
| **Pooled** | **1,767** | **71.19%** | **55.71%** | **379** | **15.27%** | **6.18%** |

Word error rate (WER) and character error rate (CER) divide total edit distance by total reference words or Unicode code points, respectively. [Scoring](../metrics.py) applies case folding, NFC normalization, punctuation and symbol replacement, and whitespace normalization. Insertions can raise WER above 100%. Counts alone cannot establish why VITA made these errors. English and Indic recordings come from different corpora.

Sarvam had fewer word edits on 110 clips, VITA on five, with 35 ties. VITA exceeded three seconds on 88 clips and Sarvam on zero. Both paths matched 50/50 normalized image references. The single template limits generalization.

**Measured routing example.** For Telugu speech, the T4 path took a median 7,001 ms with 111.51% WER. Sarvam took 387 ms with 24.91% WER. When both paths are permitted, these aggregate results favor Sarvam for this workload.

[Raw VITA results](vita-t4.jsonl) · [Sarvam speech](sarvam-speech.jsonl) · [Sarvam Vision](sarvam-vision.jsonl) · [Paired analysis](../compare.py)

## 3. Camera and local baselines

**Live VITA camera response time was not measured.** A [separate ten-frame sample](frame-sample.json) on the M4 CPU used Tesseract on synthetic labels. Median time was 0.0554 s/frame and P95 was 0.0932 s/frame, including PNG decoding and re-encoding, excluding camera capture and display. With ten frames P95 equals the maximum. [Sample code](../frame_sample.py) · [Live camera implementation](../camera.py)

The [additional CPU pilot](baseline.jsonl) measured 50 English clips using Whisper base.en (394.74 ms median, 640.31 ms P95, 3.21% WER) and 50 labels using Tesseract (58.45 ms median, 60.91 ms P95, 98% exact match).

## 4. Offline routing evaluation

The [replay](../replay.py) used the same input order for all policies, seed 42, both paths permitted, full network and compute availability. Normalized reference matches stood in for acceptance. Each decision used only past feedback. [Complete replay results](replay.json)

| Metric | Fixed | Adaptive | Cloud only |
|---|---:|---:|---:|
| Requests | 200 | 200 | 200 |
| Automatic actions | 42 | 42 | 40 |
| Confirmation burden | 158/200 (79%) | 158/200 (79%) | 160/200 (80%) |
| Automatic reference mismatches | 0/42 | 0/42 | 0/40 |
| Actual human undo rate | Unmeasured | Unmeasured | Unmeasured |
| Routing regret on randomized sample | 3/20 (15%) | 3/20 (15%) | N/A |
| Regret on all matched pairs | 6/200 (3%) | 6/200 (3%) | 5/200 (2.5%) |
| Final threshold | 0.80 | 0.7909 | 0.80 |

For both fixed and adaptive policies, 40 of 42 automatic actions were synthetic images. Only two involved speech. Zero automatic mismatches cannot establish a 0% user correction rate. No reduction in confirmation burden was observed.

Regret is the share of original router choices that lost to the alternative on word edits for speech or normalized mismatch for images. Lower recorded latency broke ties. Only the randomized 20 pairs informed weight fitting. All 200 pairs were available for offline evaluation, so report both denominators.

## 5. Final parameters and calibration

The five weights remained unchanged after refitting. Connectivity 0.25, compute 0.20, privacy 0.20, language fit 0.25, and negative capped latency 0.10. The adaptive threshold fell from 0.8000 to 0.7909.

| Path | Scored selections | Final temperature | Raw ECE | Online adjusted ECE |
|---|---:|---:|---:|---:|
| VITA | 11 | 1.2041 | 26.30% | 26.60% |
| Sarvam | 169 | 0.7289 | 3.90% | 5.54% |

Ten-bin expected calibration error (ECE) compares scores with reference matches. VITA used the geometric mean token probability. Sarvam used a smoothed historical match rate by modality because the API supplied no comparable confidence score. The first ten Sarvam requests per modality were unscored. ECE increased for both paths. The sample is particularly small for VITA.

No LoRA fine-tuning was performed. Both fixed and adaptive replay assigned 4/100 Hindi and Telugu clips to VITA including randomized selections. This is a routing share, not a before/after on-device result.

## 6. Settings to report

| Setting | Value |
|---|---|
| Target correction rate | 5% |
| Undo window | 10 seconds |
| Initial and fixed threshold | 0.80 |
| Adaptive step | 0.05 / k^0.6 multiplied by (mismatch indicator − 0.05), where k counts eligible automatic updates |
| Threshold bounds | 0.50–0.99 |
| Both-model comparison probability | 10%, yielding 20/200 in replay |
| Latency cap | 3,000 ms for the routing penalty only |
| Calibration warm-up | 10 scored labels per path |
| Weight refit interval | Every 10 scored comparison pairs |

[Configuration](../settings.json) · [Routing and calibration code](../study.py) · [Dataset preparation](../prepare.py)
