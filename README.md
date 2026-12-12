# Building Intelligent User Interfaces
### Integrating Cloud-Native Vision and Speech AI Services into Responsive Applications

[Measured pilot and limitations](results/README.md) · [Overleaf insert](results/pilot.tex) · [Settings](settings.json)

Undo is a local Streamlit app for transcribing speech and reading text in images. The reversible action replaces a note. The study compares a fixed gate, adaptive routing and cloud-only inference. The English CPU pilot is complete. [Sarvam results](results/README.md) cover 150 speech clips in three languages and 50 English OCR images. VITA, live camera and participant measurements remain open.

## Start from scratch

Use Python 3.11–3.14 for practice or the CPU baseline, from this repository's root.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python -m streamlit run app.py --server.address 127.0.0.1
```

In **Practice**, select Process, then Undo. Lower confidence to 0.7 to try the confirmation flow. All practice inputs and scores are simulated. Its log is isolated from study data.

## Reproduce the CPU pilot

Install Tesseract, CMake, Git, curl, shasum and a C++ compiler. On macOS with Homebrew and Command Line Tools, use `brew install tesseract cmake`. The script builds whisper.cpp, downloads base.en and LibriSpeech, and generates images. Allow about 1 GB of disk space.

```bash
bash setup-baseline.sh
python hardware.py --probe
python bench.py baseline images en --out runs/local.jsonl
python metrics.py runs/local.jsonl
```

Choose **Local baseline** in the app to upload an English WAV (16 kHz mono PCM16) or PNG. Override WHISPER_CLI and WHISPER_MODEL for other installations. The hardware probe downloads 10 MB from Cloudflare. Omit --probe for hardware only.

## First Sarvam transcription

Set SARVAM_API_KEY in the environment or in an untracked .env at the repository root. An exported key takes precedence. Run `python prepare.py en` if you have no clips yet, then `python first_call.py`. This sends one English clip to Saaras v3, the model specified in the paper.

## Run VITA on a Colab T4

1. Prepare the four input groups below on the original workstation. Run `python pack_inputs.py` to check all 200 hashes against the Sarvam logs and create `data/vita-inputs.zip`. The ZIP includes the reference text, images and audio. Keep it private.
2. Open [VITA_Colab.ipynb](https://colab.research.google.com/github/channi23/MultimodalityPOC/blob/main/VITA_Colab.ipynb) and select a free T4 GPU if available. Run the cells in order. Upload only the ZIP when prompted. The notebook uses public weights without mounting Drive or reading your API keys.
3. Download the results before releasing the runtime. Confirm 200 unique successful rows with matching hashes. The notebook uses Transformers 4.45.2 for Qwen2 cache positions and Accelerate 0.30.1 for 4-bit placement. The remote NF4 run and workstation FP16 runs have different hardware and precision.

## Collect the primary measurements

1. Request access to [IndicVoices](https://huggingface.co/datasets/ai4bharat/IndicVoices). Supply a read token as HF_TOKEN in the environment or the ignored .env file. Hindi and Telugu use the valid split. English uses [LibriSpeech test-clean](https://huggingface.co/datasets/openslr/librispeech_asr), since IndicVoices has no English split. Language and corpus effects are confounded. The manifests are pinned to revisions in prepare.py. Selection cycles through shuffled speakers with seed 42 and replaces invalid clips with subsequent eligible examples (1–25 s). Images are synthetic English text labels.
2. For Sarvam, obtain SARVAM_API_KEY from [Sarvam](https://dashboard.sarvam.ai/). Check billing and permission to submit the selected recordings before running. The command sends 150 clips and 50 images to Sarvam. Speech uses Saaras v3 transcription and OCR uses the [Document AI](https://docs.sarvam.ai/openapi/apis.json) parse job including upload, 500 ms polling and Markdown ZIP retrieval.
3. For local VITA-1.5, use a Linux NVIDIA CUDA workstation. Follow [upstream installation](https://github.com/VITA-MLLM/VITA/tree/35d064a6542a5d812136fcd66fa93d9beb27b03c) with Python 3.10, PyTorch 2.3.1 and transformers 4.45.2. Install this project's requirements there with `python -m pip install -r requirements.txt 'numpy<2'`. Add the upstream checkout to PYTHONPATH. Set VITA_PATH to the absolute [checkpoint](https://huggingface.co/VITA-MLLM/VITA-1.5) directory, with the audio and vision encoders accessible. Verify the upstream demo first. This adapter uses the Qwen2.5 instruct template, a transcription instruction and up to 128 generated tokens. Inspect pilot outputs for conversational replies before interpreting WER.
4. Use the same prepared data on both paths. Keep secrets outside the repository. Run each provider in its configured environment. Use a fresh output name per run.

```bash
python prepare.py images en hi te
python hardware.py --probe > data/setup.json
python bench.py vita images en hi te --out runs/vita.jsonl
python bench.py sarvam images en hi te --out runs/sarvam.jsonl
python metrics.py runs/vita.jsonl runs/sarvam.jsonl
```

Compare input hashes and completion counts first. Timers exclude file reads and initial VITA loading. Failed requests are counted separately, with three consecutive failures stopping the run. Successful requests use median and nearest-rank p95. WER and CER are sums of edit distances divided by total reference words or Unicode code points (including spaces), after NFC, case folding, replacing punctuation/symbols with spaces and collapsing whitespace. Empty hypotheses count as deletions.

For the camera, install opencv-python in the VITA environment and run `python camera.py`. It opens camera 0 locally, reports acquisition through decoding in seconds per new frame with up to four recent frames, and stops after 50 frames or q. It saves no frames. This is a rolling-window adapter, separate from the upstream web demo. Stored-video cloud routing and LoRA are outside this experiment.

## Run a supervised study

Run on one machine with one participant at a time. Obtain consent, assign anonymous codes and use the same non-sensitive tasks across policies. Counterbalance policy order between participants. Clear the note between people, complete every decision before switching, and keep the app open through each automatic action's undo window. The state is shared within each policy across participants. Move runs/study.jsonl away before starting a separate cohort.

In **Study**, choose fixed, adaptive or api-only. Supply availability ratings from 0 to 1. A zero disables that path. Keep on device blocks all cloud traffic for inference, including shadow calls. Uncheck it only for approved inputs. Both paths must be eligible for random comparisons. A local Streamlit server is required for on-device privacy. Source media can be held in memory or transient local files. Study logs omit text and media.

```bash
python study.py runs/study.jsonl
```

- The five features are connectivity, compute, privacy, language fit and negative capped latency. Starting weights are (0.25, 0.20, 0.20, 0.25, 0.10). Privacy is also a hard exclusion, so its coefficient is unidentifiable on eligible pairs. Language profiles are assumptions. Latency uses the last 20 observations per modality and path, initially 1500 ms. The 3000 ms cap limits the score penalty only.
- Fixed and API-only use 0.8. Adaptive uses a 5% target, 10 s undo window, bounds [0.50, 0.99] and step 0.05/k^0.6 for eligible automatic event k. Temperature and threshold updates wait for 10 scored labels per path. Automatic actions expire as kept. Rejected proposals never count as undos.
- VITA uses the geometric mean generated token probability. Sarvam has no comparable raw transcript score here. The app forces confirmation for its first 10 outcomes per modality and then uses (accepted + 1)/(observed + 2). This estimates historical acceptance, not individual transcript correctness. Temperature fitting minimizes binary log loss with inverse temperature in [0.05, 20]. Ten-bin ECE compares raw and online calibrated predictions to acceptance labels. Missing scores are excluded.
- On 10% of eligible requests the displayed path is randomized uniformly. Calls run sequentially. The accepted or corrected text supplies the reference. Unreferenced pairs are excluded. Lower word errors or normalized image mismatch wins, with faster inference breaking ties. Regret uses the original router choice. Every 10 scored adaptive pairs, all 10,626 simplex points at spacing 0.05 are evaluated with a 0.1 squared-drift penalty. Using accepted output as truth can bias regret.
- Reports count finalized decisions only. Study latency sums provider calls and excludes human time. Missing denominators produce null. Shadow calls add waiting time. Failed or abandoned study requests have no finalized event. Use bench.py for independent path timing.
