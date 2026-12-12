#!/usr/bin/env bash
set -eu
# Run from the repository root after installing Python dependencies.
command -v tesseract >/dev/null
command -v cmake >/dev/null
mkdir -p data
if [ ! -d data/whisper.cpp ]; then
  git clone --branch v1.7.6 --depth 1 https://github.com/ggml-org/whisper.cpp data/whisper.cpp
fi
cmake -S data/whisper.cpp -B data/build -DGGML_METAL=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build data/build -j 4 --target whisper-cli
if [ ! -f data/base.en.bin ]; then
  curl -fL --retry 3 https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.en.bin -o data/base.en.part
  echo "137c40403d78fd54d454da0f9bd998f78703390c  data/base.en.part" | shasum -a 1 -c -
  mv data/base.en.part data/base.en.bin
fi
python prepare.py images en
