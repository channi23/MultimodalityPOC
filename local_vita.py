"""In-process VITA-1.5 adapter. Requires the upstream CUDA environment."""

import io
import os
import tempfile
from pathlib import Path

import torch
from PIL import Image
from vita.constants import DEFAULT_AUDIO_TOKEN, DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX
from vita.conversation import SeparatorStyle, conv_templates
from vita.model.builder import load_pretrained_model
from vita.util.data_utils_video_audio_neg_patch import dynamic_preprocess
from vita.util.mm_utils import (
    KeywordsStoppingCriteria,
    get_model_name_from_path,
    tokenizer_image_audio_token,
    tokenizer_image_token,
)

MODE = "qwen2p5_instruct"


class Vita:
    def __init__(self):
        if not torch.cuda.is_available():
            raise RuntimeError("VITA requires CUDA")
        path = os.environ["VITA_PATH"]
        if os.getenv("VITA_PRECISION", "fp16") == "nf4":
            from transformers import AutoTokenizer, BitsAndBytesConfig
            from vita.model import VITAQwen2ForCausalLM

            self.tok = AutoTokenizer.from_pretrained(path, use_fast=True)
            config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                llm_int8_skip_modules=[
                    "vision_tower",
                    "audio_encoder",
                    "mm_projector",
                    "lm_head",
                ],
            )
            self.model = VITAQwen2ForCausalLM.from_pretrained(
                path,
                torch_dtype=torch.float16,
                quantization_config=config,
                device_map={"": 0},
                low_cpu_mem_usage=True,
            )
            if not getattr(self.model, "is_loaded_in_4bit", False):
                raise RuntimeError("NF4 loading failed")
        else:
            self.tok, self.model, _, _ = load_pretrained_model(
                path, None, get_model_name_from_path(path), MODE
            )
        self.model.resize_token_embeddings(len(self.tok))
        self.processor = self.model.get_audio_encoder().half().audio_processor
        self.model.eval()

    @torch.inference_mode()
    def __call__(self, kind, lang, blob):
        speech = kind == "speech"
        if speech:
            with tempfile.TemporaryDirectory() as d:
                f = Path(d) / "clip.wav"
                f.write_bytes(blob)
                audio, length = self.processor.process(str(f))
            image = torch.zeros((1, 3, 448, 448), dtype=self.model.dtype, device="cuda")
            language = {"hi": "Hindi", "te": "Telugu", "en": "English"}[lang]
            question = (
                f"Transcribe this {language} speech verbatim in its original script. Return only the transcript.\n"
                + DEFAULT_AUDIO_TOKEN
            )
            tokenize = tokenizer_image_audio_token
        else:
            audio, length = torch.zeros(400, 80), 60
            frames = blob if isinstance(blob, list) else [blob]
            images = [Image.open(io.BytesIO(b)).convert("RGB") for b in frames]
            if len(images) == 1:
                images, _ = dynamic_preprocess(
                    images[0], min_num=1, max_num=12, image_size=448, use_thumbnail=True
                )
            else:
                images = [im.resize((448, 448)) for im in images]
            image = self.model.process_images(images, self.model.config).to(
                device="cuda", dtype=self.model.dtype
            )
            question = (
                DEFAULT_IMAGE_TOKEN * len(images)
                + "\n"
                + (
                    "Describe the latest frame briefly."
                    if kind == "camera"
                    else "Read all visible text in order. Return only the text."
                )
            )
            tokenize = tokenizer_image_token
        audios = dict(
            audios=audio[None].half().cuda(),
            lengths=torch.tensor([len(audio)]).half().cuda(),
            lengths_for_llm=torch.tensor([length]).cuda(),
        )
        conv = conv_templates[MODE].copy()
        conv.append_message(conv.roles[0], question)
        conv.append_message(conv.roles[1], None)
        prompt = conv.get_prompt(
            "lang"
            if speech
            else "video"
            if kind == "camera" and len(frames) > 1
            else "image"
        )
        ids = tokenize(prompt, self.tok, IMAGE_TOKEN_INDEX, return_tensors="pt")[
            None
        ].cuda()
        stop = conv.sep2 if conv.sep_style == SeparatorStyle.TWO else conv.sep
        out = self.model.generate(
            ids,
            images=image,
            audios=audios,
            do_sample=False,
            num_beams=1,
            output_scores=True,
            return_dict_in_generate=True,
            max_new_tokens=128,
            use_cache=True,
            stopping_criteria=[KeywordsStoppingCriteria([stop], self.tok, ids)],
        )
        tokens = out.sequences[0, -len(out.scores) :]
        logp = torch.stack(
            [s[0].float().log_softmax(-1)[i] for s, i in zip(out.scores, tokens)]
        )
        return self.tok.decode(tokens, skip_special_tokens=True).strip().removesuffix(
            stop
        ).strip(), logp.mean().exp().item()
