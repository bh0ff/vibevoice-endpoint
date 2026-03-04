"""
VibeVoice 1.5B — RunPod Serverless Handler (v01)

Lazy-loads model on first request. Returns base64-encoded WAV audio.

Input schema:
  {
    "text": "Speaker 1: line1\nSpeaker 2: line2",
    "voice_samples_b64": ["<base64 WAV>", ...],
    "cfg_scale": 1.8,
    "seed": 0,
    "ddpm_steps": 10,
    "temperature": 0.8,
    "do_sample": true,
    "max_new_tokens": null
  }

Output schema:
  {
    "audio_b64": "<base64 WAV, 24kHz PCM s16le mono>",
    "duration_s": 12.5,
    "sample_rate": 24000
  }

CRITICAL RULES (from DEAD_ENDS.md):
- ONLY use model.set_ddpm_inference_steps(num_steps=N) to adjust steps
- NEVER replace model.model.noise_scheduler (produces white noise)
- Known-good params: cfg_scale=1.8, ddpm_steps=10, do_sample=True, temperature=0.8
"""

import runpod
import base64
import io
import tempfile
import os
import torch
import numpy as np

# Global model state (lazy init)
vv_model = None
vv_processor = None


def load_model():
    global vv_model, vv_processor
    if vv_model is not None:
        return

    import soundfile  # noqa: F401 — ensure available

    from vibevoice.modular.modeling_vibevoice_inference import (
        VibeVoiceForConditionalGenerationInference,
    )
    from vibevoice.processor.vibevoice_processor import VibeVoiceProcessor

    # Use pre-downloaded model from Docker image, fall back to HuggingFace
    local_path = "/app/models/vibevoice-1.5b"
    model_id = local_path if os.path.isdir(local_path) else "microsoft/VibeVoice-1.5B"
    print(f"Loading VibeVoice processor from {model_id}...")
    vv_processor = VibeVoiceProcessor.from_pretrained(model_id)

    # float32 on CUDA — matches known-good render conditions (Rule 4).
    # float16 is a future optimization, gated behind A/B quality testing.
    print(f"Loading VibeVoice model (float32, CUDA, sdpa)...")
    vv_model = VibeVoiceForConditionalGenerationInference.from_pretrained(
        model_id, torch_dtype=torch.float32, attn_implementation="sdpa",
    )
    vv_model.to("cuda")
    vv_model.eval()

    # CRITICAL: use set_ddpm_inference_steps, NEVER replace noise_scheduler
    vv_model.set_ddpm_inference_steps(num_steps=10)
    print("VibeVoice model loaded and ready.")


def handler(job):
    """Process a single synthesis request."""
    load_model()

    inp = job["input"]
    text = inp.get("text", "")
    voice_samples_b64 = inp.get("voice_samples_b64", [])
    cfg_scale = float(inp.get("cfg_scale", 1.8))
    seed = int(inp.get("seed", 0))
    ddpm_steps = int(inp.get("ddpm_steps", 10))
    temperature = float(inp.get("temperature", 0.8))
    do_sample = bool(inp.get("do_sample", True))
    max_new_tokens = inp.get("max_new_tokens")

    if not text:
        return {"error": "No text provided"}
    if not voice_samples_b64:
        return {"error": "No voice samples provided"}

    # Set DDPM steps (safe method)
    vv_model.set_ddpm_inference_steps(num_steps=ddpm_steps)

    # Decode voice reference WAVs to temp files
    voice_paths = []
    tmp_files = []
    try:
        for i, b64_wav in enumerate(voice_samples_b64):
            wav_bytes = base64.b64decode(b64_wav)
            tmp = tempfile.NamedTemporaryFile(
                suffix=".wav", delete=False, prefix=f"voice_{i}_"
            )
            tmp.write(wav_bytes)
            tmp.close()
            voice_paths.append(tmp.name)
            tmp_files.append(tmp.name)

        # Smart quotes cleanup (matches local server.py)
        text = text.replace("\u2019", "'").replace("\u2018", "'")
        text = text.replace("\u201c", '"').replace("\u201d", '"')

        # Process inputs
        inputs = vv_processor(
            text=[text],
            voice_samples=[voice_paths],
            return_tensors="pt",
            padding=True,
            return_attention_mask=True,
        )
        for k, v in inputs.items():
            if torch.is_tensor(v):
                inputs[k] = v.to("cuda")

        # max_new_tokens: if explicitly None or missing, no cap (natural EOS).
        # Scene-level batching provides full context, so the model stops naturally.
        # Only apply a default cap if max_new_tokens is explicitly 0 or negative.
        if max_new_tokens is not None and max_new_tokens <= 0:
            word_count = len(text.split())
            max_new_tokens = max(2000, word_count * 50)
        # If None → model generates until EOS (matches known-good render)

        # Generate
        torch.manual_seed(seed)
        with torch.no_grad():
            outputs = vv_model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                is_prefill=True,
                cfg_scale=cfg_scale,
                tokenizer=vv_processor.tokenizer,
                generation_config={
                    "do_sample": do_sample,
                    "temperature": temperature,
                },
            )

        if not outputs.speech_outputs or len(outputs.speech_outputs) == 0:
            return {"error": "No speech output generated"}

        # Use processor's save_audio (matches local pipeline exactly)
        tmp_out = tempfile.NamedTemporaryFile(
            suffix=".wav", delete=False, prefix="vv_output_"
        )
        tmp_out.close()
        tmp_files.append(tmp_out.name)

        vv_processor.save_audio(
            outputs.speech_outputs[0],
            output_path=tmp_out.name,
            sampling_rate=24000,
            normalize=False,
        )

        with open(tmp_out.name, "rb") as f:
            audio_b64 = base64.b64encode(f.read()).decode()

        # Get duration from the saved file
        import soundfile as sf
        info = sf.info(tmp_out.name)
        duration = info.duration

        return {
            "audio_b64": audio_b64,
            "duration_s": round(duration, 2),
            "sample_rate": 24000,
        }

    finally:
        # Clean up temp files
        for f in tmp_files:
            try:
                os.unlink(f)
            except OSError:
                pass


runpod.serverless.start({"handler": handler})
