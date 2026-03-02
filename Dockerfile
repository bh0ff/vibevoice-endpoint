# ============================================================
# VibeVoice 1.5B — RunPod Serverless Container (v01)
# Voice cloning via reference WAV. 24kHz PCM s16le output.
# Known-good params: cfg_scale=1.8, ddpm_steps=10,
#   do_sample=True, temperature=0.8, seed=0
# ============================================================

FROM runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04

ENV PYTHONUNBUFFERED=1
ENV HF_HOME=/app/models

WORKDIR /app

# ── Install Python dependencies ──────────────────────────────
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ── Copy VibeVoice package (not on PyPI, must be bundled) ────
COPY vibevoice/ /app/vibevoice/

# ── Pre-download model at build time (avoids cold-start) ─────
RUN python -c "\
from huggingface_hub import snapshot_download; \
snapshot_download('microsoft/VibeVoice-1.5B', local_dir='/app/models/vibevoice-1.5b'); \
print('VibeVoice 1.5B model pre-downloaded')"

# ── Copy handler ─────────────────────────────────────────────
COPY handler.py .

# ── RunPod serverless entrypoint ─────────────────────────────
CMD ["python", "handler.py"]
