import logging

import torch
import torch.ao.quantization
from transformers import pipeline

MODEL_NAME = "MediaTek-Research/Breeze-ASR-25"

logger = logging.getLogger(__name__)


class GpuOutOfMemoryError(Exception):
    pass


def detect_device() -> tuple[str, bool]:
    if torch.cuda.is_available():
        vram = torch.cuda.get_device_properties(0).total_memory
        if vram > 6 * 1024**3:
            return "cuda", False
        return "cuda", True

    if torch.backends.mps.is_available():
        return "mps", False

    return "cpu", True


class Transcriber:
    def __init__(self):
        self._pipe = None
        self._device = None
        self._quantize = None

    def _load_model(self, device: str, quantize: bool):
        logger.info("載入模型至 %s (量化: %s)", device, quantize)
        pipe = pipeline(
            "automatic-speech-recognition",
            model=MODEL_NAME,
            device="cpu" if quantize else device,
            torch_dtype=torch.float32 if quantize else None,
        )

        if quantize:
            try:
                pipe.model = torch.ao.quantization.quantize_dynamic(
                    pipe.model, {torch.nn.Linear}, dtype=torch.qint8
                )
            except Exception:
                logger.warning("量化失敗，使用未量化模型繼續")

            if device != "cpu":
                pipe.model = pipe.model.to(device)
                pipe.device = torch.device(device)

        self._pipe = pipe
        self._device = device
        self._quantize = quantize

    def ensure_model(self):
        if self._pipe is not None:
            return
        device, quantize = detect_device()
        self._load_model(device, quantize)

    def fallback_cpu(self):
        if self._device != "cpu":
            torch.cuda.empty_cache()
        self._pipe = None
        self._load_model("cpu", True)

    def transcribe(self, audio_path: str) -> list[dict]:
        self.ensure_model()

        try:
            result = self._pipe(
                audio_path,
                chunk_length_s=30,
                return_timestamps=True,
            )
        except torch.cuda.OutOfMemoryError as e:
            raise GpuOutOfMemoryError() from e

        chunks = result.get("chunks", [])
        if not chunks:
            return []

        segments = []
        for chunk in chunks:
            timestamp = chunk.get("timestamp", (0.0, 0.0))
            segments.append(
                {
                    "text": chunk["text"].strip(),
                    "start": timestamp[0] if timestamp[0] is not None else 0.0,
                    "end": timestamp[1] if timestamp[1] is not None else 0.0,
                }
            )

        return segments
