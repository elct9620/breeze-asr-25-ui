from unittest.mock import MagicMock, patch

import pytest

from transcriber import GpuOutOfMemoryError, Transcriber, detect_device


class TestDetectDevice:
    @patch("transcriber.torch")
    def test_cuda_high_vram(self, mock_torch):
        mock_torch.cuda.is_available.return_value = True
        mock_torch.cuda.get_device_properties.return_value = MagicMock(
            total_memory=8 * 1024**3
        )
        device, quantize = detect_device()
        assert device == "cuda"
        assert quantize is False

    @patch("transcriber.torch")
    def test_cuda_low_vram(self, mock_torch):
        mock_torch.cuda.is_available.return_value = True
        mock_torch.cuda.get_device_properties.return_value = MagicMock(
            total_memory=4 * 1024**3
        )
        device, quantize = detect_device()
        assert device == "cuda"
        assert quantize is True

    @patch("transcriber.torch")
    def test_mps(self, mock_torch):
        mock_torch.cuda.is_available.return_value = False
        mock_torch.backends.mps.is_available.return_value = True
        device, quantize = detect_device()
        assert device == "mps"
        assert quantize is False

    @patch("transcriber.torch")
    def test_cpu_fallback(self, mock_torch):
        mock_torch.cuda.is_available.return_value = False
        mock_torch.backends.mps.is_available.return_value = False
        device, quantize = detect_device()
        assert device == "cpu"
        assert quantize is True


class TestEnsureModel:
    @patch("transcriber.detect_device", return_value=("cpu", True))
    @patch("transcriber.pipeline")
    @patch("transcriber.torch")
    def test_first_call_loads_model(self, mock_torch, mock_pipeline, _mock_detect):
        t = Transcriber()
        assert t._pipe is None

        t.ensure_model()

        mock_pipeline.assert_called_once()
        assert t._pipe is not None

    @patch("transcriber.detect_device", return_value=("cpu", True))
    @patch("transcriber.pipeline")
    @patch("transcriber.torch")
    def test_second_call_does_not_reload(self, mock_torch, mock_pipeline, _mock_detect):
        t = Transcriber()
        t.ensure_model()
        t.ensure_model()

        mock_pipeline.assert_called_once()


class TestLoadModel:
    @patch("transcriber.pipeline")
    @patch("transcriber.torch")
    def test_no_quantize_loads_on_target_device(self, mock_torch, mock_pipeline):
        t = Transcriber()
        t._load_model("cuda", False)

        mock_pipeline.assert_called_once_with(
            "automatic-speech-recognition",
            model="MediaTek-Research/Breeze-ASR-25",
            device="cuda",
            torch_dtype=None,
        )
        mock_torch.ao.quantization.quantize_dynamic.assert_not_called()

    @patch("transcriber.pipeline")
    @patch("transcriber.torch")
    def test_quantize_loads_on_cpu_then_moves(self, mock_torch, mock_pipeline):
        mock_pipe = MagicMock()
        mock_pipeline.return_value = mock_pipe
        mock_torch.float32 = "float32"
        mock_torch.nn.Linear = "Linear"
        mock_torch.qint8 = "qint8"

        quantized_model = MagicMock()
        mock_torch.ao.quantization.quantize_dynamic.return_value = quantized_model

        t = Transcriber()
        t._load_model("cuda", True)

        mock_pipeline.assert_called_once_with(
            "automatic-speech-recognition",
            model="MediaTek-Research/Breeze-ASR-25",
            device="cpu",
            torch_dtype="float32",
        )
        mock_torch.ao.quantization.quantize_dynamic.assert_called_once()
        quantized_model.to.assert_called_once_with("cuda")

    @patch("transcriber.pipeline")
    @patch("transcriber.torch")
    def test_quantize_failure_continues(self, mock_torch, mock_pipeline):
        mock_pipe = MagicMock()
        mock_pipeline.return_value = mock_pipe
        mock_torch.float32 = "float32"
        mock_torch.nn.Linear = "Linear"
        mock_torch.qint8 = "qint8"
        original_model = mock_pipe.model
        mock_torch.ao.quantization.quantize_dynamic.side_effect = RuntimeError("fail")

        t = Transcriber()
        t._load_model("cuda", True)

        assert t._pipe is mock_pipe
        original_model.to.assert_called_once_with("cuda")


class TestTranscribe:
    @patch("transcriber.detect_device", return_value=("cpu", False))
    @patch("transcriber.pipeline")
    @patch("transcriber.torch")
    def test_normal_transcription(self, mock_torch, mock_pipeline, _mock_detect):
        mock_pipe = MagicMock(
            return_value={
                "chunks": [
                    {"text": " 你好 ", "timestamp": (1.0, 3.5)},
                    {"text": " 世界 ", "timestamp": (3.5, 6.0)},
                ]
            }
        )
        mock_pipeline.return_value = mock_pipe

        t = Transcriber()
        segments = t.transcribe("audio.wav")

        assert len(segments) == 2
        assert segments[0] == {"text": "你好", "start": 1.0, "end": 3.5}
        assert segments[1] == {"text": "世界", "start": 3.5, "end": 6.0}

    @patch("transcriber.detect_device", return_value=("cpu", False))
    @patch("transcriber.pipeline")
    @patch("transcriber.torch")
    def test_empty_chunks_returns_empty_list(
        self, mock_torch, mock_pipeline, _mock_detect
    ):
        mock_pipeline.return_value = MagicMock(return_value={"chunks": []})

        t = Transcriber()
        assert t.transcribe("audio.wav") == []

    @patch("transcriber.detect_device", return_value=("cpu", False))
    @patch("transcriber.pipeline")
    @patch("transcriber.torch")
    def test_none_timestamp_defaults_to_zero(
        self, mock_torch, mock_pipeline, _mock_detect
    ):
        mock_pipeline.return_value = MagicMock(
            return_value={"chunks": [{"text": "test", "timestamp": (None, None)}]}
        )

        t = Transcriber()
        segments = t.transcribe("audio.wav")
        assert segments[0]["start"] == 0.0
        assert segments[0]["end"] == 0.0


class TestTranscribeOomPropagation:
    @patch("transcriber.pipeline")
    @patch("transcriber.torch")
    @patch("transcriber.detect_device", return_value=("cuda", False))
    def test_oom_raises_gpu_out_of_memory_error(
        self, _mock_detect, mock_torch, mock_pipeline
    ):
        mock_torch.cuda.OutOfMemoryError = type("OutOfMemoryError", (Exception,), {})

        mock_pipe = MagicMock()
        mock_pipe.side_effect = mock_torch.cuda.OutOfMemoryError()
        mock_pipeline.return_value = mock_pipe

        t = Transcriber()

        with pytest.raises(GpuOutOfMemoryError):
            t.transcribe("audio.wav")


class TestFallbackCpu:
    @patch("transcriber.pipeline")
    @patch("transcriber.torch")
    def test_fallback_clears_cache_and_reloads(self, mock_torch, mock_pipeline):
        mock_torch.float32 = "float32"
        mock_torch.nn.Linear = "Linear"
        mock_torch.qint8 = "qint8"

        t = Transcriber()
        t._pipe = MagicMock()
        t._device = "cuda"

        t.fallback_cpu()

        mock_torch.cuda.empty_cache.assert_called_once()
        assert t._device == "cpu"
        assert t._quantize is True
        mock_pipeline.assert_called_once_with(
            "automatic-speech-recognition",
            model="MediaTek-Research/Breeze-ASR-25",
            device="cpu",
            torch_dtype="float32",
        )

    @patch("transcriber.pipeline")
    @patch("transcriber.torch")
    def test_fallback_from_cpu_skips_cache_clear(self, mock_torch, mock_pipeline):
        mock_torch.float32 = "float32"
        mock_torch.nn.Linear = "Linear"
        mock_torch.qint8 = "qint8"

        t = Transcriber()
        t._pipe = MagicMock()
        t._device = "cpu"

        t.fallback_cpu()

        mock_torch.cuda.empty_cache.assert_not_called()
        mock_pipeline.assert_called_once()
