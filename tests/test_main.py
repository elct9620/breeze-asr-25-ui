from unittest.mock import patch

import pytest


class TestGetDeviceInfo:
    @patch("main.detect_device", return_value=("cuda", False))
    def test_cuda_without_quantize(self, _mock):
        from main import get_device_info

        info = get_device_info()
        assert "CUDA (GPU)" in info
        assert "量化" not in info

    @patch("main.detect_device", return_value=("cuda", True))
    def test_cuda_with_quantize(self, _mock):
        from main import get_device_info

        info = get_device_info()
        assert "CUDA (GPU)" in info
        assert "動態量化" in info

    @patch("main.detect_device", return_value=("mps", False))
    def test_mps(self, _mock):
        from main import get_device_info

        info = get_device_info()
        assert "MPS (Apple GPU)" in info

    @patch("main.detect_device", return_value=("cpu", True))
    def test_cpu(self, _mock):
        from main import get_device_info

        info = get_device_info()
        assert "CPU" in info
        assert "動態量化" in info


class TestValidateAudio:
    def test_none_raises_error(self):
        from main import validate_audio
        import gradio as gr

        with pytest.raises(gr.Error, match="請先上傳音檔"):
            validate_audio(None)

    def test_unsupported_format_raises_error(self):
        from main import validate_audio
        import gradio as gr

        with pytest.raises(gr.Error, match="不支援的音檔格式"):
            validate_audio("file.ogg")

    @pytest.mark.parametrize("ext", [".wav", ".mp3", ".flac", ".m4a"])
    def test_supported_formats_pass(self, ext):
        from main import validate_audio

        validate_audio(f"audio{ext}")
