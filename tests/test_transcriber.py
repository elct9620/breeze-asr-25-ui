from unittest.mock import patch, MagicMock

from transcriber import detect_device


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
