# Breeze ASR 語音轉文字

本地端台灣華語語音轉文字工具，使用 [Breeze-ASR-25](https://huggingface.co/MediaTek-Research/Breeze-ASR-25) 模型，透過瀏覽器介面操作。音檔全程在本機處理，不經過任何外部伺服器。

## 系統需求

- Python >= 3.12
- 系統記憶體 >= 8GB
- 首次執行需網路連線下載模型（約 3GB）

### 建議硬體

| 環境 | 說明 |
|------|------|
| NVIDIA GPU（VRAM > 6GB） | 最佳效能，不需量化 |
| NVIDIA GPU（VRAM ≤ 6GB） | 自動套用動態量化 |
| Apple Silicon (MPS) | 使用 Metal GPU 加速 |
| CPU | 自動套用動態量化，速度較慢 |

## 安裝

### 一般安裝

```bash
pip install -r requirements.txt
```

### Windows CUDA 使用者

先安裝 CUDA 版本的 PyTorch，再安裝其他依賴：

```bash
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

### 使用 uv（開發者）

```bash
uv sync
```

## 使用方式

```bash
python main.py
```

啟動後在瀏覽器開啟顯示的網址（預設 `http://127.0.0.1:7860`），然後：

1. 拖放或點擊上傳音檔（支援 WAV、MP3、FLAC、M4A）
2. 選擇輸出格式（SRT 字幕或純文字）
3. 點擊「轉錄」按鈕
4. 等待轉錄完成，檢視結果
5. 點擊下載按鈕儲存檔案

## 支援格式

- 輸入：WAV、MP3、FLAC、M4A
- 輸出：SRT 字幕檔、純文字檔
