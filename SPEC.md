# Breeze ASR Transcription Tool

## Purpose

為非工程師提供一個本地端、隱私友善的台灣華語語音轉文字工具，透過瀏覽器介面操作，不需要雲端 API 或複雜的命令列設定。

## Users

只會基礎 Python 指令（`pip install`、`python`）的非工程師，例如內容創作者、會議記錄者、字幕製作者。使用者擁有 Windows 筆電搭配 Nvidia 顯卡（如 RTX 3050 Laptop 4GB VRAM）。

## Impacts

- 使用者從依賴雲端轉錄服務，轉為本地端處理，音檔不離開自己的電腦
- 從命令列操作轉為瀏覽器拖放操作，降低使用門檻
- 首次執行需下載模型（約 3GB），之後離線可用

## Success Criteria

- RTX 3050 Laptop 4GB VRAM 環境下，使用動態量化可正常完成轉錄
- 使用者無需接觸命令列即可完成上傳、轉錄、下載的完整流程
- 音檔不經過任何外部伺服器，全程本地處理

## Prerequisites

- Python >= 3.10
- 系統記憶體 >= 8GB（模型約 3GB，需額外記憶體進行推論）
- 首次執行需網路連線下載模型

---

## Features

| Feature | Description |
|---------|-------------|
| 音檔上傳 | 透過瀏覽器上傳音檔，支援 WAV、MP3、FLAC、M4A |
| 語音轉文字 | 使用 Breeze-ASR-25 模型將音檔轉為文字 |
| SRT 字幕輸出 | 產生帶時間戳記的標準 SRT 字幕檔 |
| 純文字輸出 | 產生不含時間戳記的純文字轉錄 |
| 結果下載 | 將轉錄結果下載為 .srt 或 .txt 檔案 |
| 自動裝置偵測 | 自動選擇最佳運算裝置（CUDA / MPS / CPU） |
| 動態量化 | 低 VRAM 環境自動套用量化以降低記憶體用量 |

## Non-goals

- 語音活動偵測（VAD）
- 批次處理（多檔同時轉錄）
- 瀏覽器麥克風即時錄音
- 音頻增強或降噪
- 說話者辨識（Speaker Diarization）
- MLX 推論後端
- Docker 部署

## User Journey

**Context**: 使用者有一段會議錄音 MP3 檔，需要產生字幕。

**Action**:
1. 執行 `python main.py` 啟動工具
2. 在瀏覽器中開啟顯示的網址
3. 拖放或點擊上傳音檔
4. 選擇輸出格式（SRT 或純文字）
5. 點擊「轉錄」按鈕
6. 等待轉錄完成，檢視結果
7. 點擊下載按鈕儲存檔案

**Outcome**: 使用者取得對應音檔內容的 SRT 字幕檔或純文字檔。

---

## Behaviors

### 裝置偵測

系統啟動時自動偵測運算裝置，使用者無需設定：

| 條件 | 裝置 | 量化 |
|------|------|------|
| CUDA 可用且 VRAM > 6GB | CUDA | 不量化 |
| CUDA 可用且 VRAM ≤ 6GB | CUDA | 動態量化 |
| MPS 可用 | MPS | 不量化 |
| 以上皆非 | CPU | 動態量化 |

### 模型載入

模型於首次點擊「轉錄」時載入（lazy loading），非應用程式啟動時：

| 階段 | 狀態訊息 | 按鈕狀態 |
|------|----------|----------|
| 使用者點擊轉錄 | 「載入模型中...」 | 停用 |
| 模型載入完成 | 「轉錄中...」 | 停用 |
| 轉錄完成 | 「轉錄完成」 | 恢復 |
| 發生錯誤 | 對應錯誤訊息 | 恢復 |

模型載入後快取於記憶體中，後續轉錄不需重新載入。

### 網路存取

應用程式以 `share=False` 啟動，僅允許本機（`127.0.0.1`）存取，確保音檔不經過外部網路。

### 動態量化

使用 PyTorch 原生動態量化，針對線性層套用 int8 量化以降低 VRAM 用量。

模型載入後，若裝置偵測結果要求量化，則先在 CPU 上完成量化再移至目標裝置進行推論。

### 音檔處理

- 接受使用者上傳的檔案路徑
- 支援格式：WAV、MP3、FLAC、M4A
- 多聲道轉為單聲道（取平均）
- 重新取樣至 16kHz
- 無檔案大小限制，依賴系統可用記憶體

### 轉錄

使用 HuggingFace Transformers 的 `AutomaticSpeechRecognitionPipeline`：
- 模型：`MediaTek-Research/Breeze-ASR-25`
- `chunk_length_s=30`（Whisper 標準 30 秒窗口，處理長音檔）
- `return_timestamps=True`（取得時間戳記供 SRT 使用）
- 模型首次使用時自動下載並快取，後續離線可用

### 輸出格式

**SRT 字幕**：每段文字對應模型回傳的一個 chunk 時間區間，格式為標準 SRT：

```
1
00:00:01,250 --> 00:00:07,250
第一段轉錄文字

2
00:00:07,500 --> 00:00:12,300
第二段轉錄文字
```

**純文字**：各段轉錄文字以換行串接，不含時間戳記。

**下載檔名**：`{原始音檔名}_{YYYYMMDD_HHmmss}.{srt|txt}`，例如 `meeting_20260322_143000.srt`。

### UI 佈局

單頁垂直佈局：

| 區域 | 說明 |
|------|------|
| 標題 | 工具名稱與簡述 |
| 上傳 | 拖放或點擊上傳音檔 |
| 格式選擇 | 選擇 SRT 或純文字，預設 SRT |
| 動作 | 「轉錄」按鈕，轉錄進行中停用，完成後恢復 |
| 狀態 | 文字狀態訊息：「載入模型中...」→「轉錄中...」→「格式化輸出中...」→「轉錄完成」。顯示偵測到的裝置資訊。不使用進度條（chunk 處理無法預估總進度） |
| 結果 | 可捲動的轉錄結果文字區域 |
| 下載 | 下載 .srt 或 .txt 檔案 |

### Error Scenarios

| 情境 | 行為 |
|------|------|
| 模型下載失敗（網路問題） | 顯示錯誤訊息，提示檢查網路連線 |
| 模型載入失敗（磁碟空間不足） | 顯示錯誤訊息，提示檢查磁碟空間 |
| GPU 記憶體不足（OOM） | 捕捉 `torch.cuda.OutOfMemoryError`，釋放 GPU 資源，在 CPU 上以量化模式重新載入模型並重新開始轉錄。狀態訊息顯示「GPU 記憶體不足，切換至 CPU 模式...」 |
| 系統記憶體不足 | 捕捉 `MemoryError`，顯示錯誤訊息「系統記憶體不足，請嘗試較短的音檔」 |
| 不支援的音檔格式 | 顯示錯誤訊息，列出支援的格式（WAV、MP3、FLAC、M4A） |
| 音檔無語音內容 | 轉錄結果為空時，顯示「未偵測到語音內容」 |
| 量化失敗 | 記錄警告，以未量化模型繼續嘗試推論 |
| 轉錄進行中再次操作 | 「轉錄」按鈕於轉錄進行中停用，完成或失敗後恢復 |

---

## Contracts

### transcriber

**輸入**：

| 參數 | 型別 | 說明 |
|------|------|------|
| `audio_path` | `str` | 使用者上傳的音檔路徑 |

裝置偵測與量化決策為 transcriber 內部行為，呼叫端不需指定。

**輸出**：segment 列表，每個 segment 包含：

| 欄位 | 型別 | 說明 |
|------|------|------|
| `text` | `str` | 該段轉錄文字 |
| `start` | `float` | 起始時間（秒） |
| `end` | `float` | 結束時間（秒） |

**錯誤**：轉錄失敗時拋出例外，由呼叫端（UI）捕捉並顯示對應錯誤訊息。

### formatter

| 函式 | 輸入 | 輸出 |
|------|------|------|
| 格式化為 SRT | segment 列表 | SRT 格式字串 |
| 格式化為純文字 | segment 列表 | 純文字字串（各段以換行串接） |

### UI ↔ transcriber 互動

| 步驟 | UI | transcriber |
|------|-----|-------------|
| 1 | 傳入音檔路徑，停用按鈕，顯示狀態 | — |
| 2 | — | 載入模型（若尚未載入）、執行轉錄 |
| 3 | 接收 segment 列表，呼叫 formatter | 回傳結果或拋出例外 |
| 4 | 顯示結果，恢復按鈕 | — |

---

## Project Structure

```
breeze-asr-25-ui/
  main.py              -- 入口：啟動 Gradio 應用
  transcriber.py       -- 模型載入、裝置偵測、量化、推論
  formatter.py         -- SRT 與純文字輸出格式化
  requirements.txt     -- 依賴套件
  pyproject.toml       -- 專案 metadata
  README.md            -- 安裝與使用說明
  SPEC.md              -- 本規格書
```

## Dependencies

| Package | Purpose |
|---------|---------|
| `torch>=2.1.0` | PyTorch 運算框架、動態量化 |
| `torchaudio>=2.1.0` | 音檔載入與重新取樣 |
| `transformers>=4.36.0` | Breeze-ASR-25 模型載入與推論 |
| `gradio>=4.0.0` | 網頁介面 |
| `accelerate>=0.25.0` | transformers 模型載入所需 |

不使用 `bitsandbytes`（Windows 相容性問題）。
不使用 `mlx`（模型無 MLX 權重）。

Windows 使用者需從 pytorch.org 安裝 CUDA 版本的 PyTorch，README 須提供對應的 pip 指令。

## Terminology

| 術語 | 定義 |
|------|------|
| 動態量化 | PyTorch 原生的推論時量化技術，將模型權重從 float32/16 壓縮為 int8，減少記憶體用量 |
| SRT | SubRip Text，標準字幕檔格式，包含序號、時間戳記和文字 |
| VRAM | 顯卡專用記憶體，決定能載入的模型大小 |
| MPS | Metal Performance Shaders，Apple Silicon 的 GPU 運算後端 |
| Chunk | Whisper 模型處理長音檔時的分段單位，每段 30 秒 |
