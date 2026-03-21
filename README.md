# Breeze ASR 語音轉文字

本地端台灣華語語音轉文字工具，使用聯發科 [Breeze-ASR-25](https://huggingface.co/MediaTek-Research/Breeze-ASR-25) 模型，透過瀏覽器介面操作。**音檔全程在你的電腦上處理，不會上傳到任何外部伺服器。**

## 功能特色

- 支援 WAV、MP3、FLAC 音檔格式
- 輸出 SRT 字幕檔或純文字檔
- 自動偵測 GPU 加速（NVIDIA CUDA / Apple Silicon）
- 低 VRAM 環境自動套用量化，降低記憶體需求
- 瀏覽器介面操作，不需輸入任何指令即可使用

## 系統需求

- Python 3.12 或以上
- 系統記憶體（RAM）8GB 以上
- 首次執行需要網路連線下載模型（約 3GB）

### 建議硬體

| 環境 | 說明 |
|------|------|
| NVIDIA GPU（VRAM > 6GB） | 最佳效能，不需量化 |
| NVIDIA GPU（VRAM ≤ 6GB） | 自動套用動態量化 |
| Apple Silicon (MPS) | 使用 Metal GPU 加速 |
| 僅使用 CPU | 自動套用動態量化，速度較慢但仍可使用 |

## 安裝步驟

### 第一步：安裝 Python

如果你的電腦還沒有安裝 Python，請前往 [python.org](https://www.python.org/downloads/) 下載並安裝 **Python 3.12** 或以上版本。

> **Windows 使用者注意：** 安裝時請務必勾選 **「Add Python to PATH」**，否則後續步驟會無法執行。

### 第二步：下載本專案

**方法一：直接下載 ZIP（推薦給不熟悉 Git 的使用者）**

1. 點擊本頁面上方的綠色 **「Code」** 按鈕
2. 選擇 **「Download ZIP」**
3. 下載後解壓縮到你想要的位置

**方法二：使用 Git**

```bash
git clone https://github.com/elct9620/Breeze-ASR-25-UI.git
cd Breeze-ASR-25-UI
```

### 第三步：安裝依賴套件

開啟終端機（參考下方「如何開啟終端機」），切換到專案資料夾後執行：

```bash
pip install -r requirements.txt
```

#### Windows CUDA 使用者（有 NVIDIA 顯示卡）

如果你有 NVIDIA 顯示卡並且想使用 GPU 加速，請**先**執行以下指令安裝 CUDA 版本的 PyTorch，**再**安裝其他依賴：

```bash
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

#### 開發者安裝

使用 [uv](https://docs.astral.sh/uv/) 管理依賴：

```bash
uv sync
```

## 啟動方式

### 如何開啟終端機

| 作業系統 | 方法 |
|----------|------|
| **Windows** | 按下 `Win` 鍵，搜尋「**命令提示字元**」或「**cmd**」，點擊開啟 |
| **macOS** | 按下 `Cmd + 空白鍵`，搜尋「**終端機**」或「**Terminal**」，點擊開啟 |

### 執行程式

在終端機中，先切換到專案資料夾，再啟動程式：

```bash
cd 你的專案路徑/Breeze-ASR-25-UI
python main.py
```

啟動後，終端機會顯示一個網址（預設為 `http://127.0.0.1:7860`）。在瀏覽器中開啟這個網址，就可以看到操作介面。

### 操作流程

1. 拖放或點擊上傳音檔
2. 選擇輸出格式（SRT 字幕或純文字）
3. 點擊「轉錄」按鈕
4. 等待轉錄完成，檢視結果
5. 點擊下載按鈕儲存檔案

## 常見問題與障礙排除

### 執行 `python` 時顯示「找不到命令」

- **Windows：** 安裝 Python 時沒有勾選「Add Python to PATH」。請重新執行安裝程式，選擇「Modify」並勾選該選項。或者嘗試使用 `python3` 取代 `python`。
- **macOS：** 請嘗試使用 `python3` 取代 `python`。如果仍然找不到，請透過 [python.org](https://www.python.org/downloads/) 重新安裝。

### 想使用 NVIDIA GPU 加速（CUDA）

1. 確認你的顯示卡支援 CUDA：[NVIDIA CUDA GPUs 列表](https://developer.nvidia.com/cuda-gpus)
2. 安裝 [NVIDIA CUDA Toolkit 12.1](https://developer.nvidia.com/cuda-12-1-0-download-archive) 或更新版本
3. 安裝完成後，依照上方「Windows CUDA 使用者」的步驟安裝 PyTorch

### Windows 相關問題

- **長路徑限制：** 如果安裝套件時出現路徑過長的錯誤，請將專案放在較短的路徑下（例如 `C:\ASR`）。
- **權限不足：** 如果出現權限錯誤，請嘗試以「系統管理員身分」開啟命令提示字元。

### macOS Apple Silicon 注意事項

Apple Silicon（M1/M2/M3/M4 系列）的 Mac 會自動使用 Metal GPU 加速，不需要額外設定。如果遇到問題，請確認 Python 是 ARM 原生版本（非 Rosetta 模擬）。

### 模型下載失敗

首次執行時需要從 Hugging Face 下載模型，如果下載失敗：

- 確認網路連線正常
- 如果在公司或學校網路下，可能需要設定代理伺服器（proxy）
- 可以嘗試重新執行程式，下載會從中斷處繼續

### 記憶體不足

- 程式會自動偵測可用記憶體，在記憶體不足時套用量化以減少使用量
- 如果仍然不足，請關閉其他佔用大量記憶體的程式後重試
- GPU 記憶體不足時，程式會自動改用 CPU 執行

## 支援格式

- 輸入：WAV、MP3、FLAC
- 輸出：SRT 字幕檔、純文字檔

## 致謝

- 語音辨識模型：[MediaTek Research Breeze-ASR-25](https://huggingface.co/MediaTek-Research/Breeze-ASR-25)
- 轉錄處理參考：[MTK-Breeze-ASR-25-colab-transcriptor](https://github.com/thc1006/MTK-Breeze-ASR-25-colab-transcriptor)

## 授權條款

本專案採用 MIT License 授權。詳見 [LICENSE](LICENSE) 檔案。
