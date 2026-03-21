# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

本地端台灣華語語音轉文字工具，使用 MediaTek Breeze-ASR-25 模型，透過 Gradio 瀏覽器介面操作。音檔全程在本機處理。

## Commands

```bash
# 開發環境安裝（含 dev dependencies）
uv sync

# 一般使用者安裝（透過匯出的 requirements.txt）
pip install -r requirements.txt

# 匯出 requirements.txt（不含 dev dependencies、不含 hash）
uv export --no-hashes --no-dev > requirements.txt

# 啟動應用
python main.py

# 執行全部測試
uv run pytest

# 執行單一測試檔案
uv run pytest tests/test_formatter.py

# 執行單一測試
uv run pytest tests/test_formatter.py::TestFormatSrt::test_single_segment

# 程式碼檢查（lint）
uv run ruff check .

# 程式碼格式化
uv run ruff format .

# 自動修復 lint 問題
uv run ruff check --fix .
```

## Architecture

三個模組，單向依賴：`main.py` → `transcriber.py` / `formatter.py`

- **main.py** — Gradio UI 入口，組裝 UI 元件、驗證輸入、協調轉錄流程（使用 generator yield 逐步更新 UI 狀態）
- **transcriber.py** — 模型載入（lazy loading）、裝置偵測（CUDA/MPS/CPU）、動態量化、ASR 推論。`Transcriber` 類別快取模型實例
- **formatter.py** — 將 segment 列表格式化為 SRT 字幕或純文字，以及儲存結果檔案

### 資料流

音檔路徑 → `Transcriber.transcribe()` → `list[dict]`（含 text/start/end）→ `format_srt()` 或 `format_text()` → 字串結果

## Key Conventions

- Python >= 3.12，使用 uv 管理依賴
- 測試使用 pytest，放在 `tests/` 目錄，以 `unittest.mock.patch` 隔離硬體相關邏輯
- UI 文字皆為繁體中文
- 使用 ruff 進行 lint（規則：E, F, I, UP）與格式化
- 不使用 `bitsandbytes`（Windows 相容性）、不使用 `mlx`（無模型權重）
