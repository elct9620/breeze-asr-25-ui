import os
import tempfile
from datetime import datetime

import gradio as gr

from formatter import format_srt, format_text
from transcriber import Transcriber, detect_device

transcriber = Transcriber()


def get_device_info() -> str:
    device, quantize = detect_device()
    labels = {"cuda": "CUDA (GPU)", "mps": "MPS (Apple GPU)", "cpu": "CPU"}
    info = f"偵測到裝置：{labels.get(device, device)}"
    if quantize:
        info += "（將使用動態量化）"
    return info


def _save_result(content: str, audio_path: str, file_ext: str) -> str:
    original_name = os.path.splitext(os.path.basename(audio_path))[0]
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{original_name}_{timestamp}.{file_ext}"

    tmp_path = os.path.join(tempfile.gettempdir(), filename)
    with open(tmp_path, "w", encoding="utf-8") as f:
        f.write(content)
    return tmp_path


def do_transcribe(audio_path, output_format):
    if audio_path is None:
        raise gr.Error("請先上傳音檔")

    ext = os.path.splitext(audio_path)[1].lower()
    supported = {".wav", ".mp3", ".flac", ".m4a"}
    if ext not in supported:
        raise gr.Error(f"不支援的音檔格式，支援格式：{', '.join(sorted(supported))}")

    yield {
        status_text: "載入模型中...",
        transcribe_btn: gr.update(interactive=False),
        output_text: "",
        download_file: gr.update(value=None),
    }

    try:
        transcriber.ensure_model()
    except Exception as e:
        yield {
            status_text: f"模型載入失敗：{e}",
            transcribe_btn: gr.update(interactive=True),
        }
        return

    yield {status_text: "轉錄中..."}

    try:
        segments = transcriber.transcribe(audio_path)
    except MemoryError:
        yield {
            status_text: "系統記憶體不足，請嘗試較短的音檔",
            transcribe_btn: gr.update(interactive=True),
        }
        return
    except Exception as e:
        yield {
            status_text: f"轉錄失敗：{e}",
            transcribe_btn: gr.update(interactive=True),
        }
        return

    if not segments:
        yield {
            status_text: "未偵測到語音內容",
            output_text: "",
            transcribe_btn: gr.update(interactive=True),
            download_file: gr.update(value=None),
        }
        return

    yield {status_text: "格式化輸出中..."}

    if output_format == "SRT 字幕":
        result = format_srt(segments)
        file_ext = "srt"
    else:
        result = format_text(segments)
        file_ext = "txt"

    tmp_path = _save_result(result, audio_path, file_ext)

    yield {
        status_text: "轉錄完成",
        output_text: result,
        transcribe_btn: gr.update(interactive=True),
        download_file: gr.update(value=tmp_path),
    }


with gr.Blocks(title="Breeze ASR 語音轉文字") as app:
    gr.Markdown("# Breeze ASR 語音轉文字\n本地端台灣華語語音轉文字工具")

    audio_input = gr.Audio(
        label="上傳音檔",
        type="filepath",
        sources=["upload"],
    )

    format_radio = gr.Radio(
        choices=["SRT 字幕", "純文字"],
        value="SRT 字幕",
        label="輸出格式",
    )

    transcribe_btn = gr.Button("轉錄", variant="primary")

    status_text = gr.Textbox(
        label="狀態",
        value=get_device_info(),
        interactive=False,
    )

    output_text = gr.Textbox(
        label="轉錄結果",
        lines=15,
        interactive=False,
    )

    download_file = gr.File(label="下載結果")

    transcribe_btn.click(
        fn=do_transcribe,
        inputs=[audio_input, format_radio],
        outputs=[status_text, transcribe_btn, output_text, download_file],
    )

if __name__ == "__main__":
    app.launch(share=False)
