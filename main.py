import errno
import os

import gradio as gr

from formatter import format_srt, format_text, save_result
from transcriber import GpuOutOfMemoryError, Transcriber, detect_device

transcriber = Transcriber()


def get_device_info() -> str:
    device, quantize = detect_device()
    labels = {"cuda": "CUDA (GPU)", "mps": "MPS (Apple GPU)", "cpu": "CPU"}
    info = f"偵測到裝置：{labels.get(device, device)}"
    if quantize:
        info += "（將使用動態量化）"
    return info


SUPPORTED_FORMATS = {".wav", ".mp3", ".flac"}


def validate_audio(audio_path):
    if audio_path is None:
        raise gr.Error("請先上傳音檔")

    ext = os.path.splitext(audio_path)[1].lower()
    if ext not in SUPPORTED_FORMATS:
        raise gr.Error(
            f"不支援的音檔格式，支援格式：{', '.join(sorted(SUPPORTED_FORMATS))}"
        )


def do_transcribe(audio_path, output_format):
    validate_audio(audio_path)

    yield {
        status_text: "載入模型中...",
        transcribe_btn: gr.update(interactive=False),
        output_text: "",
        download_file: gr.update(value=None),
    }

    try:
        transcriber.ensure_model()
    except ConnectionError:
        yield {
            status_text: "模型下載失敗，請檢查網路連線",
            transcribe_btn: gr.update(interactive=True),
        }
        return
    except OSError as e:
        if e.errno == errno.ENOSPC:
            yield {
                status_text: "模型載入失敗，請檢查磁碟空間",
                transcribe_btn: gr.update(interactive=True),
            }
        else:
            yield {
                status_text: f"模型載入失敗：{e}",
                transcribe_btn: gr.update(interactive=True),
            }
        return
    except Exception as e:
        yield {
            status_text: f"模型載入失敗：{e}",
            transcribe_btn: gr.update(interactive=True),
        }
        return

    yield {status_text: "轉錄中..."}

    try:
        segments = transcriber.transcribe(audio_path)
    except GpuOutOfMemoryError:
        yield {status_text: "GPU 記憶體不足，切換至 CPU 模式..."}
        transcriber.fallback_cpu()
        try:
            segments = transcriber.transcribe(audio_path)
        except Exception as e:
            yield {
                status_text: f"轉錄失敗：{e}",
                transcribe_btn: gr.update(interactive=True),
            }
            return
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

    audio_name = os.path.splitext(os.path.basename(audio_path))[0]
    tmp_path = save_result(result, audio_name, file_ext)

    yield {
        status_text: "轉錄完成",
        output_text: result,
        transcribe_btn: gr.update(interactive=True),
        download_file: gr.update(value=tmp_path),
    }


with gr.Blocks(title="Breeze ASR 語音轉文字") as app:
    gr.Markdown("# Breeze ASR 語音轉文字\n本地端台灣華語語音轉文字工具")

    with gr.Row():
        with gr.Column():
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

        with gr.Column():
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
