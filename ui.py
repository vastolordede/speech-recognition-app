import gradio as gr
from core.transcriber import Transcriber
from utils.file_utils import export_text_to_txt

transcriber = Transcriber(model_size="base", device="cpu", compute_type="float32")


def transcribe_audio(audio_path):
    return transcriber.transcribe_file(audio_path)


def export_text(text):
    try:
        return export_text_to_txt(text)
    except ValueError:
        return None


with gr.Blocks(title="Speech Recognition App") as app:
    gr.Markdown("# 🎤 Speech Recognition App")
    gr.Markdown(
        "Ứng dụng chuyển giọng nói thành văn bản từ file audio hoặc microphone."
    )

    with gr.Tabs():
        with gr.Tab("Audio → Text"):
            audio_input = gr.Audio(
                sources=["upload"],
                type="filepath",
                label="Kéo thả hoặc chọn file audio",
            )

            text_output = gr.Textbox(
                label="Kết quả văn bản",
                lines=15,
                placeholder="Nội dung sẽ hiển thị ở đây...",
            )

            with gr.Row():
                btn = gr.Button("Transcribe")
                export_btn = gr.Button("Export TXT")

            file_download = gr.File(label="Tải file TXT")

            btn.click(fn=transcribe_audio, inputs=audio_input, outputs=text_output)

            export_btn.click(fn=export_text, inputs=text_output, outputs=file_download)

        with gr.Tab("Speech (Mic)"):
            mic_input = gr.Audio(
                sources=["microphone"], type="filepath", label="Ghi âm từ microphone"
            )

            mic_output = gr.Textbox(
                label="Kết quả văn bản",
                lines=15,
                placeholder="Nội dung từ mic sẽ hiển thị ở đây...",
            )

            with gr.Row():
                mic_btn = gr.Button("Transcribe")
                mic_export = gr.Button("Export TXT")

            mic_file = gr.File(label="Tải file TXT")

            mic_btn.click(fn=transcribe_audio, inputs=mic_input, outputs=mic_output)

            mic_export.click(fn=export_text, inputs=mic_output, outputs=mic_file)

app.launch()
