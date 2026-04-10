from faster_whisper import WhisperModel
import os


class Transcriber:
    def __init__(self, model_size="base", device="cpu", compute_type="float32"):
        print("Loading Whisper model...")
        self.model = WhisperModel(model_size, device=device, compute_type=compute_type)
        print("Whisper model loaded.")

    def transcribe_file(self, audio_path: str, language: str | None = None) -> str:
        if not audio_path:
            return "Chưa có file audio."

        if not os.path.exists(audio_path):
            return f"Không tìm thấy file: {audio_path}"

        try:
            transcribe_kwargs = {
                "beam_size": 5,
                "vad_filter": True
            }

            if language:
                transcribe_kwargs["language"] = language

            segments, info = self.model.transcribe(audio_path, **transcribe_kwargs)

            result = []
            for segment in segments:
                if segment.text and segment.text.strip():
                    result.append(segment.text.strip())

            final_text = " ".join(result).strip()

            if not final_text:
                return "Không nhận diện được nội dung."

            detected_lang = getattr(info, "language", "unknown")
            detected_prob = getattr(info, "language_probability", None)

            if detected_prob is not None:
                return f"[Detected language: {detected_lang} | confidence: {detected_prob:.2f}]\n\n{final_text}"

            return f"[Detected language: {detected_lang}]\n\n{final_text}"

        except Exception as e:
            return f"Lỗi khi chuyển giọng nói thành văn bản: {str(e)}"