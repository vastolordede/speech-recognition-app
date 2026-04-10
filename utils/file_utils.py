import os
from datetime import datetime

OUTPUT_DIR = "data/output"

def export_text_to_txt(text: str) -> str:
    if not text or not text.strip():
        raise ValueError("Không có nội dung để xuất file.")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    file_path = os.path.join(OUTPUT_DIR, f"transcript_{timestamp}.txt")

    with open(file_path, "w", encoding="utf-8") as f:
        f.write(text.strip())

    return file_path