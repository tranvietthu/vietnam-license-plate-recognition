import re
from typing import Optional


def normalize_text(text: Optional[str]) -> str:
    if not isinstance(text, str):
        return ""

    text = text.upper().strip()
    text = re.sub(r"[^A-Z0-9]", "", text)

    return text
