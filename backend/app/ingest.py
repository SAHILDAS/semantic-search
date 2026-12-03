"""Extract plain text with source offsets and bounded chunk sizes."""

import re
from pathlib import Path

MAX_FILE = 8 * 1024 * 1024
MAX_TEXT = 400_000
WORD = re.compile(r"\S+")


def extract(name, data):
    extension = Path(name).suffix.lower()
    if extension in {".txt", ".md"}:
        try:
            pages = [(None, data.decode("utf-8-sig"))]
        except UnicodeDecodeError as exc:
            raise ValueError("Text files must use UTF-8") from exc
    elif extension == ".pdf":
        import pymupdf

        try:
            with pymupdf.open(stream=data, filetype="pdf") as pdf:
                if pdf.needs_pass or len(pdf) > 100:
                    raise ValueError("PDF must be unlocked and have at most 100 pages")
                pages = []
                length = 0
                for number, page in enumerate(pdf, 1):
                    text = page.get_text()
                    length += len(text)
                    if length > MAX_TEXT:
                        raise ValueError("Extracted text exceeds the document limit")
                    pages.append((number, text))
        except (RuntimeError, pymupdf.FileDataError) as exc:
            raise ValueError("PDF could not be read") from exc
    else:
        raise ValueError("Upload a TXT, Markdown, or text-based PDF file")
    length = sum(len(text) for _, text in pages)
    if not length or not any(text.strip() for _, text in pages):
        raise ValueError("No readable text was found")
    if length > MAX_TEXT or any("\x00" in text for _, text in pages):
        raise ValueError("Extracted text is too large or contains binary data")
    return pages, length


def chunk(pages, count_tokens, size=96, overlap=16, strategy="fixed"):
    """Size and overlap are word counts. Every emitted chunk fits the encoder."""
    from .embedding import MAX_TOKENS

    result = []
    for page, text in pages:
        words = list(WORD.finditer(text))
        start = 0
        while start < len(words):
            end = min(start + size, len(words))
            if strategy == "sentence" and end < len(words):
                preferred = next(
                    (
                        i
                        for i in range(end, start + max(size // 2, overlap), -1)
                        if words[i - 1].group().endswith((".", "!", "?"))
                    ),
                    end,
                )
                end = preferred
            while True:
                left, right = words[start].start(), words[end - 1].end()
                snippet = text[left:right]
                count = count_tokens(snippet)
                if count <= MAX_TOKENS:
                    break
                if end == start + 1:
                    raise ValueError(
                        "An individual word exceeds the embedding token limit"
                    )
                end = start + max(1, (end - start) // 2)
            result.append(
                {
                    "page": page,
                    "char_start": left,
                    "char_end": right,
                    "content": snippet,
                    "token_count": count,
                }
            )
            if len(result) > 500:
                raise ValueError("Document produces more than 500 chunks")
            if end == len(words):
                break
            start = max(start + 1, end - overlap)
    return result
