import nltk
from typing import List

nltk.download("punkt")


def chunk_text(text: str, chunk_size: int = 500) -> List[str]:
    """
    Split text into chunks of fixed size.
    """
    sentences = nltk.sent_tokenize(text)
    chunks = []
    current_chunk = ""

    for sentence in sentences:
        if len(current_chunk) + len(sentence) <= chunk_size:
            current_chunk += " " + sentence
        else:
            chunks.append(current_chunk.strip())
            current_chunk = sentence

    if current_chunk:
        chunks.append(current_chunk.strip())

    return chunks
