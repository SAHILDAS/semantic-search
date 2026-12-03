"""Single local encoder instance. Downloads are explicitly opted into."""

import os
from functools import cached_property
from threading import Lock

import numpy as np

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
DIMENSION = 384
MAX_TOKENS = 256
FINGERPRINT = f"{MODEL}@{REVISION}:384:l2:v1"


class Encoder:
    fingerprint = FINGERPRINT
    dimension = DIMENSION

    def __init__(self):
        self.lock = Lock()

    @cached_property
    def model(self):
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(
            MODEL,
            revision=REVISION,
            device="cpu",
            trust_remote_code=False,
            local_files_only=True,
            model_kwargs={"use_safetensors": True},
        )

    def token_count(self, text):
        return len(
            self.model.tokenizer.encode(
                text, add_special_tokens=True, truncation=False, verbose=False
            )
        )

    def encode(self, texts):
        with self.lock:
            if any(self.token_count(text) > MAX_TOKENS for text in texts):
                raise ValueError(f"Text exceeds {MAX_TOKENS} model tokens")
            vectors = self.model.encode(
                texts,
                normalize_embeddings=True,
                batch_size=16,
                show_progress_bar=False,
            )
            return np.ascontiguousarray(vectors, dtype=np.float32)


def download():
    from huggingface_hub import snapshot_download

    snapshot_download(
        MODEL,
        revision=REVISION,
        allow_patterns=["*.json", "vocab.txt", "model.safetensors"],
    )
    print(
        f"Cached {MODEL}@{REVISION} under {os.getenv('HF_HOME', 'the Hugging Face cache')}"
    )
    Encoder().encode(["Verify the local model."])


if __name__ == "__main__":
    download()
