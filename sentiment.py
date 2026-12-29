"""Day 5: load the pretrained English sentiment classifier only when needed."""
from functools import lru_cache
from threading import Lock

MODEL_ID = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
_lock = Lock()


@lru_cache(maxsize=1)
def load_classifier():
    # Optional imports keep Days 1–4 lightweight.
    from transformers import pipeline

    return pipeline(
        "sentiment-analysis",
        model=MODEL_ID,
        framework="pt",
        device=-1,  # CPU, even if a GPU is available
        model_kwargs={"use_safetensors": True},
    )


def analyse_feedback(text: str) -> dict:
    # Prevent concurrent first requests from loading multiple model copies.
    with _lock:
        classifier = load_classifier()
        result = classifier(text, truncation=True, max_length=512)[0]
    return {
        "sentiment": result["label"],
        "score": float(result["score"]),
    }


if __name__ == "__main__":
    # Run once to download/cache the model and verify local inference.
    for example in ("The service is excellent.", "The support is terrible."):
        print(analyse_feedback(example))
