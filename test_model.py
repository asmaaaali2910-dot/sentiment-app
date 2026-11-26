"""Quick local test: load the model and run it on a few sentences."""
import time

from transformers import pipeline

MODEL = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"

start = time.time()
clf = pipeline("sentiment-analysis", model=MODEL)
print(f"Model loaded in {time.time() - start:.1f}s")

params = sum(p.numel() for p in clf.model.parameters())
print(f"Parameters: {params / 1e6:.1f} million")

examples = [
    "I love this car, it is fast and very comfortable.",
    "The engine broke down after two weeks. Terrible.",
    "The price is fair for this model year.",
    "Customer service never answered my calls.",
    "Great condition, low mileage, highly recommended!",
]
for text, res in zip(examples, clf(examples)):
    print(f"{res['label']:<8} {res['score']:.2%}  |  {text}")
