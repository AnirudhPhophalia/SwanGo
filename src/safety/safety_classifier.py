import torch
from transformers import pipeline


class SafetyClassifier:

    def __init__(self):

        self.pipe = pipeline(
            "text-classification",
            model="facebook/roberta-hate-speech-dynabench-r4-target"
        )

    def score(self, text):

        result = self.pipe(text, truncation=True, max_length=512)[0]

        if result["label"] == "hate":
            return result["score"]

        return 1 - result["score"]