from dataclasses import dataclass

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


@dataclass(frozen=True)
class FinbertConfig:
    model_id: str = "models/finbert"
    max_length: int = 512


class Finbert:
    def __init__(self, config: FinbertConfig | None = None) -> None:
        self.config = config or FinbertConfig()
        self.tokenizer = AutoTokenizer.from_pretrained(self.config.model_id)
        torch.backends.quantized.engine = "qnnpack"

        model = AutoModelForSequenceClassification.from_pretrained(self.config.model_id)
        self.model = torch.quantization.quantize_dynamic(
            model, {torch.nn.Linear}, dtype=torch.qint8
        ).eval() 
        self.id2label = self.model.config.id2label

    def predict(self, text: str) -> dict[str, float]:
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=self.config.max_length,
        ).to(self.model.device)

        with torch.no_grad():
            probs = torch.softmax(self.model(**inputs).logits[0], dim=-1).tolist()

        return {self.id2label[i]: p for i, p in enumerate(probs)}
