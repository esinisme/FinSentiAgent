# src/sentiment.py
from typing import List

import torch
import pandas as pd
from transformers import AutoTokenizer, AutoModelForSequenceClassification


_FINBERT_MODEL_NAME = "ProsusAI/finbert"


class FinBertSentiment:
    """
    Wrapper around FinBERT for financial sentiment classification.
    """

    def __init__(self, model_name: str = _FINBERT_MODEL_NAME, device: str | None = None):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.model.to(self.device)
        self.model.eval()

        # id2label e.g. {0: 'positive', 1: 'negative', 2: 'neutral'}
        self.id2label = self.model.config.id2label

    @torch.no_grad()
    def predict(self, texts: List[str], batch_size: int = 16) -> pd.DataFrame:
        """
        Predict sentiment for a list of texts.

        Returns:
            DataFrame with columns: ['text', 'pred_label', 'positive', 'neutral', 'negative']
        """
        rows = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            encoded = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=64,
                return_tensors="pt",
            ).to(self.device)

            outputs = self.model(**encoded)
            logits = outputs.logits  # (batch, num_labels)
            probs = torch.softmax(logits, dim=-1).cpu().numpy()

            pred_ids = probs.argmax(axis=1)

            for text, pred_id, prob_vec in zip(batch, pred_ids, probs):
                label = self.id2label[int(pred_id)].lower()
                # Map to fixed columns
                prob_dict = {self.id2label[i].lower(): float(p) for i, p in enumerate(prob_vec)}

                rows.append(
                    {
                        "text": text,
                        "pred_label": label,
                        "positive": prob_dict.get("positive", 0.0),
                        "neutral": prob_dict.get("neutral", 0.0),
                        "negative": prob_dict.get("negative", 0.0),
                    }
                )

        return pd.DataFrame(rows)


def analyze_news_titles(news_df: pd.DataFrame) -> pd.DataFrame:
    """
    Given a news DataFrame with column 'title',
    returns a merged DataFrame with sentiment columns.
    """
    if "title" not in news_df.columns:
        raise ValueError("news_df must contain column 'title'")

    model = FinBertSentiment()
    sent_df = model.predict(news_df["title"].tolist())
    sent_df.rename(columns={"text": "title"}, inplace=True)
    merged = news_df.merge(sent_df, on="title", how="left")
    return merged
