import joblib
import numpy as np

MODEL_PATH = "models/sentiment_model.joblib"

class SentimentModel:
    def __init__(self, model_path: str = MODEL_PATH):
        payload = joblib.load(model_path)
        self.model = payload["model"]
        self.target_names = payload["target_names"]

    def predict(self, text: str):
        probs = self.model.predict_proba([text])[0]
        pred_idx = int(np.argmax(probs))
        pred_label = self.target_names[pred_idx]
        return pred_label, probs, self.target_names
