import json
import os
import pickle

import gradio as gr
import torch
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import BertForSequenceClassification, BertTokenizer

# === Load company configuration ===
# Pick a different company by setting COMPANY_CONFIG, e.g.
#   COMPANY_CONFIG=acme_config.json python main.py
CONFIG_PATH = os.environ.get("COMPANY_CONFIG", "company_config.json")
with open(CONFIG_PATH, "r", encoding="utf-8") as f:
    cfg = json.load(f)

TITLE = cfg.get("title", "Mail Classifier")
DESCRIPTION = cfg.get("description", "Enter an email text to classify it.")
MODEL_PATH = cfg.get("model_path", "./mail_classifier_model")
LABEL_ENCODER_PATH = cfg.get("label_encoder_path", "label_encoder.pkl")
MAX_LENGTH = cfg.get("max_length", 128)
DEFAULT_EMAIL = cfg.get("default_email", "general@company.com")
PORT = int(os.environ.get("PORT", cfg.get("port", 8000)))
routing_map = cfg.get("routing_map", {})

# === Load model and tokenizer ===
model = BertForSequenceClassification.from_pretrained(MODEL_PATH)
tokenizer = BertTokenizer.from_pretrained(MODEL_PATH)
model.eval()

# === Load label encoder ===
with open(LABEL_ENCODER_PATH, "rb") as f:
    le = pickle.load(f)

id2label = dict(enumerate(le.classes_))

# Warn about routing keys that don't match the model's labels (typos, wrong model)
_unknown = set(routing_map) - set(id2label.values())
if _unknown:
    print(f"WARNING: routing_map has categories the model doesn't predict: {sorted(_unknown)}")
_unrouted = set(id2label.values()) - set(routing_map)
if _unrouted:
    print(f"WARNING: no route for these categories (will use default): {sorted(_unrouted)}")


def classify(text: str):
    """Return (predicted_label, forward_to) for an email text."""
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=MAX_LENGTH)
    with torch.no_grad():
        outputs = model(**inputs)
        predicted_class_id = torch.argmax(outputs.logits, dim=1).item()
    label = id2label[predicted_class_id]
    return label, routing_map.get(label, DEFAULT_EMAIL)


# === FastAPI Setup ===
app = FastAPI()


class Email(BaseModel):
    text: str


@app.get("/health")
def health():
    return {"message": TITLE, "categories": sorted(id2label.values())}


@app.post("/predict")
def predict(email: Email):
    label, forward_to = classify(email.text)
    return {
        "email_text": email.text,
        "predicted_category": label,
        "forward_to": forward_to,
        "message": f"Email forwarded to {forward_to}",
    }


# ----------------- GRADIO UI -----------------
def classify_email(email_text: str):
    label, forward_to = classify(email_text)
    return f"Category: {label}\nForward To: {forward_to}"


iface = gr.Interface(
    fn=classify_email,
    inputs=gr.Textbox(lines=5, placeholder="Paste email text here..."),
    outputs="text",
    title=TITLE,
    description=DESCRIPTION,
)

# ----------------- APP ENTRYPOINT -----------------
app = gr.mount_gradio_app(app, iface, path="/")  # Gradio UI at root "/"

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=PORT)
