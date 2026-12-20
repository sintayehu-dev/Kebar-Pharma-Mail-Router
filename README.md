# 📬 Kebar Pharma Mail Router

AI-powered email triage. A fine-tuned **BERT** model reads an incoming email, identifies its category, and tells you which department should handle it.

## ✨ Features

- **BERT classification** – understands the intent of each email
- **Auto-routing** – maps every category to a department address
- **REST API + web UI** – FastAPI endpoint and a Gradio page
- **Configurable** – company name, categories and routes live in one JSON file

## 🚀 Quick start

```bash
pip install -r requirements.txt
python main.py
```

Open **http://localhost:8000** for the web UI.

> Requires a trained model in `./mail_classifier_model` and a matching `label_encoder.pkl`.

## 🔌 API

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "I forgot my WiFi password"}'
```

```json
{
  "predicted_category": "IT Support",
  "forward_to": "it@company.com"
}
```

`GET /health` returns the app title and supported categories.

## ⚙️ Configuration

Edit [company_config.json](company_config.json), or point to another file:

```bash
COMPANY_CONFIG=other_company.json python main.py
```

| Key | Purpose |
|---|---|
| `company_name`, `title`, `description` | Branding shown in the UI |
| `model_path`, `label_encoder_path` | Trained model and label encoder |
| `routing_map` | Category → destination email |
| `default_email` | Fallback when a category has no route |
| `max_length`, `port` | Model and server settings |

`routing_map` keys must match the model's category names exactly. The app warns at startup if they don't.

## 🧠 How it works

```
Email → Tokenizer → BERT → Category → Routing map → Destination address
```

## 🛠 Tech stack

BERT (Hugging Face Transformers) · PyTorch · FastAPI · Uvicorn · Gradio

## 🔄 Adapting to another company

1. Label example emails with your own categories
2. Retrain the model (see `project pretrianed.ipynb`)
3. Update `routing_map` and branding in the config file
