# AI-Powered Ticket Creation System (Multi-Model Ensemble)

This project provides a **Gradio-based UI** for generating structured IT support tickets using a **saved multi-model transformer ensemble**.  
⚠️ **No retraining is performed** — models are loaded directly from disk.

---

## 📌 Features

- Multi-model ensemble inference
  - **Category**: BERT + DistilBERT
  - **Priority**: BERT + RoBERTa
- GPU/CPU auto-detection
- Entity extraction (devices, apps, error codes)
- Clean JSON ticket output
- Colab-ready & demo-ready

---

## 📂 Project Structure

```
models/
├── category/
│   ├── bert/
│   ├── distilbert/
│   └── label_encoder.pkl
└── priority/
    ├── bert/
    ├── roberta/
    └── label_encoder.pkl
```

---

## 🚀 Setup Instructions (Google Colab)

### Step 1: Install Dependencies
```bash
pip install gradio transformers torch joblib numpy
```

### Step 2: Upload & Unzip Models
```python
from google.colab import files
files.upload()  # upload models.zip

!unzip models.zip
```

Verify:
```bash
ls models/category
ls models/priority
```

---

## ▶️ Run the Application

Execute the provided notebook or Python script containing the Gradio UI code.

```python
interface.launch(share=True)
```

A public URL will be generated for demos and screenshots.

---

## 🧠 How It Works

1. User enters a ticket description
2. Text is passed to:
   - Category ensemble (BERT + DistilBERT)
   - Priority ensemble (BERT + RoBERTa)
3. Softmax probabilities are averaged
4. Final label is decoded using saved LabelEncoders
5. Entities are extracted via regex
6. A structured ticket is generated

---

## 🧪 Sample Output

```json
{
  "ticket_id": "INC-9f3a",
  "title": "Auto-generated Support Ticket",
  "category": "Network Issue",
  "priority": "High",
  "status": "Open",
  "entities": {
    "devices": ["laptop"],
    "applications": ["vpn"],
    "error_codes": []
  }
}
```

---

## 🎓 Viva / Demo Explanation

> “I deployed a trained multi-model ensemble using Gradio.  
> The system loads pre-trained transformer models from disk and performs real-time inference without retraining.”

---

## ✅ Submission Checklist

- ✔ No training code included
- ✔ Saved models used
- ✔ Ensemble inference implemented
- ✔ UI working in Colab
- ✔ Demo-ready

---

## 📜 License

For academic and demonstration use.
