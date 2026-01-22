import torch, joblib, numpy as np
from transformers import (
    BertTokenizer, BertForSequenceClassification,
    DistilBertTokenizer, DistilBertForSequenceClassification,
    RobertaTokenizer, RobertaForSequenceClassification
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# CATEGORY
cat_bert = BertForSequenceClassification.from_pretrained("backend/models/category/bert").to(device)
cat_bert_tok = BertTokenizer.from_pretrained("backend/models/category/bert")

cat_distil = DistilBertForSequenceClassification.from_pretrained("backend/models/category/distilbert").to(device)
cat_distil_tok = DistilBertTokenizer.from_pretrained("backend/models/category/distilbert")

le_category = joblib.load("backend/models/category/label_encoder.pkl")

# PRIORITY
pri_bert = BertForSequenceClassification.from_pretrained("backend/models/priority/bert").to(device)
pri_bert_tok = BertTokenizer.from_pretrained("backend/models/priority/bert")

pri_roberta = RobertaForSequenceClassification.from_pretrained("backend/models/priority/roberta").to(device)
pri_roberta_tok = RobertaTokenizer.from_pretrained("backend/models/priority/roberta")

le_priority = joblib.load("backend/models/priority/label_encoder.pkl")

def _predict(model, tok, text):
    enc = tok(text, return_tensors="pt", truncation=True, padding=True).to(device)
    with torch.no_grad():
        logits = model(**enc).logits
    return torch.softmax(logits, dim=1).cpu().numpy()

def predict_category(text):
    probs = (_predict(cat_bert, cat_bert_tok, text) +
             _predict(cat_distil, cat_distil_tok, text)) / 2
    return le_category.inverse_transform([np.argmax(probs)])[0]

def predict_priority(text):
    probs = (_predict(pri_bert, pri_bert_tok, text) +
             _predict(pri_roberta, pri_roberta_tok, text)) / 2
    return le_priority.inverse_transform([np.argmax(probs)])[0]
