import os
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"

import sqlite3
from datetime import datetime
import pandas as pd
import numpy as np
import torch
import gradio as gr
import joblib

from transformers import (
    BertTokenizer, BertForSequenceClassification,
    DistilBertTokenizer, DistilBertForSequenceClassification,
    RobertaTokenizer, RobertaForSequenceClassification
)

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# =========================================================
# CONFIG
# =========================================================
DB = "data/tickets.db"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =========================================================
# USERS
# =========================================================
USERS = {
    "user1": {"password": "user123", "role": "user"},
    "user2": {"password": "user123", "role": "user"},
    "admin": {"password": "admin123", "role": "admin"},
}

SESSION = {"user": None, "role": None}

# =========================================================
# DATABASE
# =========================================================
def init_db():
    con = sqlite3.connect(DB)
    c = con.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS tickets (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT,
            title TEXT,
            description TEXT,
            category TEXT,
            priority TEXT,
            status TEXT,
            agent TEXT,
            created_at TEXT
        )
    """)
    c.execute("""
        CREATE TABLE IF NOT EXISTS activity (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ticket_id INTEGER,
            action TEXT,
            timestamp TEXT
        )
    """)
    con.commit()
    con.close()

init_db()

# =========================================================
# DB HELPERS
# =========================================================
def log_activity(tid, action):
    con = sqlite3.connect(DB)
    c = con.cursor()
    c.execute(
        "INSERT INTO activity VALUES (NULL, ?, ?, ?)",
        (tid, action, datetime.utcnow().isoformat())
    )
    con.commit()
    con.close()

def insert_ticket(desc, cat, pri):
    con = sqlite3.connect(DB)
    c = con.cursor()
    c.execute("""
        INSERT INTO tickets VALUES
        (NULL, ?, ?, ?, ?, ?, 'Open', '', ?)
    """, (
        SESSION["user"], desc[:60], desc, cat, pri,
        datetime.utcnow().isoformat()
    ))
    tid = c.lastrowid
    con.commit()
    con.close()
    log_activity(tid, "Ticket created")

def update_ticket(tid, status, agent):
    con = sqlite3.connect(DB)
    c = con.cursor()
    c.execute(
        "UPDATE tickets SET status=?, agent=? WHERE id=?",
        (status, agent, tid)
    )
    con.commit()
    con.close()
    log_activity(tid, f"Updated to {status}, Agent: {agent}")

def fetch_tickets():
    con = sqlite3.connect(DB)
    if SESSION["role"] == "admin":
        df = pd.read_sql("SELECT * FROM tickets ORDER BY created_at DESC", con)
    elif SESSION["user"]:
        df = pd.read_sql(
            "SELECT * FROM tickets WHERE username=? ORDER BY created_at DESC",
            con,
            params=(SESSION["user"],)
        )
    else:
        df = pd.DataFrame()
    con.close()
    return df

# =========================================================
# LOAD MODELS (UNCHANGED)
# =========================================================
cat_bert = BertForSequenceClassification.from_pretrained("models/category/bert").to(DEVICE)
cat_bert_tok = BertTokenizer.from_pretrained("models/category/bert")

cat_distil = DistilBertForSequenceClassification.from_pretrained("models/category/distilbert").to(DEVICE)
cat_distil_tok = DistilBertTokenizer.from_pretrained("models/category/distilbert")

pri_bert = BertForSequenceClassification.from_pretrained("models/priority/bert").to(DEVICE)
pri_bert_tok = BertTokenizer.from_pretrained("models/priority/bert")

pri_roberta = RobertaForSequenceClassification.from_pretrained("models/priority/roberta").to(DEVICE)
pri_roberta_tok = RobertaTokenizer.from_pretrained("models/priority/roberta")

le_cat = joblib.load("models/category/label_encoder.pkl")
le_pri = joblib.load("models/priority/label_encoder.pkl")

# =========================================================
# NLP VALIDATION
# =========================================================
embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=DEVICE.type)
anchors = embedder.encode(
    ["vpn issue", "email problem", "software crash", "hardware issue", "network problem"],
    normalize_embeddings=True
)

def valid_issue(text):
    emb = embedder.encode([text], normalize_embeddings=True)
    return cosine_similarity(emb, anchors).max() > 0.35

# =========================================================
# PREDICTION
# =========================================================
def _probs(model, tok, text):
    enc = tok(text, return_tensors="pt", truncation=True, padding=True).to(DEVICE)
    with torch.no_grad():
        return torch.softmax(model(**enc).logits, dim=1).cpu().numpy()

def predict_cat(text):
    p = (_probs(cat_bert, cat_bert_tok, text) +
         _probs(cat_distil, cat_distil_tok, text)) / 2
    return le_cat.inverse_transform([np.argmax(p)])[0]

def predict_pri(text):
    p = (_probs(pri_bert, pri_bert_tok, text) +
         _probs(pri_roberta, pri_roberta_tok, text)) / 2
    return le_pri.inverse_transform([np.argmax(p)])[0].capitalize()

# =========================================================
# SLA + ANALYTICS
# =========================================================
def sla(ts):
    hrs = (datetime.utcnow() - pd.to_datetime(ts)).total_seconds() / 3600
    return f"🟢 {hrs:.1f}h" if hrs < 2 else f"🟡 {hrs:.1f}h" if hrs < 6 else f"🔴 {hrs:.1f}h"

def enrich(df):
    if df.empty:
        return df
    df["SLA"] = df["created_at"].apply(sla)
    return df

def kpis():
    df = fetch_tickets()
    return (
        len(df),
        (df["status"] == "Open").sum(),
        (df["priority"] == "High").sum(),
        (df["status"] == "Closed").sum()
    )

# =========================================================
# UI ACTIONS
# =========================================================
def login(u, p):
    if u not in USERS or USERS[u]["password"] != p:
        return "❌ Invalid", gr.update(visible=False), gr.update(visible=False)
    SESSION["user"] = u
    SESSION["role"] = USERS[u]["role"]
    return f"✅ {SESSION['role']} logged in", gr.update(visible=SESSION["role"]=="user"), gr.update(visible=SESSION["role"]=="admin")

def logout():
    SESSION["user"] = None
    SESSION["role"] = None
    return "🔒 Logged out", gr.update(visible=True), gr.update(visible=False), gr.update(visible=False)

def create_ticket(text):
    if not valid_issue(text):
        return "❌ Invalid IT issue", enrich(fetch_tickets())
    insert_ticket(text, predict_cat(text), predict_pri(text))
    return "✅ Ticket created", enrich(fetch_tickets())

def refresh():
    return enrich(fetch_tickets())

def admin_update(tid, status, agent):
    update_ticket(tid, status, agent)
    return refresh()

def export_csv():
    df = fetch_tickets()
    path = "tickets_export.csv"
    df.to_csv(path, index=False)
    return path

# =========================================================
# UI
# =========================================================
with gr.Blocks(theme=gr.themes.Soft(primary_hue="red")) as app:
    gr.Markdown("## 🎬 AI Ticketing System")

    login_view = gr.Column()
    with login_view:
        u = gr.Textbox(label="Username")
        p = gr.Textbox(label="Password", type="password")
        login_btn = gr.Button("Login")
        msg = gr.Markdown()

    user_view = gr.Column(visible=False)
    with user_view:
        gr.Markdown("### 👤 User Dashboard")
        issue = gr.Textbox(lines=4)
        create_btn = gr.Button("Create Ticket")
        user_table = gr.Dataframe()
        logout_btn = gr.Button("Logout")

        create_btn.click(create_ticket, issue, [msg, user_table])
        logout_btn.click(logout, None, [msg, login_view, user_view, user_view])

    admin_view = gr.Column(visible=False)
    with admin_view:
        gr.Markdown("### 🛠 Admin Dashboard")
        k1, k2, k3, k4 = gr.Markdown(), gr.Markdown(), gr.Markdown(), gr.Markdown()
        admin_table = gr.Dataframe()
        tid = gr.Number(label="Ticket ID", precision=0)
        st = gr.Dropdown(["Open", "In Progress", "Resolved", "Closed"])
        ag = gr.Textbox(label="Agent")
        upd = gr.Button("Update")
        csv_btn = gr.Button("Export CSV")
        logout_btn2 = gr.Button("Logout")

        upd.click(admin_update, [tid, st, ag], admin_table)
        csv_btn.click(export_csv, None, gr.File())
        logout_btn2.click(logout, None, [msg, login_view, user_view, admin_view])

    login_btn.click(login, [u, p], [msg, user_view, admin_view])

app.launch(share=True)
