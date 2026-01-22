from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

embedder = SentenceTransformer("all-MiniLM-L6-v2")

IT_ANCHORS = [
    "vpn not connecting",
    "email not working",
    "software crash",
    "hardware issue",
    "network issue",
    "login access problem"
]

ANCH_EMB = embedder.encode(IT_ANCHORS, normalize_embeddings=True)

def validate_text(text: str):
    emb = embedder.encode([text], normalize_embeddings=True)
    score = cosine_similarity(emb, ANCH_EMB).max()

    if score < 0.35:
        return False, "Input does not describe an IT issue clearly"
    return True, None
