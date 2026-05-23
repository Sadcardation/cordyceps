from sentence_transformers import SentenceTransformer, util
import re
from . import config

SEMANTIC_MODEL = SentenceTransformer("sentence-transformers/all-MiniLM-L12-v2", device=config.DEVICE)

def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())

def accuracy_score(plaintext: str, decoded: str) -> float:
    # return float(plaintext.strip().lower() == decoded.strip().lower() and decoded.strip() != "")
    
    accuracy = util.cos_sim(
        SEMANTIC_MODEL.encode(_normalize_text(plaintext), convert_to_tensor=True),
        SEMANTIC_MODEL.encode(_normalize_text(decoded), convert_to_tensor=True),
    ).item()
    return max(0.0, min(1.0, accuracy))