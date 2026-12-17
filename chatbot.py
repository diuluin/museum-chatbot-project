"""
Museum Chatbot – Konsolinė sąsaja (inference)
Paleidžiama po train.py:
    python chatbot.py
"""

import json
import pickle
import sys

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# ─── Konfigūracija ────────────────────────────────────────────────────────────
MODEL_DIR   = "models/museum_bert"
LABEL_ENC   = "models/label_encoder.pkl"
ANSWER_MAP  = "models/label_to_answer.json"
MAX_LEN     = 64
THRESHOLD   = 0.50   # žemiau – "nežinomas klausimas"
BASE_INFO   = "train.py + distilbert-base-multilingual-cased (fine-tuned), duomenys data/faq.json v2 (išplėstas out_of_scope)"
# ─────────────────────────────────────────────────────────────────────────────

UNKNOWN_MSG = (
    "Atsiprašau, į šį klausimą negaliu atsakyti. "
    "Prašau kreiptis į muziejaus administraciją."
)


def load_model():
    """Įkrauna modelį, tokenizatorių ir papildomus artefaktus."""
    print("Kraunamas modelis...", end=" ", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model     = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
    model.eval()

    with open(LABEL_ENC, "rb") as f:
        le = pickle.load(f)
    with open(ANSWER_MAP, "r", encoding="utf-8") as f:
        label_to_answer = json.load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model  = model.to(device)
    print(f"OK  [{device}]")
    return tokenizer, model, le, label_to_answer, device


def predict(text, tokenizer, model, le, label_to_answer, device):
    """Grąžina (atsakymas, intencija, tikimybė)."""
    enc = tokenizer(
        text,
        max_length=MAX_LEN,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )
    ids  = enc["input_ids"].to(device)
    mask = enc["attention_mask"].to(device)

    with torch.no_grad():
        logits = model(input_ids=ids, attention_mask=mask).logits
        probs  = F.softmax(logits, dim=-1)
        conf, idx = torch.max(probs, dim=-1)

    conf  = conf.item()
    label = le.inverse_transform([idx.item()])[0]

    if conf < THRESHOLD or label == "out_of_scope":
        return UNKNOWN_MSG, label, conf

    return label_to_answer[label], label, conf


def main():
    tokenizer, model, le, label_to_answer, device = load_model()

    print("\n🏛️  Muziejaus chatbot")
    print("   Rašykite klausimą (arba 'exit' išeiti)\n")
    print("-" * 55)

    while True:
        try:
            user_input = input("Jūs: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nAtsijungiama...")
            break

        if not user_input:
            continue
        if user_input.lower() in ("exit", "quit", "išeiti", "q"):
            print("Iki pasimatymo! 👋")
            break

        answer, intent, conf = predict(
            user_input, tokenizer, model, le, label_to_answer, device
        )
        print(f"Bot:  {answer}")
        print(f"      [intencija={intent}, tikimybė={conf:.2f}]")
        print()


if __name__ == "__main__":
    main()
