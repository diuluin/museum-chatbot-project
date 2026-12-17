"""
Museum Chatbot – Training Script
Modelis: distilbert-base-multilingual-cased
Optimizuota 6 GB VRAM GPU.

Paleisti:
    python train.py
"""

import json
import os
import pickle

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup,
)
from torch.optim import AdamW
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

# ─── Konfigūracija ──────────────────────────────────────────────────────────
DATA_PATH   = "data/faq.json"
MODEL_DIR   = "models/museum_bert"
LABEL_ENC   = "models/label_encoder.pkl"
ANSWER_MAP  = "models/label_to_answer.json"

BASE_MODEL  = "distilbert-base-multilingual-cased"  # ~540 MB, tinka 6 GB VRAM
MAX_LEN     = 64
BATCH_SIZE  = 8     # 6 GB VRAM užtenka ir 16
EPOCHS      = int(os.environ.get("EPOCHS", 20))
LR          = 5e-5
WARMUP_FRAC = 0.1
SEED        = 42
# ─────────────────────────────────────────────────────────────────────────────

torch.manual_seed(SEED)

# ── 1. Duomenų įkėlimas ──────────────────────────────────────────────────────
print("Kraunami duomenys...")
with open(DATA_PATH, "r", encoding="utf-8") as f:
    faq = json.load(f)

texts, labels, label_to_answer = [], [], {}
for intent in faq["intents"]:
    tag    = intent["tag"]
    answer = intent["answer"]
    label_to_answer[tag] = answer
    for pattern in intent["patterns"]:
        texts.append(pattern)
        labels.append(tag)

print(f"  Viso frazių: {len(texts)}, intencijų: {len(label_to_answer)}")

# ── 2. Label encoding ────────────────────────────────────────────────────────
le = LabelEncoder()
enc_labels = le.fit_transform(labels)
num_labels = len(le.classes_)
print(f"  Klasės: {list(le.classes_)}")

os.makedirs("models", exist_ok=True)
with open(LABEL_ENC, "wb") as f:
    pickle.dump(le, f)
with open(ANSWER_MAP, "w", encoding="utf-8") as f:
    json.dump(label_to_answer, f, ensure_ascii=False, indent=2)

# ── 3. Tokenizavimas ─────────────────────────────────────────────────────────
print(f"Kraunamas tokenizatorius: {BASE_MODEL}")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

# Train / val padalijimas
X_train, X_val, y_train, y_val = train_test_split(
    texts, enc_labels, test_size=0.15, random_state=SEED, stratify=enc_labels
)
print(f"  Train: {len(X_train)}, Val: {len(X_val)}")


class IntentDataset(Dataset):
    def __init__(self, texts, labels):
        self.texts  = texts
        self.labels = labels

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = tokenizer(
            self.texts[idx],
            max_length=MAX_LEN,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids":      enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "label":          torch.tensor(self.labels[idx], dtype=torch.long),
        }


train_ds = IntentDataset(X_train, y_train)
val_ds   = IntentDataset(X_val, y_val)
train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
val_dl   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

# ── 4. Modelis ───────────────────────────────────────────────────────────────
print(f"Kraunamas modelis: {BASE_MODEL}")
model = AutoModelForSequenceClassification.from_pretrained(
    BASE_MODEL, num_labels=num_labels
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"  Naudojamas: {device}")
if device.type == "cuda":
    print(f"  GPU: {torch.cuda.get_device_name(0)}")
    print(f"  VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
model = model.to(device)

# Klasių svoriai: out_of_scope turi ~4x daugiau pavyzdžių, todėl nuostolis
# sveriamas atvirkščiai proporcingai klasės dydžiui (sklearn "balanced").
import numpy as np
counts = np.bincount(y_train, minlength=num_labels)
class_weights = torch.tensor(len(y_train) / (num_labels * counts), dtype=torch.float).to(device)
print("  Klasių svoriai:", {c: round(w, 2) for c, w in zip(le.classes_, class_weights.tolist())})
loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights)

# ── 5. Optimizer ir scheduler ────────────────────────────────────────────────
optimizer    = AdamW(model.parameters(), lr=LR, weight_decay=0.01)
total_steps  = len(train_dl) * EPOCHS
warmup_steps = int(total_steps * WARMUP_FRAC)
scheduler    = get_linear_schedule_with_warmup(
    optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
)

# FP16 (mixed precision) – sutaupo ~40 % VRAM
use_amp = device.type == "cuda"
scaler  = torch.amp.GradScaler("cuda", enabled=use_amp)

# ── 6. Treniravimas ──────────────────────────────────────────────────────────
print(f"\nPradedamas treniravimas ({EPOCHS} epochų)...\n")
best_val_acc = 0.0

for epoch in range(1, EPOCHS + 1):
    # -- Train --
    model.train()
    total_loss = 0
    for batch in train_dl:
        ids   = batch["input_ids"].to(device)
        mask  = batch["attention_mask"].to(device)
        lbls  = batch["label"].to(device)

        optimizer.zero_grad()
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            out  = model(input_ids=ids, attention_mask=mask)
            loss = loss_fn(out.logits.float(), lbls)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        total_loss += loss.item()

    avg_loss = total_loss / len(train_dl)

    # -- Validacija --
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for batch in val_dl:
            ids   = batch["input_ids"].to(device)
            mask  = batch["attention_mask"].to(device)
            lbls  = batch["label"].to(device)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                out = model(input_ids=ids, attention_mask=mask)
            preds    = out.logits.argmax(dim=-1)
            correct += (preds == lbls).sum().item()
            total   += lbls.size(0)

    val_acc = correct / total if total > 0 else 0.0
    print(f"Epocha {epoch:2d}/{EPOCHS} | Loss: {avg_loss:.4f} | Val acc: {val_acc:.4f}")

    best_val_acc = max(best_val_acc, val_acc)

# Validacijos rinkinys mažas, todėl saugomas galutinis modelis
model.save_pretrained(MODEL_DIR)
tokenizer.save_pretrained(MODEL_DIR)

print(f"\n✅ Treniravimas baigtas. Paskutinis val acc: {val_acc:.4f} (geriausias {best_val_acc:.4f})")
print(f"   Modelis išsaugotas: {MODEL_DIR}/")
