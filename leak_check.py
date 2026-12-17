"""Tikrina, ar mokymo frazės nesutampa / nėra beveik tapačios benchmark klausimams."""
import json, difflib, re, unicodedata
def norm(s):
    s = unicodedata.normalize("NFKD", s.lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"[^\w ]", "", s).strip()
faq = json.load(open("data/faq.json", encoding="utf-8"))
bench = json.load(open("data/benchmark.json", encoding="utf-8"))
train = [(it["tag"], p) for it in faq["intents"] for p in it["patterns"]]
bad = 0
for b in bench:
    bq = norm(b["question"])
    scored = sorted(((difflib.SequenceMatcher(None, bq, norm(p)).ratio(), t, p) for t, p in train), reverse=True)
    r, t, p = scored[0]
    flag = "!!" if r >= 0.75 else "ok"
    bad += r >= 0.75
    print(f"{flag} {b['id']} {r:.2f}  '{b['question']}'  ~  '{p}' [{t}]")
dups = len(train) - len({norm(p) for _, p in train})
print(f"\nPavojingų sutapimų (>=0.75): {bad}; pasikartojančių mokymo frazių: {dups}")
