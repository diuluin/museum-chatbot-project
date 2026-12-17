"""
20 klausimų benchmarkas.
Paleidžia apmokytą modelį su data/benchmark.json klausimais (jie NENAUDOJAMI mokymui),
atspausdina rezultatus ir automatiškai užpildo FAQ_Benchmark_LT.xlsx lapą „Bandymas“
(stulpeliai C–G) bei „Rezultatai“ (tema, modelis, data).

Paleisti po train.py:
    python evaluate.py
"""

import json
import os
import shutil
from datetime import datetime

from chatbot import load_model, predict, BASE_INFO

BENCH_PATH = "data/benchmark.json"
XLSX_IN    = "FAQ_Benchmark_LT.xlsx"
XLSX_OUT   = "FAQ_Benchmark_LT_rezultatai.xlsx"


def main():
    tokenizer, model, le, label_to_answer, device = load_model()
    with open(BENCH_PATH, "r", encoding="utf-8") as f:
        bench = json.load(f)

    # Patikrinimas, kad testo klausimai nebuvo mokymo duomenyse
    with open("data/faq.json", "r", encoding="utf-8") as f:
        train_set = {p.lower().strip() for i in json.load(f)["intents"] for p in i["patterns"]}
    leaked = [b["id"] for b in bench if b["question"].lower().strip() in train_set]
    if leaked:
        print(f"⚠️  Šie testo klausimai yra mokymo duomenyse: {leaked}")

    results, score = [], 0
    print(f"\n{'ID':<4} {'Laukta':<15} {'Gauta':<15} {'Tik.':>5}  Balas  Klausimas")
    print("-" * 90)
    for b in bench:
        answer, intent, conf = predict(b["question"], tokenizer, model, le, label_to_answer, device)
        # out_of_scope arba žemas pasitikėjimas => atsisakymas
        got = "out_of_scope" if answer.startswith("Atsiprašau") else intent
        ok = int(got == b["expected_intent"])
        score += ok
        if ok:
            note = "Teisingai atpažinta intencija."
        elif b["expected_intent"] == "out_of_scope":
            note = f"Klaida: neatsakomas klausimas priskirtas „{intent}“ (tik. {conf:.2f}) – modelis spėjo vietoje atsisakymo."
        elif got == "out_of_scope":
            note = f"Klaida: modelis atsisakė atsakyti (intencija {intent}, tik. {conf:.2f} < slenkstis arba out_of_scope)."
        else:
            note = f"Klaida: supainiota su „{intent}“ (tik. {conf:.2f})."
        results.append({**b, "answer": answer, "intent": intent, "conf": conf, "score": ok, "note": note})
        print(f"{b['id']:<4} {b['expected_intent']:<15} {got:<15} {conf:5.2f}  {ok}      {b['question']}")

    print("-" * 90)
    print(f"Iš viso: {score}/{len(bench)}")
    for g in ["Tiesioginiai", "Perfrazuoti", "Su klaidomis", "Neatsakomi"]:
        s = sum(r["score"] for r in results if r["group"] == g)
        print(f"  {g:<14} {s}/5")

    with open("benchmark_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print("\nRezultatai išsaugoti: benchmark_results.json")

    # ── XLSX pildymas ──
    if not os.path.exists(XLSX_IN):
        print(f"({XLSX_IN} nerastas – XLSX nepildomas)")
        return
    try:
        import openpyxl
    except ImportError:
        print("openpyxl neįdiegtas – XLSX nepildomas")
        return

    shutil.copy(XLSX_IN, XLSX_OUT)
    wb = openpyxl.load_workbook(XLSX_OUT)
    ws = wb["Bandymas"]
    row_by_id = {ws.cell(r, 1).value: r for r in range(6, 26)}
    for r in results:
        row = row_by_id[r["id"]]
        ws.cell(row, 3, r["question"])
        ws.cell(row, 4, r["expected_answer"])
        ws.cell(row, 5, r["answer"])
        ws.cell(row, 6, r["score"])
        ws.cell(row, 7, r["note"] + " Šaltinis: išgalvota mokomoji muziejaus žinių bazė (data/faq.json).")

    ws2 = wb["Rezultatai"]
    ws2["B12"] = "Museum Chatbot – Transformer (BERT) intencijų klasifikavimas"
    ws2["B13"] = BASE_INFO
    ws2["B14"] = f"{datetime.now():%Y-%m-%d %H:%M}; slenkstis 0.50; generavimas nenaudojamas (klasifikatorius)"
    wb.save(XLSX_OUT)
    print(f"XLSX užpildytas: {XLSX_OUT}")


if __name__ == "__main__":
    main()
