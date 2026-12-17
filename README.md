# 🏛️ Muziejaus FAQ chatbot – Transformer (BERT) intencijų klasifikavimas

Autorius: Džiugas Luščinskas, DIEF-24
Variantas: **Museum Chatbot – Transformer (BERT) for intent classification**

## Kaip veikia

```
Vartotojo klausimas → BERT tokenizatorius → apmokytas DistilBERT klasifikatorius
→ intencija + tikimybė → (tikimybė ≥ 0.50 ir ne out_of_scope) → FAQ atsakymas
                       → (kitaip) → „Atsiprašau, į šį klausimą negaliu atsakyti“
```

- Bazinis modelis: `distilbert-base-multilingual-cased` (parengtas HuggingFace modelis, palaiko lietuvių kalbą). Didelis modelis iš naujo nemokomas – tik **fine-tuning** klasifikavimo galvutei ir sluoksniams su mūsų duomenimis.
- 6 intencijos: `opening_hours`, `ticket_price`, `guided_tour`, `photography`, `location`, `out_of_scope`.
- Mokymo formuluotės (`data/faq.json`): 27–28 kiekvienai muziejaus intencijai ir 126 `out_of_scope` (maistas, orai, sportas, kelionės, bendrosios žinios, menas, gyvūnai, technologijos, asmeniniai klausimai, parduotuvės ir kt.). 15 % atidedama validacijai.
- Klasių disbalansas kompensuojamas svoriais nuostolio funkcijoje (`CrossEntropyLoss(weight=...)`, „balanced“).
- `leak_check.py` patikrina, kad mokymo frazės nesutaptų su benchmark klausimais.
- Testui naudojami **nematyti** 20 klausimų (`data/benchmark.json`): 5 tiesioginiai, 5 perfrazuoti, 5 su klaidomis, 5 neatsakomi.

## Duomenų šaltinis

Išgalvota mokomoji muziejaus žinių bazė (sukurta šiam darbui). Tai nėra tikro muziejaus taisyklės. Asmens duomenų nėra.

| Intencija | Atsakymas |
|---|---|
| opening_hours | II–VII 10:00–18:00, pirmadienį nedirba |
| ticket_price | 7 € / 4 € studentams ir pensininkams / vaikams iki 7 m. nemokamai |
| guided_tour | Savaitgaliais 12:00 ir 15:00, registracija iš anksto |
| photography | Leidžiama asmeniniams tikslams, be blykstės ir trikojo |
| location | Vilniaus g. 1, Vilnius, stotelė „Muziejus“ |

## Paleidimas

Reikia Python 3.10+ ir (rekomenduojama) NVIDIA GPU. Užtenka 6 GB VRAM (fp16, batch 8). Veikia ir be GPU, tik lėčiau.

### Greitai – vienu failu
- Windows: dukart spustelėti `run.bat`
- Linux: `bash run.sh`

Skriptas sukuria `venv`, įdiegia bibliotekas, apmoko modelį, paleidžia benchmarką ir atidaro konsolinį chatbot.

### Rankiniu būdu
```bash
python -m venv venv
venv\Scripts\activate              # Linux: source venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt

python leak_check.py   # (nebūtina) nutekėjimo patikra
python train.py        # mokymas (~1–2 min. GPU), modelis -> models/museum_bert/
python evaluate.py     # 20 klausimų testas -> FAQ_Benchmark_LT_rezultatai.xlsx
python chatbot.py      # konsolinis chatbot
streamlit run app.py   # web sąsaja (http://localhost:8501)
```

Jei pritrūksta VRAM – `train.py` sumažinkite `BATCH_SIZE` iki 4.

## Pavyzdžiai demonstracijai

```
Jūs: Kada dirba muziejus?
Bot: Muziejus dirba antradieniais–sekmadieniais 10:00–18:00. Pirmadienis – poilsio diena.

Jūs: Esu studentas, kiek man teks sumokėti už įėjimą?
Bot: Suaugusiesiems bilietas kainuoja 7 €, studentams ir pensininkams – 4 €, ...

Jūs: ar galima fotografuot muziejui
Bot: Muziejuje fotografuoti leidžiama asmeninio naudojimo tikslais. Blykstė ir trikojis draudžiami.

Jūs: Kada vyksta ekskursijos su gidu?
Bot: Ekskursijos su gidu vyksta kiekvieną savaitgalį 12:00 ir 15:00 val. ...

Jūs: Koks muziejaus adresas?
Bot: Muziejus įsikūręs Vilniaus g. 1, Vilnius. ...

Jūs: Kas nutapė Moną Lizą?
Bot: Atsiprašau, į šį klausimą negaliu atsakyti. ...
```

## Failai

| Failas | Paskirtis |
|---|---|
| `data/faq.json` | FAQ: intencijos, mokymo formuluotės, atsakymai |
| `data/benchmark.json` | 20 nematytų testo klausimų su laukiamais atsakymais |
| `train.py` | BERT fine-tuning |
| `evaluate.py` | Benchmarkas, pildo XLSX |
| `chatbot.py` | Konsolinė sąsaja |
| `app.py` | Streamlit web sąsaja |
| `FAQ_Benchmark_LT.xlsx` | Tuščias benchmarko šablonas (evaluate.py sukuria užpildytą kopiją) |

## Rezultatai (20 epochų, `python evaluate.py`)

| Grupė | Balas |
|---|---|
| Tiesioginiai | 5/5 |
| Perfrazuoti | 2/5 |
| Su klaidomis | 4/5 |
| Neatsakomi | 4/5 |
| **Iš viso** | **15/20** |

Pirmoji versija (23 `out_of_scope` frazės, be klasių svorių) surinko 12/20 (neatsakomi – 1/5).

## Klaidų analizė ir patobulinimai

| ID | Klausimas | Laukta | Gauta |
|---|---|---|---|
| P1 | Ar pirmadienį galėsiu užsukti pažiūrėti parodos? | opening_hours | out_of_scope |
| P3 | Norėčiau, kad kas nors aprodytų ekspoziciją ir papasakotų… | guided_tour | opening_hours |
| P4 | Ar mano telefonu galiu nufotkinti paveikslus? | photography | out_of_scope |
| K1 | kada dirbia muzejus | opening_hours | out_of_scope |
| N3 | Ar galiu į muziejų ateiti su šunimi? | out_of_scope | opening_hours |

- Išplėtus `out_of_scope` pavyzdžius, modelis daug geriau atpažįsta ne temos klausimus (1/5 → 4/5), tačiau dabar dalį neįprastai suformuluotų muziejaus klausimų (P1, P4) ir stipriai iškraipytą K1 laiko „ne tema“ – tai atsakomybės ir aprėpties kompromisas.
- K1: „Kada dirba …“ struktūra mokymo duomenyse yra ir prie `out_of_scope` (pvz., „Kada dirba paštas?“), o iškraipytas žodis „muzejus“ neleidžia modeliui atpažinti muziejaus.
- N3: klausimas apie apsilankymą konkrečiu metu/su kuo nors panašus į darbo laiko klausimus („ateiti“, „į muziejų“).
- P3: ilgas, netiesioginis sakinys be žodžių „gidas“ ar „ekskursija“.

Ką keisčiau:
1. Daugiau perfrazuotų ir šnekamosios kalbos pavyzdžių kiekvienai intencijai (pvz., „nufotkinti“, „užsukti“).
2. Augmentacija klaidomis (be diakritikų, praleistos/sukeistos raidės), kad iškraipyti žodžiai būtų atpažįstami.
3. „Kietų“ `out_of_scope` pavyzdžių apie muziejų (paslaugos, kurių FAQ nėra), slenksčio derinimas pagal validaciją.
4. Didesnis lietuvių kalbai tinkamas modelis (pvz., `xlm-roberta-base`).
