import streamlit as st
import os, sys

# ── puslapio konfigūracija ──────────────────────────────────────────────────
st.set_page_config(
    page_title="Muziejaus Pokalbių Robotas",
    page_icon="🏛️",
    layout="centered",
)

# ── CSS stiliai ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* Fono spalva */
.stApp { background-color: #f5f0eb; }

/* Antraštė */
.hero {
    background: linear-gradient(135deg, #2c3e50 0%, #4a6741 100%);
    color: white;
    padding: 1.5rem 2rem;
    border-radius: 12px;
    margin-bottom: 1.2rem;
    text-align: center;
}
.hero h1 { margin: 0; font-size: 1.8rem; }
.hero p  { margin: 0.3rem 0 0; font-size: 0.95rem; opacity: 0.85; }

/* Pokalbių burbulai */
.msg-wrap { display: flex; margin-bottom: 0.6rem; }
.msg-wrap.user  { justify-content: flex-end; }
.msg-wrap.bot   { justify-content: flex-start; }

.bubble {
    max-width: 75%;
    padding: 0.65rem 1rem;
    border-radius: 16px;
    font-size: 0.95rem;
    line-height: 1.45;
    word-wrap: break-word;
}
.bubble.user {
    background: #2c3e50;
    color: white;
    border-bottom-right-radius: 4px;
}
.bubble.bot {
    background: white;
    color: #222;
    border: 1px solid #ddd;
    border-bottom-left-radius: 4px;
}
.avatar {
    font-size: 1.3rem;
    margin: 0 0.4rem;
    align-self: flex-end;
}

/* Pavyzdinių klausimų mygtukai */
.stButton > button {
    background: white;
    border: 1px solid #c5b9a8;
    border-radius: 20px;
    color: #333;
    font-size: 0.82rem;
    padding: 0.3rem 0.8rem;
    transition: all 0.15s;
}
.stButton > button:hover {
    background: #2c3e50;
    color: white;
    border-color: #2c3e50;
}

/* Įvesties laukas */
.stTextInput input {
    border-radius: 24px !important;
    border: 1px solid #c5b9a8 !important;
    padding: 0.6rem 1rem !important;
}

/* Pašalinti streamlit logotipą */
#MainMenu, footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# ── modelio įkėlimas ────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load():
    try:
        from chatbot import load_model, predict, BASE_INFO, UNKNOWN_MSG
        m, t, le, l2a = load_model()
        return m, t, le, l2a, predict, BASE_INFO, UNKNOWN_MSG, None
    except Exception as e:
        return None, None, None, None, None, None, None, str(e)

with st.spinner("🔄 Modelis kraunamas..."):
    model, tokenizer, le, l2a, predict_fn, BASE_INFO, UNKNOWN_MSG, err = load()

# ── antraštė ────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
  <h1>🏛️ Muziejaus Pokalbių Robotas</h1>
  <p>Klauskite apie darbo laiką, bilietų kainas, ekskursijas ir fotografavimą</p>
</div>
""", unsafe_allow_html=True)

if err:
    st.error(f"⚠️ Modelis nerastas. Pirmiausia paleiskite **train.py**.\n\n`{err}`")
    st.stop()

# ── sesijos būsena ───────────────────────────────────────────────────────────
if "history" not in st.session_state:
    st.session_state.history = [
        ("bot", "Labas! Esu muziejaus pagalbininkas. Kuo galiu padėti? 😊")
    ]
if "pending_q" not in st.session_state:
    st.session_state.pending_q = ""

# ── pavyzdiniai klausimai ────────────────────────────────────────────────────
EXAMPLES = [
    "Kada dirba muziejus?",
    "Kiek kainuoja bilietas?",
    "Ar galima fotografuoti?",
    "Kaip organizuoti ekskursiją?",
    "Kur yra muziejus?",
]

st.markdown("**Greiti klausimai:**")
cols = st.columns(len(EXAMPLES))
for col, q in zip(cols, EXAMPLES):
    if col.button(q, key=f"ex_{q}"):
        st.session_state.pending_q = q

# ── pokalbio istorija ────────────────────────────────────────────────────────
chat_html = ""
for role, text in st.session_state.history:
    if role == "user":
        chat_html += f"""
        <div class="msg-wrap user">
          <div class="bubble user">{text}</div>
          <span class="avatar">🧑</span>
        </div>"""
    else:
        chat_html += f"""
        <div class="msg-wrap bot">
          <span class="avatar">🏛️</span>
          <div class="bubble bot">{text}</div>
        </div>"""

st.markdown(chat_html, unsafe_allow_html=True)
st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)

# ── įvesties eilutė ─────────────────────────────────────────────────────────
c1, c2 = st.columns([6, 1])
user_input = c1.text_input(
    "Klausimas",
    value=st.session_state.pending_q,
    placeholder="Rašykite klausimą čia...",
    label_visibility="collapsed",
    key="chat_input",
)
send = c2.button("➤", use_container_width=True)

# ── atsakymo generavimas ─────────────────────────────────────────────────────
query = user_input.strip()
if (send or st.session_state.pending_q) and query:
    st.session_state.pending_q = ""
    st.session_state.history.append(("user", query))

    intent, conf, answer = predict_fn(query, model, tokenizer, le, l2a, BASE_INFO, UNKNOWN_MSG)
    bot_reply = answer
    if intent and intent != "out_of_scope":
        bot_reply = f"{answer}\n\n_(patikimumas: {conf:.0%})_"

    st.session_state.history.append(("bot", bot_reply))
    st.rerun()

# ── valdymo mygtukai ─────────────────────────────────────────────────────────
st.markdown("---")
cc1, cc2 = st.columns([1, 1])
if cc1.button("🗑️ Išvalyti pokalbį", use_container_width=True):
    st.session_state.history = [
        ("bot", "Pokalbis išvalytas. Kuo galiu padėti? 😊")
    ]
    st.rerun()

cc2.markdown(
    "<div style='text-align:right;color:#999;font-size:0.78rem;padding-top:0.5rem'>"
    "Muziejaus FAQ · BERT · DIEF-24</div>",
    unsafe_allow_html=True
)
