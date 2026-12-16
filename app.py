import streamlit as st
import torch
from transformers import M2M100ForConditionalGeneration, M2M100Tokenizer

# ---------------------------------------------------------
# Page setup
# ---------------------------------------------------------
st.set_page_config(
    page_title="Lingua | English to Tamil",
    page_icon="🌐",
    layout="wide",
    initial_sidebar_state="collapsed",
)

MODEL_NAME = "facebook/m2m100_418M"

# ---------------------------------------------------------
# Styling
# ---------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Noto+Sans+Tamil:wght@400;500;600;700&display=swap');

    :root {
        --ink: #f5f4ff;
        --muted: #a7a6c4;
        --panel: rgba(255,255,255,.075);
        --line: rgba(255,255,255,.13);
        --purple: #9b8cff;
        --cyan: #6ee7df;
    }
    .stApp {
        background:
          radial-gradient(ellipse at 12% 0%, rgba(111,80,220,.30), transparent 34%),
          radial-gradient(ellipse at 92% 20%, rgba(34,184,190,.16), transparent 30%),
          linear-gradient(145deg, #101126 0%, #17172f 52%, #111d2c 100%);
        color: var(--ink);
        font-family: 'DM Sans', sans-serif;
    }
    .block-container {max-width: 1180px; padding-top: 2rem; padding-bottom: 3rem;}
    header[data-testid="stHeader"] {background: transparent;}
    h1,h2,h3,p, label {font-family:'DM Sans',sans-serif;}
    .brand-row {display:flex; align-items:center; gap:12px; margin-bottom:26px;}
    .brand-mark {
        width:44px;height:44px;border-radius:15px;display:flex;align-items:center;
        justify-content:center;font-size:22px;
        background:linear-gradient(135deg,#9b8cff,#5ee6d8);
        box-shadow:0 8px 30px rgba(126,108,255,.25);
    }
    .brand-name {font-size:20px;font-weight:800;letter-spacing:-.6px;color:#fff;}
    .brand-sub {font-size:11px;color:#aaa9c8;letter-spacing:2px;text-transform:uppercase;}
    .hero {text-align:center; padding:25px 0 27px;}
    .eyebrow {
        display:inline-block;padding:7px 13px;border:1px solid rgba(155,140,255,.35);
        border-radius:99px;color:#c7bdff;background:rgba(155,140,255,.10);
        font-size:11px;font-weight:700;letter-spacing:1.6px;text-transform:uppercase;
    }
    .hero h1 {font-size:clamp(34px,5vw,56px);line-height:1.08;letter-spacing:-2px;
        color:#fff;margin:18px 0 12px;font-weight:800;}
    .hero h1 span {background:linear-gradient(90deg,#b9aaff,#70e8df);
        -webkit-background-clip:text;background-clip:text;color:transparent;}
    .hero p {color:#aaa9c8;font-size:15px;max-width:600px;margin:0 auto;}
    .glass-card {
        background:linear-gradient(145deg,rgba(255,255,255,.095),rgba(255,255,255,.045));
        border:1px solid var(--line);border-radius:22px;padding:20px;
        box-shadow:0 18px 55px rgba(0,0,0,.18);min-height:310px;
    }
    .panel-head {display:flex;align-items:center;justify-content:space-between;margin-bottom:14px;}
    .lang-label {font-size:12px;text-transform:uppercase;letter-spacing:1.5px;
        color:#aaa9c8;font-weight:700;}
    .lang-pill {padding:7px 11px;border-radius:9px;background:rgba(155,140,255,.15);
        color:#d3ccff;font-size:12px;font-weight:700;border:1px solid rgba(155,140,255,.22);}
    .output-box {
        min-height:190px;padding:18px;border-radius:15px;
        background:rgba(7,10,25,.34);border:1px solid rgba(255,255,255,.07);
        color:#f8f7ff;font-size:19px;line-height:1.8;
        font-family:'Noto Sans Tamil','DM Sans',sans-serif;white-space:pre-wrap;
        overflow-wrap:anywhere;
    }
    .placeholder {color:#777895;font-size:15px;font-family:'DM Sans',sans-serif;}
    .tiny-note {color:#8586a6;font-size:11px;margin-top:12px;}
    .section-title {font-size:13px;font-weight:700;color:#d9d7f1;margin:22px 0 10px;}
    .stTextArea textarea {
        background:rgba(7,10,25,.34)!important;color:#fff!important;
        border:1px solid rgba(255,255,255,.10)!important;border-radius:15px!important;
        font-size:17px!important;line-height:1.7!important;
        font-family:'DM Sans',sans-serif!important;
    }
    .stTextArea textarea:focus {border-color:#9b8cff!important;box-shadow:0 0 0 1px #9b8cff!important;}
    .stButton>button {
        border-radius:12px;border:1px solid rgba(255,255,255,.15);
        background:rgba(255,255,255,.08);color:#eeeaff;font-weight:700;
        min-height:43px;transition:all .2s ease;
    }
    .stButton>button:hover {border-color:#9b8cff;color:#fff;background:rgba(155,140,255,.16);}
    div[data-testid="stButton"] button[kind="primary"] {
        background:linear-gradient(100deg,#8c78f4,#5bcfc9)!important;
        color:#101126!important;border:0!important;font-weight:800!important;
        box-shadow:0 8px 25px rgba(116,126,240,.23);
    }
    div[data-testid="stButton"] button[kind="primary"]:hover {filter:brightness(1.08);}
    .feature {
        background:rgba(255,255,255,.045);border:1px solid rgba(255,255,255,.08);
        border-radius:15px;padding:15px;height:100%;
    }
    .feature-icon {font-size:20px;margin-bottom:7px;}
    .feature-title {font-weight:700;color:#eeeaff;font-size:13px;}
    .feature-desc {font-size:11px;color:#9292b0;margin-top:4px;line-height:1.5;}
    .history-item {
        background:rgba(255,255,255,.045);border:1px solid rgba(255,255,255,.08);
        border-radius:12px;padding:12px 14px;margin-bottom:8px;
    }
    .history-en {color:#c8c6dc;font-size:12px;margin-bottom:5px;}
    .history-ta {color:#fff;font-family:'Noto Sans Tamil',sans-serif;font-size:14px;}
    .footer {text-align:center;color:#777895;font-size:11px;margin-top:35px;}
    hr {border-color:rgba(255,255,255,.09)!important;}
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------
# Model loading
# ---------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_translation_model():
    tokenizer = M2M100Tokenizer.from_pretrained(MODEL_NAME)
    model = M2M100ForConditionalGeneration.from_pretrained(MODEL_NAME)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()
    return tokenizer, model, device


def translate_text(text: str, tokenizer, model, device: str) -> str:
    tokenizer.src_lang = "en"
    encoded = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
    encoded = {key: value.to(device) for key, value in encoded.items()}
    with torch.inference_mode():
        generated = model.generate(
            **encoded,
            forced_bos_token_id=tokenizer.get_lang_id("ta"),
            max_new_tokens=256,
            num_beams=4,
            early_stopping=True,
        )
    return tokenizer.batch_decode(generated, skip_special_tokens=True)[0]


# ---------------------------------------------------------
# Header
# ---------------------------------------------------------
st.markdown(
    """
    <div class="brand-row">
      <div class="brand-mark">文</div>
      <div>
        <div class="brand-name">lingua<span style="color:#8fdbd6">.</span></div>
        <div class="brand-sub">language, without limits</div>
      </div>
    </div>
    <div class="hero">
      <div class="eyebrow">✦ English → தமிழ்</div>
      <h1>Every word finds<br><span>its way home.</span></h1>
      <p>Translate your English thoughts into natural Tamil. Simple, clear and ready to share.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Session state
if "history" not in st.session_state:
    st.session_state.history = []
if "translation" not in st.session_state:
    st.session_state.translation = ""
if "last_input" not in st.session_state:
    st.session_state.last_input = ""

# Example prompts
st.markdown('<div class="section-title">TRY A SAMPLE</div>', unsafe_allow_html=True)
examples = [
    "Good morning! How are you today?",
    "Learning never stops, and every day is a new opportunity.",
    "Where there is a will, there is a way.",
]
sample_cols = st.columns(3)
for i, sample in enumerate(examples):
    with sample_cols[i]:
        if st.button(["☀️  Everyday greeting", "📚  Inspiration", "🌱  A proverb"][i], key=f"sample_{i}", use_container_width=True):
            st.session_state.english_input = sample

# Main translator panels
left, right = st.columns([1, 1], gap="large")

with left:
    with st.container(border=True):
        st.markdown(
            '<div class="panel-head"><span class="lang-label">SOURCE LANGUAGE</span><span class="lang-pill">🇬🇧 English</span></div>',
            unsafe_allow_html=True,
        )
        source_text = st.text_area(
        "Enter English text",
        key="english_input",
        height=190,
        placeholder="Type or paste your English text here...",
        label_visibility="collapsed",
            max_chars=5000,
        )
        st.markdown(
            f'<div class="tiny-note">{len(source_text)} / 5,000 characters</div>',
            unsafe_allow_html=True,
        )

with right:
    with st.container(border=True):
        st.markdown(
            '<div class="panel-head"><span class="lang-label">TRANSLATION</span><span class="lang-pill">🇮🇳 தமிழ்</span></div>',
            unsafe_allow_html=True,
        )
        if st.session_state.translation:
            st.markdown(
                f'<div class="output-box">{st.session_state.translation.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")}</div>',
                unsafe_allow_html=True,
            )
            st.markdown('<div class="tiny-note">Tamil translation · Select the text to copy</div>', unsafe_allow_html=True)
        else:
            st.markdown(
                '<div class="output-box"><span class="placeholder">உங்கள் தமிழ் மொழிபெயர்ப்பு இங்கே தோன்றும்...<br><br>Your Tamil translation will appear here.</span></div>',
                unsafe_allow_html=True,
            )
            st.markdown('<div class="tiny-note">Your result will appear here</div>', unsafe_allow_html=True)

st.write("")
action_cols = st.columns([1.5, 1, 1, 1.5])
with action_cols[0]:
    translate_clicked = st.button("✦  Translate to Tamil", type="primary", use_container_width=True)
with action_cols[1]:
    if st.button("⧉  Copy result", use_container_width=True, disabled=not bool(st.session_state.translation)):
        st.code(st.session_state.translation, language=None)
        st.info("Use the copy icon on the translation block above.")
with action_cols[2]:
    if st.button("↺  Clear", use_container_width=True):
        st.session_state.translation = ""
        st.session_state.last_input = ""
        st.session_state.english_input = ""
        st.rerun()
with action_cols[3]:
    if st.button("⇩  Clear history", use_container_width=True):
        st.session_state.history = []
        st.rerun()

if translate_clicked:
    clean_text = source_text.strip()
    if not clean_text:
        st.warning("Please enter some English text before translating.")
    else:
        try:
            with st.spinner("Preparing your Tamil translation..."):
                tokenizer, model, device = load_translation_model()
                result = translate_text(clean_text, tokenizer, model, device)
            st.session_state.translation = result
            st.session_state.last_input = clean_text
            st.session_state.history.insert(0, {"source": clean_text, "target": result})
            st.session_state.history = st.session_state.history[:10]
            st.rerun()
        except Exception as exc:
            st.error("The translator could not start. Check your internet connection and installed packages, then try again.")
            with st.expander("Technical details"):
                st.exception(exc)

# Features
st.markdown('<div class="section-title">MADE FOR EVERYDAY COMMUNICATION</div>', unsafe_allow_html=True)
f1, f2, f3, f4 = st.columns(4)
features = [
    ("⚡", "Quick translation", "Translate sentences and paragraphs in a few clicks."),
    ("🌏", "Two languages", "English input with Tamil output."),
    ("📋", "Easy to copy", "Select and copy the translated text."),
    ("🕘", "Recent history", "Revisit your latest translations in this session."),
]
for col, (icon, title, desc) in zip([f1, f2, f3, f4], features):
    with col:
        st.markdown(
            f'<div class="feature"><div class="feature-icon">{icon}</div><div class="feature-title">{title}</div><div class="feature-desc">{desc}</div></div>',
            unsafe_allow_html=True,
        )

if st.session_state.history:
    st.markdown('<div class="section-title">RECENT TRANSLATIONS</div>', unsafe_allow_html=True)
    for item in st.session_state.history:
        src = item["source"].replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        tgt = item["target"].replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        st.markdown(
            f'<div class="history-item"><div class="history-en">EN · {src}</div><div class="history-ta">TA · {tgt}</div></div>',
            unsafe_allow_html=True,
        )

st.markdown(
    '<div class="footer">LINGUA · ENGLISH TO TAMIL TRANSLATOR · Powered by Meta M2M100</div>',
    unsafe_allow_html=True,
)
