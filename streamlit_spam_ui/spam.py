import pandas as pd
import streamlit as st
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report
import streamlit.components.v1 as components

possible_paths = [
    Path(r"D:\XyLuxop\CSE\Samsung Project\streamlit_spam_ui\header.png"),
    Path(r"C:\Users\ASUS\OneDrive\Desktop\Project\header.png"),
    Path("/mnt/data/Screenshot 2025-11-22 175433.png")
]
selected = None
for p in possible_paths:
    if p.exists():
        selected = p
        break
if selected:
    HEADER_BG_URL = selected.as_uri()
else:
    HEADER_BG_URL = "file:///mnt/data/Screenshot 2025-11-22 175433.png"

DATA_PATH = Path("/mnt/data/spam_cleaned.csv")

st.set_page_config(page_title="Spam Detector +", layout="wide", page_icon="📨")

if "theme" not in st.session_state:
    st.session_state.theme = "dark"

with st.sidebar:
    st.header("Options")
    st.session_state.theme = st.selectbox("Theme", options=["dark", "light"], index=0)
    uploaded = st.file_uploader("Upload CSV (Category,Message) — optional", type=["csv"])
    st.markdown("---")
    st.caption("CSV should have two columns: Category, Message. Default uses spam_cleaned.csv")

if st.session_state.theme == "light":
    css = {
        "bg": "#f7fafc",
        "card": "rgba(255,255,255,0.95)",
        "text": "#0b1220",
        "muted": "rgba(18,24,32,0.6)",
        "glass": "rgba(255,255,255,0.9)"
    }
else:
    css = {
        "bg": "#071028",
        "card": "rgba(255,255,255,0.03)",
        "text": "#e6eef8",
        "muted": "rgba(230,238,248,0.65)",
        "glass": "rgba(255,255,255,0.02)"
    }

st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');
    :root {{
      --bg: {css['bg']};
      --card: {css['card']};
      --text: {css['text']};
      --muted: {css['muted']};
      --glass: {css['glass']};
      --accent1: #7c3aed;
      --accent2: #06b6d4;
    }}
    html, body, [class*="css"] {{
      background: var(--bg);
      color: var(--text);
      font-family: Inter, sans-serif;
    }}
    .app-header {{
      border-radius: 12px;
      padding: 22px;
      margin-bottom: 16px;
      background-image: url("{HEADER_BG_URL}");
      background-size: cover;
      background-position: center;
      position: relative;
      overflow: hidden;
      box-shadow: 0 10px 35px rgba(2,6,23,0.55);
      transition: transform .18s ease, box-shadow .18s ease;
    }}
    .app-header::after {{
      content: "";
      position: absolute;
      inset: 0;
      background: linear-gradient(120deg, rgba(124,58,237,0.14), rgba(6,182,212,0.10));
      mix-blend-mode: screen;
      animation: slideGradient 10s linear infinite;
    }}
    @keyframes slideGradient {{
      0% {{ transform: translateX(-8%); }}
      50% {{ transform: translateX(8%); }}
      100% {{ transform: translateX(-8%); }}
    }}
    .app-title {{ display:flex; gap:14px; align-items:center; position:relative; z-index:2; }}
    .app-title h1 {{ margin:0; font-size:30px; transition: transform .18s cubic-bezier(.2,.9,.3,1), text-shadow .18s; will-change: transform; }}
    .app-header:hover {{ transform: translateY(-2px); box-shadow: 0 18px 60px rgba(2,6,23,0.6); }}
    .app-title:hover h1,
    .app-header:hover .app-title h1 {{
      transform: scale(1.06) translateY(-4px);
      text-shadow: 0 10px 30px rgba(7,20,40,0.25);
    }}
    .envelope {{ width:68px; height:68px; animation: float 4.6s ease-in-out infinite; }}
    @keyframes float {{ 0% {{ transform: translateY(0) rotate(-2deg)}} 50% {{ transform: translateY(-6px) rotate(2deg)}} 100% {{ transform: translateY(0) rotate(-2deg)}} }}
    .card {{
      background: var(--glass);
      border-radius: 12px;
      padding: 14px;
      box-shadow: 0 6px 18px rgba(2,6,23,0.45);
    }}
    .result-badge {{
      padding: 8px 12px;
      border-radius: 999px;
      font-weight:700;
      background: linear-gradient(90deg,var(--accent1),var(--accent2));
      color: white;
      display:inline-block;
      box-shadow: 0 10px 30px rgba(124,58,237,0.14);
    }}
    .muted {{ color: var(--muted); font-size:13px; }}
    .stTextArea>div>textarea {{ padding:12px; border-radius: 10px; min-height:120px; }}
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    f"""
    <div class="app-header card">
      <div class="app-title">
        <div class="envelope">
          <svg viewBox="0 0 64 64" width="68" height="68" xmlns="http://www.w3.org/2000/svg">
            <defs>
              <linearGradient id="g" x1="0" x2="1" y1="0" y2="1">
                <stop offset="0" stop-color="#7c3aed"/>
                <stop offset="1" stop-color="#06b6d4"/>
              </linearGradient>
            </defs>
            <rect rx="10" width="64" height="64" fill="url(#g)"></rect>
            <g transform="translate(8,10)" fill="#fff" opacity="0.95">
              <path d="M0 6 L24 6 L12 16 z" fill="#fff" />
            </g>
          </svg>
        </div>
        <div>
          <h1>Spam Detector +</h1>
          <div class="muted">Animated UI · Confetti · Light/Dark toggle · TF-IDF + Naive Bayes</div>
        </div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

def load_df(path: Path):
    if not path.exists():
        return pd.DataFrame(columns=["Message","Category"])
    df = pd.read_csv(path)
    cols = list(df.columns)
    if len(cols) >= 2:
        df = df.rename(columns={cols[0]:"Category", cols[1]:"Message"})
    else:
        return pd.DataFrame(columns=["Message","Category"])
    df = df.dropna(subset=["Message","Category"])
    df["Category"] = df["Category"].astype(str).str.strip().str.lower().replace({"ham":"not spam"})
    df = df[df["Category"].isin(["spam","not spam"])]
    df = df.drop_duplicates().reset_index(drop=True)
    return df[["Message","Category"]]

if uploaded is not None:
    try:
        df = pd.read_csv(uploaded)
        cols = list(df.columns)
        if len(cols) >= 2:
            df = df.rename(columns={cols[0]:"Category", cols[1]:"Message"})[["Message","Category"]]
        else:
            df = pd.DataFrame(columns=["Message","Category"])
    except Exception:
        df = load_df(DATA_PATH)
else:
    df = load_df(DATA_PATH)

@st.cache_resource
def train_safe(df_local):
    if df_local.empty or df_local["Category"].nunique() < 2:
        demo = pd.DataFrame({
            "Message": [
                "Congratulations you have won a prize click here",
                "Are you coming to class today?",
                "Urgent: verify your bank account now",
                "Lets meet for study group tomorrow"
            ],
            "Category": ["spam","not spam","spam","not spam"]
        })
        df_use = demo
    else:
        df_use = df_local.copy()
    X = df_use["Message"].astype(str)
    y = df_use["Category"].astype(str)
    n_samples = len(y)
    n_classes = y.nunique()
    min_fraction_for_one_each = n_classes / max(n_samples, 1)
    test_size = 0.20
    if min_fraction_for_one_each > test_size:
        test_size = min(0.4, min_fraction_for_one_each + 0.02)
    class_counts = y.value_counts()
    stratify_arg = None
    if (class_counts.min() >= 2) and (n_samples >= n_classes * 2):
        stratify_arg = y
    try:
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42, stratify=stratify_arg)
    except Exception:
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42, stratify=None)
    vect = TfidfVectorizer(stop_words="english", max_df=0.95, min_df=1, ngram_range=(1,2))
    X_train_vec = vect.fit_transform(X_train)
    model = MultinomialNB(alpha=0.5)
    model.fit(X_train_vec, y_train)
    X_test_vec = vect.transform(X_test)
    preds = model.predict(X_test_vec) if len(y_test) > 0 else []
    acc = accuracy_score(y_test, preds) if len(preds) > 0 else 0.0
    report = classification_report(y_test, preds, zero_division=0) if len(preds) > 0 else "No report."
    return model, vect, acc, report

with st.spinner("Training model..."):
    model, vect, accuracy, report = train_safe(df)

col1, col2 = st.columns([2, 1])

with col1:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("Test a message")
    message = st.text_area("Enter message to classify", value="", height=140)
    if st.button("Predict"):
        if not message.strip():
            st.warning("Please enter a non-empty message.")
        else:
            vec = vect.transform([message])
            pred = model.predict(vec)[0]
            prob = model.predict_proba(vec).max() if hasattr(model, "predict_proba") else None
            if pred == "spam":
                st.markdown(f"<div class='result-badge'>🚨 SPAM • {prob*100:.1f}%</div>", unsafe_allow_html=True)
            else:
                st.markdown(f"<div class='result-badge'>✔ NOT SPAM • {prob*100:.1f}%</div>", unsafe_allow_html=True)
            hist = st.session_state.get("history", [])
            hist.insert(0, {"msg": message, "pred": pred, "prob": float(prob) if prob is not None else None})
            st.session_state["history"] = hist
            if pred == "spam" and prob is not None and prob >= 0.92:
                confetti_html = '''
                <canvas id="confetti-canvas" style="position:fixed;pointer-events:none;top:0;left:0;width:100vw;height:100vh;z-index:9999;"></canvas>
                <script src="https://cdn.jsdelivr.net/npm/canvas-confetti@1.5.1/dist/confetti.browser.min.js"></script>
                <script>
                const myConfetti = confetti.create(document.getElementById('confetti-canvas'), { resize: true, useWorker: true });
                myConfetti({ particleCount: 160, spread: 140, origin: { y: 0.3 } });
                setTimeout(()=>{ document.getElementById('confetti-canvas').remove() }, 4000);
                </script>
                '''
                components.html(confetti_html, height=0)
    st.markdown('</div>', unsafe_allow_html=True)

with col2:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("Model & Data")
    st.write(f"Accuracy (quick test split): **{accuracy:.3f}**")
    st.markdown("Dataset rows: **" + str(len(df)) + "**")
    with st.expander("Classification report"):
        st.text(report)
    st.markdown("---")
    st.subheader("Session history")
    history = st.session_state.get("history", [])
    if not history:
        st.info("No predictions yet. Type a message and press Predict.")
    else:
        for item in history[:12]:
            flag = "🚨" if item["pred"] == "spam" else "✔"
            prob_text = f" — {item['prob']*100:.1f}%" if item["prob"] is not None else ""
            st.write(f"{flag} {item['pred']}{prob_text}")
            st.write(item['msg'] if len(item['msg'])<140 else item['msg'][:137]+"...")
            st.markdown("---")
    st.markdown('</div>', unsafe_allow_html=True)

st.markdown("<div style='margin-top:12px; color: #8a9ab0;'>Animated demo · core ML pipeline is TF-IDF + Naive Bayes</div>", unsafe_allow_html=True)
