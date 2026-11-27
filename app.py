"""
AI Sentiment Analyzer — Streamlit app by Asmaa Adel Ali

Uses the pre-trained DistilBERT model fine-tuned on SST-2 from Hugging Face
(distilbert/distilbert-base-uncased-finetuned-sst-2-english, ~67M parameters).

Run locally:
    pip install -r requirements.txt
    streamlit run app.py
"""

import html

import pandas as pd
import streamlit as st
try:
    from transformers import pipeline
except Exception:  # show the real cause instead of Streamlit's redacted message
    import traceback

    import importlib
    try:
        importlib.import_module("transformers.pipelines")
    except Exception:
        st.code(traceback.format_exc())
    raise

MODEL_ID = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
MODEL_URL = f"https://huggingface.co/{MODEL_ID}"
PORTFOLIO_URL = "https://asmaa-adel-portfolio.streamlit.app"
GITHUB_URL = "https://github.com/asmaaaali2910-dot/sentiment-app"

EXAMPLES = [
    "I love this car, it is fast and very comfortable.",
    "The engine broke down after two weeks. Terrible experience.",
    "Great condition, low mileage, highly recommended!",
    "Customer service never answered my calls.",
]

st.set_page_config(page_title="AI Sentiment Analyzer | Asmaa Adel Ali", page_icon=None, layout="centered")

# ---------------------------------------------------------------------
# Style (same palette as the portfolio)
# ---------------------------------------------------------------------
st.markdown(
    " ".join(
        line.strip()
        for line in """
<link href="https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,700&family=DM+Sans:wght@400;500;700&display=swap" rel="stylesheet">
<style>
:root{--ink:#1C2541;--rose:#C9415E;--rose-soft:#F6DDE3;--green:#2E8B6A;--green-soft:#DDF1E8;--cream:#F7F3EF;--muted:#5C6378;--line:#E4DDD6;}
.stApp{background:var(--cream);}
header[data-testid="stHeader"],[data-testid="stToolbar"],[data-testid="stDecoration"],#MainMenu,footer{display:none !important;}
.block-container,[data-testid="stMainBlockContainer"]{padding-top:2rem !important;max-width:820px;}
.stApp p,.stApp li,.stApp label,.stApp textarea,.stApp button{font-family:'DM Sans',sans-serif !important;}
.head{background:var(--ink);border-radius:18px;padding:34px 36px;margin-bottom:26px;}
.head .k{color:var(--rose);font-weight:700;font-size:13px;letter-spacing:.14em;text-transform:uppercase;}
.head h1{font-family:'Fraunces',Georgia,serif !important;color:#fff;font-size:40px;margin:8px 0 6px;padding:0 !important;}
.head p{color:#C9CFDF;margin:0;line-height:1.7;}
.head a{color:#fff !important;border-bottom:1px solid var(--rose);text-decoration:none;}
.res{border-radius:14px;padding:22px 26px;margin-top:14px;border:1px solid var(--line);background:#fff;}
.res .lab{font-family:'Fraunces',Georgia,serif;font-size:30px;font-weight:700;}
.res.pos .lab{color:var(--green);} .res.neg .lab{color:var(--rose);}
.res .meter{height:10px;border-radius:10px;background:#EEE8E2;margin:12px 0 6px;overflow:hidden;}
.res .meter div{height:100%;border-radius:10px;}
.res.pos .meter div{background:var(--green);} .res.neg .meter div{background:var(--rose);}
.res small{color:var(--muted);}
.stButton>button,.stFormSubmitButton>button{background:var(--rose) !important;color:#fff !important;border:0 !important;border-radius:8px !important;font-weight:700 !important;padding:.55rem 1.4rem !important;}
.foot{color:var(--muted);font-size:14px;margin:40px 0 10px;text-align:center;}
.foot a{color:var(--rose) !important;}
</style>
""".splitlines()
    ),
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------
# Model (loaded once, then cached)
# ---------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading the AI model (first time only)...")
def load_model():
    return pipeline("sentiment-analysis", model=MODEL_ID)


def analyze(texts):
    results = load_model()(texts, truncation=True)
    return [
        {"text": t, "label": r["label"].capitalize(), "confidence": r["score"]}
        for t, r in zip(texts, results)
    ]


def result_card(r):
    kind = "pos" if r["label"] == "Positive" else "neg"
    pct = r["confidence"] * 100
    st.markdown(
        f'<div class="res {kind}"><div class="lab">{r["label"]}</div>'
        f'<div class="meter"><div style="width:{pct:.0f}%"></div></div>'
        f"<small>Model confidence: {pct:.1f}%</small></div>",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------
st.markdown(
    f"""<div class="head"><span class="k">AI Project</span><h1>Sentiment Analyzer</h1>
<p>Type any English review or comment and the model tells you whether it is
<b>positive</b> or <b>negative</b>. Powered by the pre-trained
<a href="{MODEL_URL}" target="_blank">DistilBERT</a> model from Hugging Face.</p></div>""",
    unsafe_allow_html=True,
)

single, batch, about = st.tabs(["Single text", "Many texts", "About"])

with single:
    pick = st.selectbox("Try an example or write your own:", ["Write my own"] + EXAMPLES)
    with st.form("single"):
        text = st.text_area(
            "Text",
            value="" if pick == "Write my own" else pick,
            height=120,
            placeholder="e.g. The car is in excellent condition and the seller was honest.",
        )
        go = st.form_submit_button("Analyze")
    if go:
        if text.strip():
            result_card(analyze([text.strip()])[0])
        else:
            st.warning("Please write some text first.")

with batch:
    st.write("Paste several reviews, **one per line**, to analyze them all at once.")
    with st.form("batch"):
        lines = st.text_area("Reviews", value="\n".join(EXAMPLES), height=180)
        go_batch = st.form_submit_button("Analyze all")
    if go_batch:
        texts = [l.strip() for l in lines.splitlines() if l.strip()][:100]
        if texts:
            df = pd.DataFrame(analyze(texts))
            pos = (df["label"] == "Positive").sum()
            c1, c2, c3 = st.columns(3)
            c1.metric("Reviews", len(df))
            c2.metric("Positive", pos)
            c3.metric("Negative", len(df) - pos)
            st.bar_chart(df["label"].value_counts(), color="#C9415E")
            show = df.assign(confidence=(df["confidence"] * 100).round(1).astype(str) + "%")
            st.dataframe(show, use_container_width=True, hide_index=True)
            st.download_button(
                "Download results (CSV)",
                df.to_csv(index=False).encode("utf-8"),
                "sentiment_results.csv",
                "text/csv",
            )
        else:
            st.warning("Please paste at least one line.")

with about:
    st.markdown(
        f"""
**What I built**
- A web app that loads a pre-trained language model and classifies text sentiment in real time.
- Single-text and batch modes, with confidence scores, a summary chart, and CSV export.
- Model caching so it loads once, then answers in well under a second.
- Deployed on Streamlit Community Cloud from GitHub.

**The model**
- [`{MODEL_ID}`]({MODEL_URL}): DistilBERT (about 67 million parameters), fine-tuned by its authors on the
  Stanford Sentiment Treebank (SST-2). I did not train this model; I selected, integrated, tested, and deployed it.
- Works on English text. Very short, sarcastic, or neutral sentences can be misclassified, because the
  model only knows two classes: positive and negative.

**Tech stack**: Python · Hugging Face Transformers · PyTorch · Streamlit · Pandas
"""
    )
