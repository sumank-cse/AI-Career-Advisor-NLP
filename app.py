"""
AI Career Advisor — Streamlit App
B.Tech Final Year Project | File Upload: .txt, .pdf, .docx supported

Key Libraries Used:
  - PyMuPDF (fitz)     → PDF text extraction
  - python-docx        → Word document parsing
  - nltk, scikit-learn → NLP + ML pipeline
  - plotly             → Interactive charts
  - google-generativeai→ Gemini AI deep analysis
"""

import os
import re
import json
import time
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import joblib
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from sklearn.metrics.pairwise import cosine_similarity

# ── NEW: File parsing imports ──────────────────────────────────────────────
# Install via:  pip install PyMuPDF python-docx
try:
    import fitz  # PyMuPDF — best PDF library for text extraction
    PDF_SUPPORT = True
except ImportError:
    PDF_SUPPORT = False

try:
    from docx import Document as DocxDocument  # python-docx
    DOCX_SUPPORT = True
except ImportError:
    DOCX_SUPPORT = False
# ──────────────────────────────────────────────────────────────────────────

# Download NLTK data on first run
for resource in ['stopwords', 'punkt', 'wordnet', 'punkt_tab',
                 'averaged_perceptron_tagger']:
    nltk.download(resource, quiet=True)


# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="AI Career Advisor",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)
st.markdown("""
<style>

/* FORCE SIDEBAR TO ALWAYS SHOW */
section[data-testid="stSidebar"]{
    display: block !important;
    visibility: visible !important;
    transform: none !important;
    margin-left: 0 !important;
    width: 320px !important;
}

/* FIX COLLAPSED STATE */
section[data-testid="stSidebar"][aria-expanded="false"]{
    min-width: 320px !important;
    max-width: 320px !important;
}

/* SHOW TOGGLE BUTTON */
button[kind="header"]{
    display: block !important;
    visibility: visible !important;
}

</style>
""", unsafe_allow_html=True)
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=JetBrains+Mono:wght@300;400;500&display=swap');

:root {
    --bg:      #0a0a0f;
    --surface: #12121a;
    --border:  #1e1e2e;
    --accent:  #7c6af7;
    --accent2: #f7956a;
    --accent3: #6af7c8;
    --text:    #e8e6f0;
    --muted:   #6e6a8a;
    --danger:  #f76a6a;
    --success: #6af78c;
}

html, body, [class*="css"] {
    font-family: 'Syne', sans-serif !important;
    background-color: var(--bg) !important;
    color: var(--text) !important;
}

#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 2rem 2rem 4rem !important; max-width: 1280px; }

section[data-testid="stSidebar"] {
    background: var(--surface) !important;
    border-right: 1px solid var(--border);
}
section[data-testid="stSidebar"] * { color: var(--text) !important; }

textarea, input[type="text"] {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
    color: var(--text) !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.85rem !important;
}
textarea:focus, input[type="text"]:focus {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 2px rgba(124,106,247,0.25) !important;
}

.stButton > button {
    background: linear-gradient(135deg, var(--accent), #5b4fd4) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 700 !important;
    font-size: 1rem !important;
    padding: 0.7rem 2rem !important;
    letter-spacing: 0.04em !important;
    transition: all 0.2s ease !important;
    box-shadow: 0 4px 20px rgba(124,106,247,0.3) !important;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 30px rgba(124,106,247,0.5) !important;
}

[data-testid="metric-container"] {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: 14px !important;
    padding: 1.2rem !important;
}
[data-testid="stMetricValue"] {
    font-family: 'Syne', sans-serif !important;
    font-size: 2rem !important;
    font-weight: 800 !important;
    color: var(--accent) !important;
}
[data-testid="stMetricLabel"] { color: var(--muted) !important; }

.stTabs [data-baseweb="tab-list"] {
    background: var(--surface) !important;
    border-radius: 12px !important;
    padding: 4px !important;
    gap: 4px !important;
    border: 1px solid var(--border) !important;
}
.stTabs [data-baseweb="tab"] {
    background: transparent !important;
    border-radius: 8px !important;
    color: var(--muted) !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 600 !important;
    border: none !important;
}
.stTabs [aria-selected="true"] {
    background: var(--accent) !important;
    color: white !important;
}

details {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: 12px !important;
    padding: 0.5rem !important;
}
summary { color: var(--text) !important; font-weight: 600 !important; }

.card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 1.5rem;
    margin-bottom: 1rem;
    transition: border-color 0.2s;
}
.card:hover { border-color: var(--accent); }

.card-accent {
    background: linear-gradient(135deg, rgba(124,106,247,0.12), rgba(106,247,200,0.06));
    border: 1px solid rgba(124,106,247,0.35);
    border-radius: 16px;
    padding: 1.5rem;
    margin-bottom: 1rem;
}

.hero {
    text-align: center;
    padding: 3rem 1rem 2rem;
}
.hero h1 {
    font-family: 'Syne', sans-serif !important;
    font-size: 3.2rem;
    font-weight: 800;
    background: linear-gradient(135deg, #7c6af7 0%, #f7956a 50%, #6af7c8 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    letter-spacing: -0.02em;
    line-height: 1.1;
}
.hero p {
    color: var(--muted);
    font-size: 1.05rem;
    margin-top: 0.8rem;
    font-family: 'JetBrains Mono', monospace;
}

.conf-bar-outer {
    background: var(--border);
    border-radius: 99px;
    height: 10px;
    width: 100%;
    margin-top: 4px;
    overflow: hidden;
}
.conf-bar-inner {
    height: 10px;
    border-radius: 99px;
    transition: width 0.6s ease;
}

.rank-badge {
    display: inline-block;
    background: rgba(124,106,247,0.2);
    border: 1px solid rgba(124,106,247,0.5);
    color: #a99cf7;
    border-radius: 6px;
    padding: 2px 8px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.75rem;
    font-weight: 500;
    margin-right: 8px;
}

.skill-pill {
    display: inline-block;
    background: rgba(106,247,200,0.1);
    border: 1px solid rgba(106,247,200,0.3);
    color: #6af7c8;
    border-radius: 99px;
    padding: 3px 12px;
    font-size: 0.78rem;
    font-family: 'JetBrains Mono', monospace;
    margin: 3px;
}
.skill-pill-missing {
    background: rgba(247,106,106,0.1);
    border: 1px solid rgba(247,106,106,0.3);
    color: #f76a6a;
}

.warn-box {
    background: rgba(247,149,106,0.1);
    border: 1px solid rgba(247,149,106,0.4);
    border-radius: 10px;
    padding: 0.8rem 1.2rem;
    color: #f7956a;
    font-size: 0.88rem;
    margin: 0.5rem 0;
}
.ok-box {
    background: rgba(106,247,140,0.1);
    border: 1px solid rgba(106,247,140,0.35);
    border-radius: 10px;
    padding: 0.8rem 1.2rem;
    color: #6af78c;
    font-size: 0.88rem;
    margin: 0.5rem 0;
}
.info-box {
    background: rgba(124,106,247,0.08);
    border: 1px solid rgba(124,106,247,0.3);
    border-radius: 10px;
    padding: 0.8rem 1.2rem;
    color: #a99cf7;
    font-size: 0.85rem;
    margin: 0.5rem 0;
    font-family: 'JetBrains Mono', monospace;
}

[data-testid="stFileUploader"] {
    background: var(--surface) !important;
    border: 2px dashed var(--border) !important;
    border-radius: 14px !important;
}
hr { border-color: var(--border) !important; margin: 1.5rem 0 !important; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# FILE PARSING FUNCTIONS
# ─────────────────────────────────────────────────────────────────────────────

def extract_text_from_txt(uploaded_file) -> str:
    """
    Read a plain-text (.txt) resume.
    Tries UTF-8 first, then falls back to latin-1 to avoid UnicodeDecodeError.
    """
    raw_bytes = uploaded_file.read()
    try:
        return raw_bytes.decode('utf-8')
    except UnicodeDecodeError:
        return raw_bytes.decode('latin-1', errors='replace')


def extract_text_from_pdf(uploaded_file) -> str:
    """
    Extract text from a PDF using PyMuPDF (fitz).

    Why PyMuPDF?
      - Handles multi-column layouts better than pdfminer
      - Preserves reading order
      - Works on scanned PDFs via the built-in text layer (not OCR)
      - Very fast — opens from bytes directly, no temp file needed

    Algorithm:
      1. Open the PDF from an in-memory byte stream
      2. Iterate over every page
      3. Extract text blocks and join them
      4. Return combined text
    """
    if not PDF_SUPPORT:
        return ""

    # fitz.open() can take a stream — no need to write a temp file
    pdf_bytes = uploaded_file.read()
    pdf_doc   = fitz.open(stream=pdf_bytes, filetype="pdf")

    pages_text = []
    for page_num in range(len(pdf_doc)):
        page = pdf_doc[page_num]
        # get_text("text") returns plain text preserving line order
        text = page.get_text("text")
        pages_text.append(text)

    pdf_doc.close()
    full_text = "\n".join(pages_text)

    # Safety check — warn user if PDF appears to be image-only (scanned)
    if len(full_text.strip()) < 50:
        st.warning(
            "⚠️ This PDF has very little extractable text. "
            "It may be a scanned/image-based PDF. "
            "Consider converting it to Word or copying the text manually."
        )
    return full_text


def extract_text_from_docx(uploaded_file) -> str:
    """
    Extract text from a .docx Word document using python-docx.

    Structure of a .docx file:
      - Document → Paragraphs  (main body)
      - Document → Tables → Rows → Cells → Paragraphs  (tables)

    Many resumes use tables for layout, so we must handle both.

    Algorithm:
      1. Load the document from an in-memory BytesIO stream
      2. Extract all paragraph texts from the body
      3. Iterate through tables and extract cell text
      4. Combine and return
    """
    if not DOCX_SUPPORT:
        return ""

    import io
    doc_bytes = uploaded_file.read()
    doc       = DocxDocument(io.BytesIO(doc_bytes))

    text_parts = []

    # ── Paragraphs (headings, bullet points, plain text) ──
    for para in doc.paragraphs:
        stripped = para.text.strip()
        if stripped:
            text_parts.append(stripped)

    # ── Tables (many resume templates use table-based layouts) ──
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                cell_text = cell.text.strip()
                if cell_text:
                    text_parts.append(cell_text)

    return "\n".join(text_parts)


def parse_uploaded_file(uploaded_file) -> tuple[str, str]:
    """
    Dispatcher — routes an uploaded file to the correct parser.

    Returns:
        (extracted_text, error_message)
        error_message is empty string "" on success.
    """
    filename  = uploaded_file.name.lower()
    file_ext  = os.path.splitext(filename)[1]  # e.g. ".pdf"

    if file_ext == ".txt":
        text = extract_text_from_txt(uploaded_file)
        return text, ""

    elif file_ext == ".pdf":
        if not PDF_SUPPORT:
            return "", (
                "PDF support requires PyMuPDF. "
                "Run: `pip install PyMuPDF` and restart the app."
            )
        text = extract_text_from_pdf(uploaded_file)
        return text, ""

    elif file_ext in (".docx", ".doc"):
        if file_ext == ".doc":
            return "", (
                "Old .doc format is not supported. "
                "Please save as .docx in Microsoft Word (File → Save As → .docx)."
            )
        if not DOCX_SUPPORT:
            return "", (
                "DOCX support requires python-docx. "
                "Run: `pip install python-docx` and restart the app."
            )
        text = extract_text_from_docx(uploaded_file)
        return text, ""

    else:
        return "", f"Unsupported file type: '{file_ext}'. Please upload .txt, .pdf, or .docx"


# ─────────────────────────────────────────────────────────────────────────────
# NLP UTILITIES
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource
def load_nlp_tools():
    return WordNetLemmatizer(), set(stopwords.words('english'))

lemmatizer, stop_words = load_nlp_tools()

def clean_text(text: str) -> str:
    """
    NLP preprocessing pipeline:
      1. Lowercase
      2. Remove URLs and email addresses
      3. Remove non-alphabetic characters
      4. Tokenize using NLTK punkt tokenizer
      5. Remove stopwords (common words like 'the', 'and', etc.)
      6. Lemmatize (walk/walked/walks → walk)
    """
    if not isinstance(text, str):
        return ''
    text = text.lower()
    text = re.sub(r'http\S+|www\.\S+', ' ', text)       # remove URLs
    text = re.sub(r'\S+@\S+', ' ', text)                 # remove emails
    text = re.sub(r'[^a-z\s]', ' ', text)                # keep only letters
    text = re.sub(r'\s+', ' ', text).strip()
    tokens = word_tokenize(text)
    tokens = [t for t in tokens if t not in stop_words and len(t) > 2]
    tokens = [lemmatizer.lemmatize(t) for t in tokens]
    return ' '.join(tokens)


# ─────────────────────────────────────────────────────────────────────────────
# MODEL LOADING
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource
def load_models():
    models_dir = 'models'
    required = [
        'resume_classifier.pkl',
        'label_encoder.pkl',
        'career_tfidf.pkl',
        'career_matrix.pkl',
        'career_names.pkl',
        'career_skills_map.json',
    ]
    missing = [f for f in required
               if not os.path.exists(os.path.join(models_dir, f))]
    if missing:
        return None, None, None, None, None, None, \
               f"Missing model files: {missing}. Run the training script first."

    classifier   = joblib.load(f'{models_dir}/resume_classifier.pkl')
    label_enc    = joblib.load(f'{models_dir}/label_encoder.pkl')
    career_tfidf = joblib.load(f'{models_dir}/career_tfidf.pkl')
    career_mat   = joblib.load(f'{models_dir}/career_matrix.pkl')
    career_names = joblib.load(f'{models_dir}/career_names.pkl')
    with open(f'{models_dir}/career_skills_map.json') as f:
        skills_map = json.load(f)
    return classifier, label_enc, career_tfidf, career_mat, \
           career_names, skills_map, None

clf, le, car_tfidf, car_mat, car_names, skills_map, load_error = load_models()

dataset_stats = {}
if os.path.exists('models/dataset_stats.json'):
    with open('models/dataset_stats.json') as f:
        dataset_stats = json.load(f)


# ─────────────────────────────────────────────────────────────────────────────
# PREDICTION HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def predict_category(cleaned_text, top_k=5, threshold=0.40):
    """
    Returns top-K category predictions with real probabilities.
    Uses predict_proba() — actual softmax probabilities, not hardcoded 1.0.
    """
    proba      = clf.predict_proba([cleaned_text])[0]
    top_idx    = proba.argsort()[::-1][:top_k]
    top_labels = le.inverse_transform(top_idx)
    top_probs  = proba[top_idx]
    conf       = float(top_probs[0])
    return {
        'predicted_category': top_labels[0],
        'confidence': round(conf, 4),
        'top_predictions': [
            {'category': c, 'confidence': round(float(p), 4)}
            for c, p in zip(top_labels, top_probs)
        ],
        'low_confidence': conf < threshold,
        'warning': (
            f"Low confidence ({conf:.0%}). Resume may span multiple "
            "domains or lack sufficient keywords."
        ) if conf < threshold else None,
    }


def recommend_careers(raw_text, top_n=5):
    """
    Career recommendation using cosine similarity.
    Compares resume TF-IDF vector against pre-built career vectors.
    """
    cleaned    = clean_text(raw_text)
    resume_vec = car_tfidf.transform([cleaned])
    sims       = cosine_similarity(resume_vec, car_mat).flatten()
    recs = []
    for idx in sims.argsort()[::-1]:
        if len(recs) >= top_n:
            break
        career       = car_names[idx]
        info         = skills_map[career]
        resume_words = set(cleaned.lower().split())
        matched      = [s for s in info['skills']
                        if any(w in resume_words for w in s.split())]
        recs.append({
            'rank': len(recs) + 1,
            'career': career,
            'similarity': round(float(sims[idx]), 4),
            'match_percent': round(
                len(matched) / max(len(info['skills']), 1) * 100, 1),
            'matched': matched[:8],
            'description': info['description'],
            'salary': info['avg_salary'],
            'growth': info['growth'],
            'companies': info['companies'],
        })
    return recs


def gemini_analysis(resume_text, ml_category, api_key):
    """
    Deep resume analysis using Google Gemini 2.5 Flash.
    Validates ML prediction and returns structured JSON with:
      - Resume quality score (0-100)
      - Experience level and estimated years
      - Key skills found vs missing skills
      - Actionable improvement suggestions
    """
    try:
        from google import genai
        client = genai.Client(api_key=api_key)
        cats   = list(le.classes_)
        prompt = f"""
You are an expert career advisor. ML model predicted: "{ml_category}".
Validate and provide detailed analysis.
Return ONLY valid JSON (no markdown):
{{
    "predicted_category": "one from list",
    "confidence": 0.87,
    "agrees_with_ml": true,
    "experience_level": "Junior/Mid/Senior",
    "years_of_experience": 3,
    "resume_score": 78,
    "reasoning": "explanation",
    "key_skills_found": ["skill1","skill2"],
    "missing_skills": ["skill1","skill2"],
    "strengths": ["strength1","strength2"],
    "improvement_suggestions": ["s1","s2","s3"],
    "top_3": [
        {{"category":"name","confidence":0.87}},
        {{"category":"name","confidence":0.65}},
        {{"category":"name","confidence":0.40}}
    ]
}}
Categories: {cats}
Resume: {resume_text[:3000]}
"""
        resp  = client.models.generate_content(model="gemini-2.5-flash",
                                               contents=prompt)
        raw   = resp.text.strip().replace('```json','').replace('```','').strip()
        match = re.search(r'\{.*\}', raw, re.DOTALL)
        if not match:
            return None
        result = json.loads(match.group())
        if result.get('predicted_category') not in cats:
            result['predicted_category'] = ml_category
        result['confidence']   = max(0.0, min(float(result.get('confidence', 0)), 1.0))
        result['resume_score'] = max(0, min(int(result.get('resume_score', 50)), 100))
        return result
    except Exception as e:
        st.warning(f"Gemini error: {e}")
        return None


# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="padding:1rem 0 0.5rem">
        <div style="font-family:'Syne',sans-serif;font-size:1.4rem;
                    font-weight:800;color:#7c6af7;">🎯 Career Advisor</div>
        <div style="font-family:'JetBrains Mono',monospace;font-size:0.72rem;
                    color:#6e6a8a;margin-top:2px;">powered by ResumeAtlas + ML</div>
    </div>
    """, unsafe_allow_html=True)
    st.divider()

    st.markdown("**⚙️ Settings**")
    confidence_threshold = st.slider("Low-confidence threshold", 0.20, 0.70, 0.40, 0.05)
    top_k         = st.slider("Top-K predictions", 3, 10, 5)
    top_n_careers = st.slider("Career recommendations", 3, 10, 5)

    st.divider()

    # ── Library Status ─────────────────────────────────────────────────────
    st.markdown("**📦 Library Status**")
    pdf_status  = "✅ Enabled" if PDF_SUPPORT  else "❌ `pip install PyMuPDF`"
    docx_status = "✅ Enabled" if DOCX_SUPPORT else "❌ `pip install python-docx`"
    st.markdown(f"""
    <div class="info-box">
        PDF  support : {pdf_status}<br>
        DOCX support : {docx_status}
    </div>
    """, unsafe_allow_html=True)

    st.divider()
    st.markdown("**🤖 Gemini AI (optional)**")
    gemini_key = st.text_input("API Key", type="password",
                               placeholder="AIza...",
                               help="Free key at aistudio.google.com")
    use_gemini = bool(gemini_key.strip())
    if use_gemini:
        st.markdown('<div class="ok-box">✓ Gemini enabled</div>',
                    unsafe_allow_html=True)
    else:
        st.caption("Add key for AI deep analysis")

    st.divider()
    if dataset_stats:
        st.markdown("**📊 Model Info**")
        st.markdown(f"""
        <div class="card" style="padding:1rem">
            <div style="font-size:0.78rem;color:#6e6a8a;
                        font-family:'JetBrains Mono',monospace;line-height:1.9">
                Dataset: ResumeAtlas<br>
                Resumes: {dataset_stats.get('total_resumes','—'):,}<br>
                Classes: {dataset_stats.get('total_categories','—')}<br>
                Model: {dataset_stats.get('best_model','—')}<br>
                CV Acc: {dataset_stats.get('best_cv_accuracy',0)*100:.1f}%<br>
                Test Acc: {dataset_stats.get('best_test_accuracy',0)*100:.1f}%<br>
                F1: {dataset_stats.get('best_f1',0)*100:.1f}%
            </div>
        </div>
        """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# HERO
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
    <h1>AI Career Advisor</h1>
    <p>Paste your resume or upload .txt / .pdf / .docx → instant classification,<br>
       confidence scores, and personalized career recommendations</p>
</div>
""", unsafe_allow_html=True)

if load_error:
    st.error(f"⚠️ {load_error}")
    st.code("python ai_career_advisor_full.py", language='bash')
    st.stop()


# ─────────────────────────────────────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────────────────────────────────────
tab_analyze, tab_about = st.tabs([
    "🔍  Analyze Resume",
    "ℹ️   About",
])


# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — ANALYZE
# ══════════════════════════════════════════════════════════════════════════════
with tab_analyze:
    col_input, col_results = st.columns([1, 1], gap="large")

    with col_input:
        st.markdown("### 📝 Your Resume")

        # Updated radio to include three upload formats
        input_mode = st.radio(
            "Input method",
            ["Paste text", "Upload file (.txt / .pdf / .docx)"],
            horizontal=True,
            label_visibility="collapsed"
        )
        resume_text = ""

        if input_mode == "Paste text":
            resume_text = st.text_area(
                "Resume", height=380,
                placeholder=(
                    "Paste your resume here...\n\n"
                    "Include skills, experience, education, tools, certifications."
                ),
                label_visibility="collapsed"
            )

        else:
            # ── Multi-format file uploader ─────────────────────────────────
            uploaded = st.file_uploader(
                "Upload resume",
                type=["txt", "pdf", "docx"],          # whitelist all 3 types
                label_visibility="collapsed",
                help="Supported formats: .txt  .pdf  .docx"
            )

            if uploaded:
                # Show file metadata before parsing
                file_size_kb = len(uploaded.getvalue()) / 1024
                ext = os.path.splitext(uploaded.name)[1].upper()

                st.markdown(f"""
                <div class="info-box">
                    📄 <strong>{uploaded.name}</strong>&nbsp;&nbsp;
                    <span style="color:#6e6a8a">{ext} · {file_size_kb:.1f} KB</span>
                </div>
                """, unsafe_allow_html=True)

                # Parse the file using our dispatcher
                with st.spinner(f"Extracting text from {ext} file..."):
                    resume_text, parse_error = parse_uploaded_file(uploaded)

                if parse_error:
                    st.markdown(f'<div class="warn-box">⚠️ {parse_error}</div>',
                                unsafe_allow_html=True)
                    resume_text = ""
                else:
                    char_count = len(resume_text)
                    word_count = len(resume_text.split())
                    st.markdown(
                        f'<div class="ok-box">'
                        f'✓ Extracted {char_count:,} characters · {word_count:,} words'
                        f'</div>',
                        unsafe_allow_html=True
                    )
                    # Preview the first 600 characters
                    with st.expander("👁️ Preview extracted text"):
                        preview = resume_text[:600]
                        if len(resume_text) > 600:
                            preview += f"\n\n... [{len(resume_text)-600:,} more characters]"
                        st.text(preview)
            # ──────────────────────────────────────────────────────────────

        wc = len(resume_text.split()) if resume_text.strip() else 0
        st.caption(f"{wc} words")
        analyze_btn = st.button("🚀 Analyze Resume", use_container_width=True)

    # ── Results column (unchanged logic, same as before) ──────────────────
    with col_results:
        st.markdown("### 📈 Results")

        if not analyze_btn:
            st.markdown("""
            <div class="card" style="text-align:center;padding:3rem 1rem;">
                <div style="font-size:3rem;">🎯</div>
                <div style="color:#6e6a8a;margin-top:1rem;
                            font-family:'JetBrains Mono',monospace;font-size:0.85rem;">
                    Paste or upload your resume and click<br>
                    <strong style="color:#7c6af7;">Analyze Resume</strong>
                </div>
            </div>
            """, unsafe_allow_html=True)

        elif not resume_text.strip():
            st.markdown('<div class="warn-box">⚠️ Please enter or upload resume text first.</div>',
                        unsafe_allow_html=True)
        elif wc < 20:
            st.markdown('<div class="warn-box">⚠️ Resume too short — add more detail.</div>',
                        unsafe_allow_html=True)
        else:
            with st.spinner("Analyzing..."):
                cleaned  = clean_text(resume_text)
                ml_pred  = predict_category(cleaned, top_k=top_k,
                                            threshold=confidence_threshold)
                g_result = None
                if use_gemini:
                    g_result = gemini_analysis(resume_text,
                                               ml_pred['predicted_category'],
                                               gemini_key)

            cat        = ml_pred['predicted_category']
            conf       = ml_pred['confidence']
            conf_pct   = int(conf * 100)
            conf_color = ("#6af78c" if conf >= 0.6 else
                          "#ffd700" if conf >= 0.4 else "#f76a6a")

            st.markdown(f"""
            <div class="card-accent">
                <div style="font-size:0.72rem;font-family:'JetBrains Mono',monospace;
                            color:#6e6a8a;letter-spacing:0.1em;text-transform:uppercase;">
                    ML Prediction
                </div>
                <div style="font-family:'Syne',sans-serif;font-size:1.9rem;
                            font-weight:800;margin:0.4rem 0;">{cat}</div>
                <div style="display:flex;align-items:center;gap:12px;margin-top:8px;">
                    <div style="flex:1">
                        <div class="conf-bar-outer">
                            <div class="conf-bar-inner"
                                 style="width:{conf_pct}%;background:{conf_color};">
                            </div>
                        </div>
                    </div>
                    <div style="font-family:'Syne',sans-serif;font-weight:800;
                                font-size:1.2rem;color:{conf_color};">
                        {conf_pct}%
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            if ml_pred['warning']:
                st.markdown(f'<div class="warn-box">⚠️ {ml_pred["warning"]}</div>',
                            unsafe_allow_html=True)

            # Top-K bar chart
            top_preds = ml_pred['top_predictions']
            fig = go.Figure(go.Bar(
                x=[round(p['confidence']*100, 1) for p in top_preds],
                y=[p['category'] for p in top_preds],
                orientation='h',
                marker=dict(
                    color=[p['confidence']*100 for p in top_preds],
                    colorscale=[[0,'#1e1e2e'],[0.5,'#5b4fd4'],[1,'#7c6af7']],
                ),
                text=[f"{round(p['confidence']*100,1)}%" for p in top_preds],
                textposition='outside',
                textfont=dict(color='#e8e6f0', family='JetBrains Mono', size=11),
            ))
            fig.update_layout(
                paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                margin=dict(l=0, r=60, t=20, b=0), height=200,
                xaxis=dict(visible=False),
                yaxis=dict(tickfont=dict(color='#e8e6f0', family='Syne', size=11),
                           categoryorder='total ascending'),
                showlegend=False,
            )
            st.plotly_chart(fig, use_container_width=True,
                            config={'displayModeBar': False})

            # Gemini card
            if g_result:
                st.divider()
                col_g1, col_g2, col_g3 = st.columns(3)
                with col_g1:
                    st.metric("Resume Score", f"{g_result['resume_score']}/100")
                with col_g2:
                    st.metric("Experience", g_result.get('experience_level', 'N/A'))
                with col_g3:
                    st.metric("Years Exp.", f"~{g_result.get('years_of_experience', '?')}")

                agrees = g_result.get('agrees_with_ml', True)
                msg    = g_result['predicted_category']
                conf_g = g_result['confidence']
                if agrees:
                    st.markdown(f'<div class="ok-box">🤖 Gemini agrees: '
                                f'<strong>{msg}</strong> ({conf_g:.0%})</div>',
                                unsafe_allow_html=True)
                else:
                    st.markdown(f'<div class="warn-box">🤖 Gemini disagrees: '
                                f'<strong>{msg}</strong></div>',
                                unsafe_allow_html=True)

                with st.expander("💬 Gemini Reasoning"):
                    st.markdown(
                        f'<div style="font-family:JetBrains Mono,monospace;'
                        f'font-size:0.83rem;color:#c8c6d8;line-height:1.6;">'
                        f'{g_result.get("reasoning","")}</div>',
                        unsafe_allow_html=True)

    # ── Full-width sections below ──────────────────────────────────────────
    if analyze_btn and resume_text.strip() and wc >= 20:
        cleaned_full = clean_text(resume_text)
        recs = recommend_careers(resume_text, top_n=top_n_careers)

        st.divider()
        st.markdown("### 🗺️ Career Path Recommendations")

        rec_cols = st.columns(min(3, len(recs)))
        for i, rec in enumerate(recs[:3]):
            growth_color = {
                'Very High':   '#6af7c8',
                'High':        '#7c6af7',
                'Medium-High': '#ffd700',
                'Moderate':    '#f7956a',
            }.get(rec['growth'], '#9e9ab8')
            matched_html  = ''.join(f'<span class="skill-pill">{s}</span>'
                                    for s in rec['matched'][:5])
            companies_str = ', '.join(rec['companies'][:3])
            with rec_cols[i % len(rec_cols)]:
                st.markdown(f"""
                <div class="card">
                    <div style="display:flex;justify-content:space-between;
                                align-items:flex-start;margin-bottom:0.6rem;">
                        <span class="rank-badge">#{rec['rank']}</span>
                        <span style="font-size:0.75rem;color:{growth_color};
                                     font-family:'JetBrains Mono',monospace;">
                            ↑ {rec['growth']}
                        </span>
                    </div>
                    <div style="font-family:'Syne',sans-serif;font-size:1.1rem;
                                font-weight:700;margin-bottom:0.4rem;">{rec['career']}</div>
                    <div style="font-size:0.78rem;color:#6e6a8a;margin-bottom:0.8rem;
                                line-height:1.5;">{rec['description']}</div>
                    <div style="margin-bottom:0.6rem;">{matched_html}</div>
                    <div style="display:flex;justify-content:space-between;
                                margin-top:0.8rem;border-top:1px solid #1e1e2e;
                                padding-top:0.8rem;">
                        <div>
                            <div style="font-size:0.68rem;color:#6e6a8a;">SALARY</div>
                            <div style="font-family:'Syne',sans-serif;font-weight:700;
                                        color:#6af7c8;font-size:0.9rem;">{rec['salary']}</div>
                        </div>
                        <div>
                            <div style="font-size:0.68rem;color:#6e6a8a;">MATCH</div>
                            <div style="font-family:'Syne',sans-serif;font-weight:700;
                                        color:#f7956a;font-size:0.9rem;">{rec['match_percent']}%</div>
                        </div>
                        <div>
                            <div style="font-size:0.68rem;color:#6e6a8a;">COMPANIES</div>
                            <div style="font-size:0.72rem;color:#9e9ab8;">{companies_str}</div>
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

        if len(recs) > 3:
            with st.expander(f"Show {len(recs)-3} more recommendations"):
                for rec in recs[3:]:
                    st.markdown(f"""
                    <div class="card" style="padding:1rem;">
                        <span class="rank-badge">#{rec['rank']}</span>
                        <strong style="font-family:'Syne',sans-serif;">{rec['career']}</strong>
                        <span style="color:#6e6a8a;font-size:0.8rem;margin-left:8px;">
                            {rec['salary']} · {rec['match_percent']}% match · ↑ {rec['growth']}
                        </span>
                        <div style="font-size:0.78rem;color:#9e9ab8;margin-top:6px;">
                            {', '.join(rec['matched'][:5])}
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

        # Gemini skill gap (full-width)
        if use_gemini:
            g_full = gemini_analysis(
                resume_text,
                predict_category(cleaned_full)['predicted_category'],
                gemini_key
            )
            if g_full:
                st.divider()
                st.markdown("### 🔬 Deep Analysis (Gemini AI)")
                col_left, col_right = st.columns(2)
                with col_left:
                    st.markdown("**✅ Key Skills Found**")
                    skills_html = ''.join(
                        f'<span class="skill-pill">{s}</span>'
                        for s in g_full.get('key_skills_found', []))
                    st.markdown(
                        skills_html or '<span style="color:#6e6a8a">None detected</span>',
                        unsafe_allow_html=True)
                    st.markdown("**💪 Strengths**")
                    for s in g_full.get('strengths', []):
                        st.markdown(
                            f'<div style="font-size:0.85rem;padding:4px 0;'
                            f'color:#c8c6d8;">• {s}</div>',
                            unsafe_allow_html=True)

                with col_right:
                    st.markdown("**❌ Missing Skills**")
                    miss_html = ''.join(
                        f'<span class="skill-pill skill-pill-missing">{s}</span>'
                        for s in g_full.get('missing_skills', []))
                    st.markdown(
                        miss_html or '<span style="color:#6e6a8a">None detected</span>',
                        unsafe_allow_html=True)
                    st.markdown("**🚀 Improvement Suggestions**")
                    for suggestion in g_full.get('improvement_suggestions', []):
                        st.markdown(f"""
                        <div style="background:rgba(124,106,247,0.08);
                                    border-left:3px solid #7c6af7;
                                    border-radius:0 8px 8px 0;
                                    padding:8px 12px;margin:6px 0;
                                    font-size:0.83rem;color:#c8c6d8;">
                            {suggestion}
                        </div>
                        """, unsafe_allow_html=True)


# # ══════════════════════════════════════════════════════════════════════════════
# # TAB 2 — EXPLORE
# # ══════════════════════════════════════════════════════════════════════════════
# with tab_explore:
#     st.markdown("### 🗂️ Browse Career Categories")

#     all_categories = sorted(list(le.classes_))
#     selected_cat   = st.selectbox("Select a category", all_categories)

#     if selected_cat in skills_map:
#         info = skills_map[selected_cat]
#         c1, c2, c3 = st.columns(3)
#         with c1: st.metric("Avg. Salary", info['avg_salary'])
#         with c2: st.metric("Growth",      info['growth'])
#         with c3: st.metric("Companies",   len(info['companies']))

#         st.markdown(f"""
#         <div class="card">
#             <div style="font-size:0.7rem;font-family:'JetBrains Mono',monospace;
#                         color:#6e6a8a;letter-spacing:0.1em;text-transform:uppercase;">
#                 Description
#             </div>
#             <div style="font-size:1rem;color:#c8c6d8;margin-top:0.5rem;line-height:1.6;">
#                 {info['description']}
#             </div>
#         </div>
#         """, unsafe_allow_html=True)

#         col_s, col_c = st.columns(2)
#         with col_s:
#             st.markdown("**🛠 Key Skills**")
#             st.markdown(''.join(f'<span class="skill-pill">{s}</span>'
#                                 for s in info['skills']),
#                         unsafe_allow_html=True)
#         with col_c:
#             st.markdown("**🏢 Companies**")
#             for co in info['companies']:
#                 st.markdown(f"""
#                 <div style="background:rgba(124,106,247,0.08);border-radius:8px;
#                             padding:6px 12px;margin:4px 0;font-size:0.85rem;
#                             color:#c8c6d8;font-family:'JetBrains Mono',monospace;">
#                     {co}
#                 </div>
#                 """, unsafe_allow_html=True)
#     else:
#         st.markdown(f"""
#         <div class="warn-box">
#             "{selected_cat}" is recognised by the ML classifier but not yet in
#             the career knowledge base. Detailed info (salary, companies, skills)
#             is available for {len(skills_map)} curated careers.
#         </div>
#         """, unsafe_allow_html=True)

#     st.divider()
#     st.markdown("### 💰 Salary Overview (Knowledge Base)")

#     chart_data = []
#     for career, info in skills_map.items():
#         nums = re.findall(r'\d+', info['avg_salary'])
#         if len(nums) >= 2:
#             mid = (int(nums[0]) + int(nums[1])) / 2
#             chart_data.append({'Career': career, 'Mid': mid,
#                                'Range': info['avg_salary'],
#                                'Growth': info['growth']})

#     if chart_data:
#         cdf = pd.DataFrame(chart_data).sort_values('Mid', ascending=True)
#         growth_colors = {
#             'Very High':   '#6af7c8',
#             'High':        '#7c6af7',
#             'Medium-High': '#ffd700',
#             'Moderate':    '#f7956a',
#         }
#         fig2 = go.Figure(go.Bar(
#             x=cdf['Mid'], y=cdf['Career'], orientation='h',
#             marker_color=[growth_colors.get(g,'#9e9ab8') for g in cdf['Growth']],
#             text=cdf['Range'], textposition='outside',
#             textfont=dict(color='#e8e6f0', size=10, family='JetBrains Mono'),
#         ))
#         fig2.update_layout(
#             paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
#             margin=dict(l=0, r=130, t=20, b=0), height=500,
#             xaxis=dict(title='Mid Salary (LPA)', tickfont=dict(color='#6e6a8a'),
#                        gridcolor='#1e1e2e'),
#             yaxis=dict(tickfont=dict(color='#e8e6f0', family='Syne', size=11)),
#         )
#         st.plotly_chart(fig2, use_container_width=True,
#                         config={'displayModeBar': False})
#         st.markdown(
#             '<div style="display:flex;gap:16px;flex-wrap:wrap">'
#             + ''.join(f'<span style="font-size:0.75rem;font-family:JetBrains Mono">'
#                       f'<span style="color:{c}">■</span> {g}</span>'
#                       for g, c in growth_colors.items())
#             + '</div>', unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — ABOUT
# ══════════════════════════════════════════════════════════════════════════════
with tab_about:
    col1, col2 = st.columns(2, gap="large")

    with col1:
        st.markdown("### 🧠 How It Works")
        steps = [
            ("1. File Parsing",
             "TXT → UTF-8 decode  |  PDF → PyMuPDF page-by-page extraction  |  "
             "DOCX → python-docx paragraph + table traversal"),
            ("2. Text Cleaning",
             "Lowercase, URL/email removal, stopword filtering, NLTK lemmatization"),
            ("3. TF-IDF Vectorization",
             "15,000 features, unigrams + bigrams, sublinear TF, min_df=3"),
            ("4. ML Classification",
             "Calibrated LR/LinearSVC on ResumeAtlas (13,389 resumes, 43 classes)"),
            ("5. Real Confidence",
             "predict_proba() — actual probabilities, not hardcoded 1.0"),
            ("6. Career Matching",
             "Cosine similarity between resume and career skill-set vectors"),
            ("7. Gemini Analysis",
             "Resume score, skill gaps, and suggestions via Gemini 2.5 Flash"),
        ]
        for title, desc in steps:
            st.markdown(f"""
            <div class="card" style="padding:1rem;margin-bottom:0.6rem;">
                <div style="font-family:'Syne',sans-serif;font-weight:700;
                            color:#7c6af7;font-size:0.9rem;">{title}</div>
                <div style="font-size:0.82rem;color:#9e9ab8;margin-top:4px;
                            line-height:1.5;">{desc}</div>
            </div>
            """, unsafe_allow_html=True)

    with col2:
        st.markdown("### 📊 Dataset")
        st.markdown("""
        <div class="card-accent">
            <div style="font-family:'Syne',sans-serif;font-weight:800;
                        font-size:1.1rem;margin-bottom:1rem;">ResumeAtlas</div>
            <div style="font-size:0.83rem;color:#9e9ab8;line-height:1.9;
                        font-family:'JetBrains Mono',monospace;">
                Source: Google Images, Bing, LiveCareer (OCR)<br>
                Size: 13,389 resumes · 43 overlapping classes<br>
                ArXiv: 2406.18125 · License: MIT<br><br>
                <strong style="color:#6af7c8;">Why realistic accuracy?</strong><br>
                Categories like Accountant/Finance/Banking share vocabulary.<br>
                No model hits 100%. Expected: 82–91%.
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("### 🚀 Run Locally")
        st.code("""
# 1. Install all dependencies
pip install streamlit datasets scikit-learn nltk \\
    plotly joblib google-generativeai \\
    PyMuPDF python-docx

# 2. Train (creates models/ folder)
python train.py

# 3. Launch the app
streamlit run app.py
        """, language='bash')

        st.markdown("### 📂 File Upload Notes")
        st.markdown("""
        <div class="card" style="padding:1rem;">
            <div style="font-size:0.82rem;color:#9e9ab8;line-height:1.9;
                        font-family:'JetBrains Mono',monospace;">
                <span style="color:#6af7c8;">.txt</span>  — fastest, UTF-8 / latin-1<br>
                <span style="color:#7c6af7;">.pdf</span>  — PyMuPDF, handles multi-col layouts<br>
                <span style="color:#f7956a;">.docx</span> — python-docx, reads body + tables<br>
                <span style="color:#f76a6a;">.doc</span>  — NOT supported (save as .docx first)<br>
                Scanned PDFs may return empty text (no OCR built-in).
            </div>
        </div>
        """, unsafe_allow_html=True)