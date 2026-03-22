import streamlit as st
import numpy as np
import pickle
import time

# ─────────────────────────────────────────────
#  PAGE CONFIG  (must be first Streamlit call)
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="OncoDx · Breast Cancer Intelligence",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ─────────────────────────────────────────────
#  LOAD MODEL & COLUMNS
# ─────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    model   = pickle.load(open("model.pkl",   "rb"))
    columns = pickle.load(open("columns.pkl", "rb"))
    return model, columns

model, feature_columns = load_artifacts()

# ─────────────────────────────────────────────
#  GLOBAL CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Cormorant+Garamond:wght@600;700;800&family=Outfit:wght@300;400;500;600;700&family=Space+Mono:wght@400;700&display=swap');

/* ── Reset ── */
*, *::before, *::after { box-sizing: border-box; }

/* ── App background ── */
html, body,
[data-testid="stAppViewContainer"],
[data-testid="stAppViewContainer"] > section {
    background: #06060e !important;
    color: #e8e2f5 !important;
    font-family: 'Outfit', sans-serif !important;
}

[data-testid="stAppViewContainer"] {
    background:
        radial-gradient(ellipse 70% 55% at 15% 5%,  rgba(220,38,120,0.16) 0%, transparent 65%),
        radial-gradient(ellipse 55% 45% at 85% 90%,  rgba(88,28,220,0.18) 0%, transparent 60%),
        radial-gradient(ellipse 40% 35% at 50% 50%,  rgba(14,8,36,0.9)   0%, transparent 100%),
        #06060e !important;
}

/* hide toolbar */
[data-testid="stHeader"],
[data-testid="stToolbar"]  { display: none !important; }

.block-container { padding: 0 3rem 3rem !important; max-width: 1440px !important; }

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: #0e0b1a; }
::-webkit-scrollbar-thumb { background: #5b21b6; border-radius: 3px; }

/* ══════════════════════════════════════
   HERO
══════════════════════════════════════ */
.hero {
    position: relative;
    text-align: center;
    padding: 4rem 2rem 2.5rem;
    overflow: hidden;
}
.hero::before {
    content: '';
    position: absolute;
    inset: 0;
    background: url("data:image/svg+xml,%3Csvg width='60' height='60' viewBox='0 0 60 60' xmlns='http://www.w3.org/2000/svg'%3E%3Ccircle cx='30' cy='30' r='1.2' fill='rgba(220,38,120,0.12)'/%3E%3C/svg%3E") repeat;
    animation: bgDrift 30s linear infinite;
    pointer-events: none;
}
@keyframes bgDrift { to { background-position: 60px 60px; } }

.hero-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.5rem;
    font-family: 'Space Mono', monospace;
    font-size: 0.68rem;
    letter-spacing: 0.22em;
    text-transform: uppercase;
    color: #f472b6;
    background: rgba(244,114,182,0.10);
    border: 1px solid rgba(244,114,182,0.28);
    border-radius: 100px;
    padding: 0.38rem 1.1rem;
    margin-bottom: 1.4rem;
    animation: fadeDown 0.9s ease both;
}
.hero-pill::before { content: '⬡'; font-size: 0.9rem; color: #f472b6; }

.hero-title {
    font-family: 'Cormorant Garamond', Georgia, serif;
    font-size: clamp(3rem, 6.5vw, 5.6rem);
    font-weight: 800;
    line-height: 1.0;
    background: linear-gradient(140deg, #ffffff 0%, #fda4cf 38%, #a78bfa 75%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    animation: fadeDown 1s 0.1s ease both;
    margin-bottom: 0.5rem;
}
.hero-sub {
    font-size: 1.05rem;
    font-weight: 300;
    color: rgba(210,200,240,0.60);
    letter-spacing: 0.03em;
    animation: fadeDown 1.1s 0.2s ease both;
}
.hero-rule {
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 1rem;
    margin: 1.8rem auto 0;
    animation: fadeDown 1.2s 0.3s ease both;
}
.hero-rule-line {
    width: 60px; height: 1px;
    background: linear-gradient(90deg, transparent, rgba(244,114,182,0.5));
}
.hero-rule-line.r { background: linear-gradient(90deg, rgba(244,114,182,0.5), transparent); }
.hero-rule-diamond {
    width: 7px; height: 7px;
    background: #f472b6;
    transform: rotate(45deg);
    box-shadow: 0 0 12px #f472b6;
}

/* ══════════════════════════════════════
   STATS ROW
══════════════════════════════════════ */
.stats-row {
    display: flex;
    gap: 1rem;
    margin: 1.8rem 0 2.4rem;
    flex-wrap: wrap;
    animation: fadeUp 0.8s 0.4s ease both;
}
.stat-card {
    flex: 1;
    min-width: 140px;
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 18px;
    padding: 1.1rem 1.3rem;
    position: relative;
    overflow: hidden;
    transition: transform 0.2s, border-color 0.3s;
}
.stat-card:hover { transform: translateY(-3px); border-color: rgba(244,114,182,0.30); }
.stat-card::after {
    content: '';
    position: absolute;
    top: -40%; left: -20%;
    width: 80%; height: 80%;
    background: radial-gradient(circle, rgba(220,38,120,0.10) 0%, transparent 70%);
    pointer-events: none;
}
.stat-num {
    font-family: 'Cormorant Garamond', serif;
    font-size: 2rem;
    font-weight: 700;
    background: linear-gradient(135deg, #fda4cf, #c084fc);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    line-height: 1;
}
.stat-label {
    font-family: 'Space Mono', monospace;
    font-size: 0.63rem;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    color: rgba(190,180,220,0.50);
    margin-top: 0.3rem;
}

/* ══════════════════════════════════════
   SECTION HEADINGS
══════════════════════════════════════ */
.sec-eyebrow {
    font-family: 'Space Mono', monospace;
    font-size: 0.65rem;
    letter-spacing: 0.28em;
    text-transform: uppercase;
    color: #a78bfa;
    margin-bottom: 0.3rem;
}
.sec-heading {
    font-family: 'Cormorant Garamond', serif;
    font-size: 1.65rem;
    font-weight: 700;
    color: #f0eaff;
    margin-bottom: 1.2rem;
    line-height: 1.15;
}

/* ══════════════════════════════════════
   FEATURE GROUP CARD
══════════════════════════════════════ */
.group-card {
    background: rgba(255,255,255,0.025);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 22px;
    padding: 1.6rem 1.8rem 1.2rem;
    margin-bottom: 1.4rem;
    animation: fadeUp 0.7s ease both;
    position: relative;
    overflow: hidden;
}
.group-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    border-radius: 22px 22px 0 0;
}
.group-card.mean::before  { background: linear-gradient(90deg, #f472b6, #fb923c); }
.group-card.se::before    { background: linear-gradient(90deg, #60a5fa, #34d399); }
.group-card.worst::before { background: linear-gradient(90deg, #c084fc, #f472b6); }

.group-title {
    display: flex;
    align-items: center;
    gap: 0.7rem;
    font-size: 1rem;
    font-weight: 600;
    color: #f0eaff;
    margin-bottom: 1.1rem;
    letter-spacing: 0.01em;
}
.group-icon {
    width: 32px; height: 32px;
    border-radius: 9px;
    display: flex; align-items: center; justify-content: center;
    font-size: 1rem;
    flex-shrink: 0;
}
.group-icon.mean  { background: rgba(244,114,182,0.18); }
.group-icon.se    { background: rgba(96,165,250,0.18); }
.group-icon.worst { background: rgba(192,132,252,0.18); }

/* ══════════════════════════════════════
   NUMBER INPUTS
══════════════════════════════════════ */
[data-testid="stNumberInput"] > div {
    background: rgba(255,255,255,0.045) !important;
    border: 1px solid rgba(255,255,255,0.09) !important;
    border-radius: 12px !important;
    transition: border-color 0.2s, box-shadow 0.2s !important;
}
[data-testid="stNumberInput"] > div:focus-within {
    border-color: rgba(244,114,182,0.50) !important;
    box-shadow: 0 0 0 3px rgba(244,114,182,0.09) !important;
}
[data-testid="stNumberInput"] input {
    color: #f0eaff !important;
    font-family: 'Space Mono', monospace !important;
    font-size: 0.83rem !important;
}
label[data-testid="stWidgetLabel"] p {
    font-family: 'Outfit', sans-serif !important;
    font-size: 0.8rem !important;
    font-weight: 500 !important;
    color: rgba(210,200,240,0.70) !important;
    letter-spacing: 0.01em !important;
}

/* ══════════════════════════════════════
   PREDICT BUTTON
══════════════════════════════════════ */
.stButton > button {
    width: 100% !important;
    padding: 1.1rem 2.5rem !important;
    font-family: 'Outfit', sans-serif !important;
    font-size: 1.1rem !important;
    font-weight: 700 !important;
    letter-spacing: 0.08em !important;
    color: #fff !important;
    background: linear-gradient(135deg, #be185d 0%, #6d28d9 100%) !important;
    border: none !important;
    border-radius: 18px !important;
    cursor: pointer !important;
    position: relative !important;
    overflow: hidden !important;
    transition: transform 0.25s, box-shadow 0.25s !important;
    box-shadow: 0 10px 40px rgba(190,24,93,0.40), 0 3px 12px rgba(0,0,0,0.50) !important;
    text-transform: uppercase !important;
}
.stButton > button:hover {
    transform: translateY(-3px) scale(1.01) !important;
    box-shadow: 0 18px 50px rgba(190,24,93,0.55), 0 6px 20px rgba(0,0,0,0.50) !important;
    background: linear-gradient(135deg, #db2777 0%, #7c3aed 100%) !important;
}
.stButton > button:active { transform: translateY(0) scale(0.99) !important; }

/* ripple pseudo */
.stButton > button::after {
    content: '';
    position: absolute;
    inset: 0;
    background: linear-gradient(135deg, rgba(255,255,255,0.08) 0%, transparent 60%);
    border-radius: inherit;
}

/* ══════════════════════════════════════
   RESULT BOX
══════════════════════════════════════ */
.result-wrap {
    border-radius: 24px;
    padding: 2.8rem 2.2rem 2.2rem;
    text-align: center;
    position: relative;
    overflow: hidden;
    animation: zoomIn 0.6s cubic-bezier(.22,1.4,.36,1) both;
}
.result-wrap.malignant {
    background: linear-gradient(145deg, rgba(190,18,60,0.22), rgba(127,29,29,0.28));
    border: 1.5px solid rgba(251,113,133,0.45);
    box-shadow: 0 0 80px rgba(190,18,60,0.20), inset 0 1px 0 rgba(255,255,255,0.06);
}
.result-wrap.benign {
    background: linear-gradient(145deg, rgba(16,185,129,0.20), rgba(5,78,50,0.28));
    border: 1.5px solid rgba(52,211,153,0.45);
    box-shadow: 0 0 80px rgba(16,185,129,0.18), inset 0 1px 0 rgba(255,255,255,0.06);
}
.result-glow-orb {
    position: absolute;
    top: -60px; left: 50%;
    transform: translateX(-50%);
    width: 200px; height: 200px;
    border-radius: 50%;
    filter: blur(60px);
    opacity: 0.35;
    pointer-events: none;
}
.result-wrap.malignant .result-glow-orb { background: #be185d; }
.result-wrap.benign    .result-glow-orb { background: #10b981; }

.result-icon { font-size: 4rem; line-height: 1; margin-bottom: 0.7rem; display: block; }
.result-eyebrow {
    font-family: 'Space Mono', monospace;
    font-size: 0.65rem;
    letter-spacing: 0.3em;
    text-transform: uppercase;
    opacity: 0.6;
    margin-bottom: 0.4rem;
}
.result-verdict {
    font-family: 'Cormorant Garamond', serif;
    font-size: 2.8rem;
    font-weight: 800;
    line-height: 1;
    margin-bottom: 0.3rem;
}
.result-wrap.malignant .result-verdict { color: #fda4af; }
.result-wrap.benign    .result-verdict { color: #6ee7b7; }

.result-desc {
    font-size: 0.92rem;
    font-weight: 300;
    color: rgba(220,210,245,0.65);
    line-height: 1.65;
    margin-top: 0.8rem;
    max-width: 380px;
    margin-left: auto; margin-right: auto;
}

/* confidence bar */
.conf-wrap { margin-top: 1.5rem; }
.conf-meta {
    display: flex;
    justify-content: space-between;
    font-family: 'Space Mono', monospace;
    font-size: 0.68rem;
    color: rgba(200,190,230,0.55);
    margin-bottom: 0.5rem;
    letter-spacing: 0.08em;
}
.conf-track {
    background: rgba(255,255,255,0.08);
    border-radius: 100px;
    height: 7px;
    overflow: hidden;
}
.conf-fill {
    height: 100%;
    border-radius: 100px;
    animation: growFill 1.3s cubic-bezier(.22,1,.36,1) both;
    animation-delay: 0.3s;
}
.result-wrap.malignant .conf-fill { background: linear-gradient(90deg, #be185d, #fb7185); }
.result-wrap.benign    .conf-fill { background: linear-gradient(90deg, #059669, #34d399); }
@keyframes growFill { from { width: 0 !important; } }

/* ══════════════════════════════════════
   DISCLAIMER
══════════════════════════════════════ */
.disclaimer {
    background: rgba(251,191,36,0.06);
    border: 1px solid rgba(251,191,36,0.18);
    border-radius: 14px;
    padding: 0.9rem 1.2rem;
    font-size: 0.78rem;
    font-weight: 400;
    color: rgba(253,224,71,0.75);
    line-height: 1.65;
    margin-top: 1.6rem;
}

/* ══════════════════════════════════════
   TABS
══════════════════════════════════════ */
[data-testid="stTabs"] [role="tablist"] {
    background: rgba(255,255,255,0.04) !important;
    border-radius: 14px !important;
    padding: 5px !important;
    gap: 4px !important;
    border-bottom: none !important;
    margin-bottom: 0 !important;
}
[data-testid="stTabs"] button[role="tab"] {
    font-family: 'Outfit', sans-serif !important;
    font-size: 0.84rem !important;
    font-weight: 500 !important;
    color: rgba(200,190,230,0.60) !important;
    border-radius: 10px !important;
    padding: 0.5rem 1.3rem !important;
    border: none !important;
    background: transparent !important;
    transition: all 0.2s !important;
}
[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
    background: linear-gradient(135deg, rgba(190,24,93,0.40), rgba(109,40,217,0.40)) !important;
    color: #fda4cf !important;
}
[data-testid="stTabs"] [role="tabpanel"] { padding-top: 1.5rem !important; }

/* ══════════════════════════════════════
   KEYFRAMES
══════════════════════════════════════ */
@keyframes fadeDown {
    from { opacity: 0; transform: translateY(-18px); }
    to   { opacity: 1; transform: translateY(0); }
}
@keyframes fadeUp {
    from { opacity: 0; transform: translateY(18px); }
    to   { opacity: 1; transform: translateY(0); }
}
@keyframes zoomIn {
    from { opacity: 0; transform: scale(0.88); }
    to   { opacity: 1; transform: scale(1); }
}

/* ══════════════════════════════════════
   MISC
══════════════════════════════════════ */
hr { border-color: rgba(255,255,255,0.07) !important; }
[data-testid="stSpinner"] { color: #f472b6 !important; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  HERO
# ─────────────────────────────────────────────
st.markdown("""
<div class="hero">
    <div class="hero-pill">AI · Clinical Intelligence · v2.0</div>
    <div class="hero-title">OncoDx</div>
    <div class="hero-title" style="font-size:clamp(1.4rem,3vw,2.4rem); -webkit-text-fill-color: rgba(210,190,255,0.70); margin-top:-0.2rem;">
        Breast Cancer Prediction System
    </div>
    <div class="hero-sub">Enter 30 cytological features to receive an AI-assisted diagnostic prediction</div>
    <div class="hero-rule">
        <div class="hero-rule-line"></div>
        <div class="hero-rule-diamond"></div>
        <div class="hero-rule-line r"></div>
    </div>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  STATS ROW
# ─────────────────────────────────────────────
st.markdown("""
<div class="stats-row">
    <div class="stat-card">
        <div class="stat-num">30</div>
        <div class="stat-label">Input Features</div>
    </div>
    <div class="stat-card">
        <div class="stat-num">96%+</div>
        <div class="stat-label">Model Accuracy</div>
    </div>
    <div class="stat-card">
        <div class="stat-num">LR</div>
        <div class="stat-label">Algorithm</div>
    </div>
    <div class="stat-card">
        <div class="stat-num">2</div>
        <div class="stat-label">Outcome Classes</div>
    </div>
    <div class="stat-card">
        <div class="stat-num">569</div>
        <div class="stat-label">Training Samples</div>
    </div>
</div>
""", unsafe_allow_html=True)

st.markdown("<hr>", unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  HELPER – input grid inside a group card
# ─────────────────────────────────────────────
FEATURE_META = {
    # mean
    'radius_mean':            ('Radius Mean',           0.0, 30.0,  14.13),
    'texture_mean':           ('Texture Mean',          0.0, 40.0,  19.29),
    'perimeter_mean':         ('Perimeter Mean',        0.0,200.0,  91.97),
    'area_mean':              ('Area Mean',             0.0,2500.0, 654.89),
    'smoothness_mean':        ('Smoothness Mean',       0.0, 0.2,    0.096),
    'compactness_mean':       ('Compactness Mean',      0.0, 0.4,    0.104),
    'concavity_mean':         ('Concavity Mean',        0.0, 0.5,    0.089),
    'concave points_mean':    ('Concave Points Mean',   0.0, 0.2,    0.049),
    'symmetry_mean':          ('Symmetry Mean',         0.0, 0.4,    0.181),
    'fractal_dimension_mean': ('Fractal Dim. Mean',     0.0, 0.1,    0.063),
    # se
    'radius_se':              ('Radius SE',             0.0, 3.0,    0.405),
    'texture_se':             ('Texture SE',            0.0, 5.0,    1.217),
    'perimeter_se':           ('Perimeter SE',          0.0,22.0,    2.866),
    'area_se':                ('Area SE',               0.0,550.0,  40.34),
    'smoothness_se':          ('Smoothness SE',         0.0, 0.03,   0.007),
    'compactness_se':         ('Compactness SE',        0.0, 0.14,   0.025),
    'concavity_se':           ('Concavity SE',          0.0, 0.4,    0.032),
    'concave points_se':      ('Concave Points SE',     0.0, 0.06,   0.012),
    'symmetry_se':            ('Symmetry SE',           0.0, 0.08,   0.021),
    'fractal_dimension_se':   ('Fractal Dim. SE',       0.0, 0.03,   0.004),
    # worst
    'radius_worst':           ('Radius Worst',          0.0, 40.0,  16.27),
    'texture_worst':          ('Texture Worst',         0.0, 50.0,  25.68),
    'perimeter_worst':        ('Perimeter Worst',       0.0,260.0, 107.26),
    'area_worst':             ('Area Worst',            0.0,4300.0, 880.58),
    'smoothness_worst':       ('Smoothness Worst',      0.0, 0.25,   0.132),
    'compactness_worst':      ('Compactness Worst',     0.0, 1.1,    0.254),
    'concavity_worst':        ('Concavity Worst',       0.0, 1.3,    0.272),
    'concave points_worst':   ('Concave Points Worst',  0.0, 0.3,    0.115),
    'symmetry_worst':         ('Symmetry Worst',        0.0, 0.7,    0.290),
    'fractal_dimension_worst':('Fractal Dim. Worst',    0.0, 0.22,   0.084),
}

GROUPS = {
    'mean': {
        'label':   '📐  Mean Values',
        'css':     'mean',
        'icon':    '📐',
        'eyebrow': 'GROUP A',
        'fields':  [k for k in FEATURE_META if k.endswith('_mean')],
    },
    'se': {
        'label':   '📏  Standard Error',
        'css':     'se',
        'icon':    '📏',
        'eyebrow': 'GROUP B',
        'fields':  [k for k in FEATURE_META if k.endswith('_se')],
    },
    'worst': {
        'label':   '⚠️  Worst Values',
        'css':     'worst',
        'icon':    '⚠️',
        'eyebrow': 'GROUP C',
        'fields':  [k for k in FEATURE_META if k.endswith('_worst')],
    },
}

# ─────────────────────────────────────────────
#  TWO-COLUMN LAYOUT
# ─────────────────────────────────────────────
left_col, right_col = st.columns([3, 2], gap="large")

collected_values: dict = {}   # will be filled by tabs

with left_col:
    st.markdown('<div class="sec-eyebrow">Input Panel</div>', unsafe_allow_html=True)
    st.markdown('<div class="sec-heading">Enter Cytological Features</div>', unsafe_allow_html=True)

    tab_mean, tab_se, tab_worst = st.tabs([
        "📐  Mean Values",
        "📏  Standard Error",
        "⚠️  Worst Values",
    ])

    for tab, gkey in zip([tab_mean, tab_se, tab_worst], ['mean', 'se', 'worst']):
        g = GROUPS[gkey]
        with tab:
            st.markdown(f"""
            <div class="group-card {g['css']}">
                <div class="group-title">
                    <div class="group-icon {g['css']}">{g['icon']}</div>
                    {g['label']} &nbsp;<span style="font-family:'Space Mono',monospace;font-size:0.65rem;
                    color:rgba(180,170,220,0.45);font-weight:400;">· {len(g['fields'])} features</span>
                </div>
            </div>
            """, unsafe_allow_html=True)

            pairs = list(zip(g['fields'][::2], g['fields'][1::2]))
            if len(g['fields']) % 2:
                pairs.append((g['fields'][-1], None))

            for f1, f2 in pairs:
                c1, c2 = st.columns(2, gap="medium")
                meta1 = FEATURE_META[f1]
                val1 = c1.number_input(
                    meta1[0],
                    min_value=float(meta1[1]),
                    max_value=float(meta1[2]),
                    value=float(meta1[3]),
                    step=float(meta1[2] - meta1[1]) / 1000,
                    format="%.5f",
                    key=f1,
                )
                collected_values[f1] = val1
                if f2:
                    meta2 = FEATURE_META[f2]
                    val2 = c2.number_input(
                        meta2[0],
                        min_value=float(meta2[1]),
                        max_value=float(meta2[2]),
                        value=float(meta2[3]),
                        step=float(meta2[2] - meta2[1]) / 1000,
                        format="%.5f",
                        key=f2,
                    )
                    collected_values[f2] = val2

# ─────────────────────────────────────────────
#  RIGHT COLUMN  –  Predict & Result
# ─────────────────────────────────────────────
with right_col:
    st.markdown('<div class="sec-eyebrow">Prediction Engine</div>', unsafe_allow_html=True)
    st.markdown('<div class="sec-heading">AI Diagnostic Result</div>', unsafe_allow_html=True)

    # ── Info card before prediction ──
    st.markdown("""
    <div style="background:rgba(255,255,255,0.03);border:1px solid rgba(255,255,255,0.07);
                border-radius:20px;padding:1.6rem;margin-bottom:1.4rem;animation:fadeUp 0.7s ease both;">
        <div style="font-size:2.6rem;text-align:center;margin-bottom:0.8rem;
                    animation:pulse 2.5s ease-in-out infinite;">🔬</div>
        <div style="font-family:'Cormorant Garamond',serif;font-size:1.25rem;font-weight:700;
                    color:#f0eaff;text-align:center;margin-bottom:0.6rem;">
            Logistic Regression Model
        </div>
        <div style="font-size:0.83rem;color:rgba(200,190,230,0.55);text-align:center;
                    line-height:1.7;">
            Trained on the <strong style="color:rgba(200,190,230,0.80);">Wisconsin Breast Cancer Dataset</strong>.
            Fill all 30 features across the three groups, then press <em>Predict</em>.
        </div>
        <div style="display:flex;gap:0.7rem;margin-top:1.2rem;justify-content:center;flex-wrap:wrap;">
            <span style="background:rgba(16,185,129,0.15);border:1px solid rgba(52,211,153,0.30);
                         border-radius:100px;padding:0.28rem 0.9rem;font-size:0.73rem;
                         font-family:'Space Mono',monospace;color:#6ee7b7;">● Benign</span>
            <span style="background:rgba(190,24,93,0.15);border:1px solid rgba(251,113,133,0.30);
                         border-radius:100px;padding:0.28rem 0.9rem;font-size:0.73rem;
                         font-family:'Space Mono',monospace;color:#fda4af;">● Malignant</span>
        </div>
    </div>
    <style>@keyframes pulse{0%,100%{transform:scale(1)}50%{transform:scale(1.1)}}</style>
    """, unsafe_allow_html=True)

    predict_btn = st.button("🔬  RUN PREDICTION", key="predict_btn", use_container_width=True)

    if predict_btn:
        # build input array in correct column order
        input_vals = np.array([[collected_values.get(col, 0.0) for col in feature_columns]])

        with st.spinner("Analysing features…"):
            time.sleep(0.8)   # brief dramatic pause

        prediction  = model.predict(input_vals)[0]          # 1=Benign, 0=Malignant
        proba       = model.predict_proba(input_vals)[0]     # [P(malignant), P(benign)]

        is_benign   = (prediction == 1)
        confidence  = proba[1] if is_benign else proba[0]
        conf_pct    = round(confidence * 100, 1)

        if is_benign:
            html = f"""
            <div class="result-wrap benign">
                <div class="result-glow-orb"></div>
                <span class="result-icon">✅</span>
                <div class="result-eyebrow">Prediction Result</div>
                <div class="result-verdict">Benign</div>
                <div style="font-family:'Space Mono',monospace;font-size:0.68rem;
                            letter-spacing:0.2em;color:rgba(110,231,183,0.70);margin-top:0.3rem;">
                    NON-CANCEROUS TISSUE INDICATED
                </div>
                <div class="result-desc">
                    The model predicts the tumor is <strong>benign</strong>.
                    Benign tumors are non-cancerous and typically do not invade
                    nearby tissue or spread. Always confirm with a licensed physician.
                </div>
                <div class="conf-wrap">
                    <div class="conf-meta">
                        <span>Confidence Score</span>
                        <span>{conf_pct}%</span>
                    </div>
                    <div class="conf-track">
                        <div class="conf-fill" style="width:{conf_pct}%;"></div>
                    </div>
                </div>
            </div>
            """
        else:
            html = f"""
            <div class="result-wrap malignant">
                <div class="result-glow-orb"></div>
                <span class="result-icon">⚠️</span>
                <div class="result-eyebrow">Prediction Result</div>
                <div class="result-verdict">Malignant</div>
                <div style="font-family:'Space Mono',monospace;font-size:0.68rem;
                            letter-spacing:0.2em;color:rgba(253,164,175,0.70);margin-top:0.3rem;">
                    CANCEROUS TISSUE INDICATED
                </div>
                <div class="result-desc">
                    The model predicts the tumor is <strong>malignant</strong>.
                    Malignant tumors are cancerous and may invade nearby tissue.
                    Immediate consultation with an oncologist is strongly advised.
                </div>
                <div class="conf-wrap">
                    <div class="conf-meta">
                        <span>Confidence Score</span>
                        <span>{conf_pct}%</span>
                    </div>
                    <div class="conf-track">
                        <div class="conf-fill" style="width:{conf_pct}%;"></div>
                    </div>
                </div>
            </div>
            """

        st.markdown(html, unsafe_allow_html=True)

        # prob breakdown
        st.markdown("<br>", unsafe_allow_html=True)
        c1b, c2b = st.columns(2, gap="small")
        c1b.metric("P(Benign)",    f"{proba[1]*100:.1f}%")
        c2b.metric("P(Malignant)", f"{proba[0]*100:.1f}%")

    # ── Disclaimer ──
    st.markdown("""
    <div class="disclaimer">
        ⚠️ <strong>Medical Disclaimer:</strong> This tool is intended for educational and
        research purposes only. It is <em>not</em> a substitute for professional medical
        advice, diagnosis, or treatment. Always seek the guidance of a qualified healthcare
        provider with any questions you may have regarding a medical condition.
    </div>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  FOOTER
# ─────────────────────────────────────────────
st.markdown("<br><hr>", unsafe_allow_html=True)
st.markdown("""
<div style="text-align:center;padding:1rem 0 0.5rem;
            font-family:'Space Mono',monospace;font-size:0.62rem;
            letter-spacing:0.18em;color:rgba(180,170,220,0.30);text-transform:uppercase;">
    OncoDx · Breast Cancer Prediction · Powered by Logistic Regression &amp; Streamlit
</div>
""", unsafe_allow_html=True)