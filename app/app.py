"""Premium Streamlit interface for the trained MNIST digit classifier."""

from pathlib import Path
import time

import numpy as np
import streamlit as st
from PIL import Image, ImageOps
from streamlit_drawable_canvas import st_canvas
from tensorflow.keras.models import load_model


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "handwritten_digit_model.keras"


st.set_page_config(
    page_title="Reconnaissance intelligente des chiffres manuscrits",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@400;500;600;700&display=swap');
    :root { --page:#0D1728; --surface:#14243A; --card:#192D46; --blue:#367FB5; --cyan:#55C9E0; --text:#F1F6FC; --muted:#A9BCD0; --border:#29435E; }
    .stApp { background:radial-gradient(ellipse at 52% -30%,#172b45 0,#0D1728 58%); color:var(--text); }
    [data-testid="stHeader"] { background:#0D1728; }
    [data-testid="stMainBlockContainer"] { max-width:1180px; padding-top:1.1rem; padding-bottom:1.6rem; }
    html, body, [class*="css"] { font-family:'DM Sans', sans-serif; }
    h1,h2,h3 { font-family:'Space Grotesk', sans-serif !important; color:var(--text) !important; }
    .hero { text-align:center; padding:.35rem 0 .8rem; }
    .eyebrow { display:inline-block; padding:.4rem .82rem; border:1px solid var(--border); border-radius:999px; color:var(--muted); background:#14243A; font-size:.75rem; letter-spacing:.12em; text-transform:uppercase; }
    .hero h1 { font-size:clamp(2rem,4vw,2.8rem); letter-spacing:-.045em; margin:.45rem 0 .3rem; }
    .hero p { color:var(--muted); font-size:1.03rem; margin:0; }
    .section-label { color:var(--muted); font-size:.86rem; font-weight:600; margin:0 0 .55rem .15rem; }
    .st-key-drawing_panel { width:280px; max-width:100%; margin:0 auto; padding:.85rem; border:1px solid var(--border); border-radius:20px; background:var(--surface); box-shadow:0 16px 38px #03091455; }
    div[data-testid="stCanvas"] { margin:0 auto; }
    div[data-testid="stCanvas"] canvas { display:block; border-radius:14px; box-shadow:0 8px 22px #03091455; }
    .st-key-canvas_controls { width:280px; max-width:100%; margin:.55rem auto 0; }
    .st-key-canvas_controls div[data-testid="stHorizontalBlock"] { gap:.55rem; }
    .st-key-canvas_controls div[data-testid="column"] { min-width:0; }
    .st-key-canvas_controls [data-testid="stButton"] { width:100%; }
    .st-key-canvas_controls button { width:100%; min-height:2.45rem; height:2.45rem; padding:.35rem .5rem; display:flex; align-items:center; justify-content:center; border-radius:10px; font-size:.82rem; line-height:1; font-weight:650; white-space:nowrap; }
    .st-key-canvas_controls button[kind="primary"] { background:linear-gradient(115deg,#367FB5,#2F719F); border:1px solid #438fbe; color:#F1F6FC; box-shadow:0 5px 14px #367fb533; }
    .st-key-canvas_controls button[kind="primary"]:hover { background:#438fbe; border-color:var(--cyan); }
    .st-key-canvas_controls button:not([kind="primary"]) { background:#0D1728; border:1px solid var(--border); color:var(--muted); }
    .st-key-canvas_controls button:not([kind="primary"]):hover { border-color:var(--blue); color:var(--text); background:#14243A; }
    .result-card { position:relative; overflow:hidden; width:100%; min-height:440px; box-sizing:border-box; margin:0 auto 1rem; padding:1.25rem clamp(1.1rem,2.4vw,2rem); border:1px solid var(--border); border-radius:22px; background:linear-gradient(145deg,#192D46,#172941); box-shadow:0 18px 46px #03091455,0 0 28px #367fb512; }
    .result-card::before { content:''; position:absolute; width:320px; height:320px; left:50%; top:76px; transform:translateX(-50%); pointer-events:none; border-radius:50%; background:radial-gradient(circle,#367fb51c 0%,#55c9e008 43%,#192d4600 72%); }
    .result-topline { position:relative; display:flex; align-items:center; justify-content:space-between; gap:1rem; padding-bottom:.95rem; border-bottom:1px solid var(--border); }
    .result-brand { color:var(--text); font:700 .8rem 'Space Grotesk',sans-serif; letter-spacing:.16em; }
    .result-brand span { color:var(--cyan); }
    .result-status { display:flex; align-items:center; gap:.5rem; color:var(--muted); font-size:.8rem; white-space:nowrap; }
    .result-status-dot { width:8px; height:8px; border-radius:50%; background:var(--cyan); box-shadow:0 0 0 4px #55c9e01c; }
    .result-main { position:relative; display:flex; flex-direction:column; align-items:center; gap:.7rem; padding:1.05rem 0 1rem; }
    .result-side-label { color:var(--muted); font-size:.72rem; font-weight:700; letter-spacing:.16em; text-transform:uppercase; white-space:nowrap; }
    .result-digit-wrap { position:relative; text-align:center; z-index:1; }
    .result-digit { color:var(--text); font:600 clamp(7.8rem,12vw,9.4rem)/.9 'Space Grotesk',sans-serif; letter-spacing:-.06em; text-shadow:0 0 30px #55c9e02b; }
    .result-name { margin-top:.5rem; color:var(--cyan); font:700 .9rem 'Space Grotesk',sans-serif; letter-spacing:.24em; }
    .neural-visual { position:absolute; right:clamp(.2rem,5vw,4rem); top:50%; transform:translateY(-50%); display:flex; align-items:center; opacity:.6; }
    .neural-visual svg { width:min(17vw,150px); min-width:95px; height:auto; }
    .confidence-panel { width:100%; box-sizing:border-box; display:flex; align-items:center; justify-content:space-between; gap:1rem; padding:.8rem 1rem; border:1px solid var(--border); border-radius:14px; background:#14243A; }
    .confidence-value { color:var(--text); font:600 clamp(1.55rem,3vw,2rem)/1 'Space Grotesk',sans-serif; white-space:nowrap; }
    .confidence-caption { margin-top:.34rem; color:var(--muted); font-size:.76rem; }
    .result-progress { position:relative; width:100%; }
    .result-progress-label { display:flex; justify-content:space-between; gap:1rem; margin-bottom:.55rem; color:var(--muted); font-size:.78rem; }
    .result-progress-label strong { color:var(--text); font-weight:600; }
    .result-track { height:10px; overflow:hidden; border:1px solid var(--border); border-radius:999px; background:#14243A; }
    .result-fill { height:100%; border-radius:inherit; background:linear-gradient(90deg,#367FB5,#55C9E0); transition:width .8s ease; }
    .analysis-card { position:relative; overflow:hidden; width:100%; min-height:440px; box-sizing:border-box; display:flex; flex-direction:column; align-items:center; justify-content:center; gap:.7rem; margin:0 auto 1rem; padding:1.4rem; border:1px solid var(--border); border-radius:22px; background:var(--card); box-shadow:0 18px 46px #03091455; text-align:center; }
    .analysis-visual { position:relative; width:180px; height:140px; display:grid; place-items:center; margin-bottom:.15rem; border:1px solid var(--border); border-radius:18px; background:var(--surface); }
    .analysis-network { width:142px; height:96px; color:var(--blue); opacity:.78; }
    .analysis-scan { position:absolute; left:14px; right:14px; top:23px; height:2px; border-radius:4px; background:var(--cyan); box-shadow:0 0 12px #62C6D988; animation:scan-pass 1.15s ease-in-out infinite alternate; }
    @keyframes scan-pass { from { transform:translateY(0); opacity:.5; } to { transform:translateY(99px); opacity:1; } }
    .analysis-title { color:var(--text); font:600 1.1rem 'Space Grotesk',sans-serif; }
    .analysis-subtitle { color:var(--muted); font-size:.82rem; }
    .analysis-progress { width:150px; height:4px; margin-top:.3rem; overflow:hidden; border-radius:999px; background:var(--border); }
    .analysis-progress::after { content:''; display:block; width:42%; height:100%; border-radius:inherit; background:var(--cyan); animation:analysis-progress 1s ease-in-out infinite alternate; }
    @keyframes analysis-progress { from { transform:translateX(-5%); } to { transform:translateX(145%); } }
    .prediction-reveal { animation:prediction-zoom .48s cubic-bezier(.2,.75,.25,1) both; }
    @keyframes prediction-zoom { from { opacity:0; transform:scale(.94); } to { opacity:1; transform:scale(1); } }
    .result-fill-animated { animation:confidence-fill .9s .12s ease-out both; }
    @keyframes confidence-fill { from { width:0; } to { width:var(--confidence-target); } }
    @media(max-width:820px) { .analysis-card { min-height:360px; } }
    .result-empty { display:flex; flex-direction:column; }
    .result-status-idle { background:var(--blue); box-shadow:0 0 0 4px #367fb51c; }
    .result-empty-content { flex:1; display:flex; flex-direction:column; align-items:center; justify-content:center; text-align:center; padding:1.5rem .5rem; }
    .result-empty-icon { display:grid; place-items:center; width:104px; height:104px; border:1px solid var(--border); border-radius:50%; background:var(--surface); color:var(--muted); font:500 4rem 'Space Grotesk',sans-serif; box-shadow:0 10px 30px #03091455; }
    .result-empty-title { margin-top:1rem; color:var(--text); font:600 1.1rem 'Space Grotesk',sans-serif; }
    .result-empty-copy { max-width:310px; margin-top:.5rem; color:var(--muted); font-size:.88rem; line-height:1.55; }
    .info-card { background:var(--card); border:1px solid var(--border); border-radius:17px; padding:1rem 1.15rem; color:var(--muted); line-height:1.65; font-size:.9rem; box-shadow:0 8px 22px #03091433; }
    .info-card strong { color:var(--text); }
    .section-title { font-size:1.25rem; margin:2.7rem 0 1rem; letter-spacing:-.025em; }
    .step-card,.tech-card,.architecture-card { height:100%; background:var(--card); border:1px solid var(--border); border-radius:16px; padding:1rem 1.05rem; color:var(--muted); line-height:1.55; box-shadow:0 8px 22px #03091433; }
    .step-number { color:var(--cyan); font:600 1.25rem 'Space Grotesk',sans-serif; margin-bottom:.35rem; }
    .step-card strong,.architecture-card strong { color:var(--text); display:block; margin-bottom:.22rem; }
    .tech-card { min-height:74px; display:flex; align-items:center; gap:.65rem; color:var(--text); font-weight:600; }
    .tech-icon { color:var(--cyan); font-size:1.15rem; }
    .site-footer { border-top:1px solid var(--border); margin-top:3rem; padding:1.25rem 0 .2rem; text-align:center; color:var(--muted); font-size:.82rem; }
    @media(max-width:820px) { .result-card { min-height:0; margin-top:1rem; } .result-main { padding:1.5rem 0; } .result-digit { font-size:clamp(8rem,24vw,10rem); } .neural-visual { right:0; top:32%; opacity:.42; } .neural-visual svg { width:82px; min-width:82px; } }
    @media(max-height:850px) and (min-width:821px) { [data-testid="stMainBlockContainer"] { padding-top:.65rem; } .hero { padding:.1rem 0 .45rem; } .hero h1 { font-size:2.2rem; } .hero p { font-size:.95rem; } .result-card,.analysis-card { min-height:390px; padding-top:1rem; padding-bottom:1rem; } .result-main { gap:.55rem; padding:.8rem 0; } .result-digit { font-size:7.6rem; } }
    @media(max-width:700px) { [data-testid="stMainBlockContainer"]{padding:1.6rem 1rem 2rem;} .hero{padding-bottom:1.4rem;} .section-title{margin-top:2rem;} .step-card,.architecture-card{margin-bottom:.65rem;} }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_model():
    """Load the existing trained model once per Streamlit process."""
    return load_model(MODEL_PATH)


def preprocess_canvas(rgba: np.ndarray) -> np.ndarray | None:
    """Composite the canvas on white, then convert it to MNIST-style input."""
    canvas = Image.fromarray(rgba.astype(np.uint8), mode="RGBA")
    white_background = Image.new("RGBA", canvas.size, color=(255, 255, 255, 255))
    image = Image.alpha_composite(white_background, canvas).convert("L")
    # The drawing UI is black ink on white; MNIST is white ink on black.
    image = ImageOps.invert(image)
    pixels = np.asarray(image)
    ys, xs = np.where(pixels > 20)
    if len(xs) == 0:
        return None

    crop = image.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
    crop.thumbnail((20, 20), Image.Resampling.LANCZOS)
    digit = Image.new("L", (28, 28), color=0)
    digit.paste(crop, ((28 - crop.width) // 2, (28 - crop.height) // 2))
    tensor = np.asarray(digit, dtype=np.float32).reshape(1, 28, 28, 1) / 255.0
    return tensor


st.markdown(
    '<div class="hero"><span class="eyebrow">✦ &nbsp; Intelligence artificielle</span>'
    '<h1>Reconnaissance intelligente des chiffres manuscrits</h1>'
    '<p>Découvrez comment l\'intelligence artificielle peut reconnaître les chiffres écrits à la main grâce au Deep Learning.</p></div>',
    unsafe_allow_html=True,
)

if not MODEL_PATH.is_file():
    st.error("Le modèle entraîné est introuvable. Vérifiez le dossier models.")
    st.stop()

try:
    model = get_model()
except Exception:
    st.error("Le modèle entraîné n'a pas pu être chargé. Vérifiez le fichier du modèle puis relancez l'application.")
    st.stop()

if "canvas_version" not in st.session_state:
    st.session_state.canvas_version = 0
if "prediction_status" not in st.session_state:
    st.session_state.prediction_status = "idle"

st.markdown('<div class="section-label">Zone de dessin · chiffres de 0 à 9</div>', unsafe_allow_html=True)
draw_col, result_col = st.columns([1, 1.15], gap="large")
with draw_col:
    with st.container(key="drawing_panel"):
        canvas_result = st_canvas(
            fill_color="rgba(255, 255, 255, 0)",
            stroke_width=18,
            stroke_color="#111827",
            background_color="#FFFFFF",
            height=280,
            width=280,
            drawing_mode="freedraw",
            key=f"digit_canvas_{st.session_state.canvas_version}",
            return_image_data=True,
        )
    
        with st.container(key="canvas_controls"):
            predict_col, clear_col = st.columns([1, 1], gap="small")
            with predict_col:
                predict_clicked = st.button("✦  Prédire le chiffre", type="primary", use_container_width=True)
            with clear_col:
                clear_clicked = st.button("Effacer", use_container_width=True)
    
        if clear_clicked:
            st.session_state.canvas_version += 1
            st.session_state.pop("digit_prediction", None)
            st.session_state.pop("processed_digit", None)
            st.session_state.prediction_status = "idle"
            st.session_state.pop("prediction_reveal", None)
            st.rerun()
    
        if predict_clicked:
            if canvas_result.image_data is None:
                st.info("Dessinez d'abord un chiffre dans la zone de dessin.")
            else:
                tensor = preprocess_canvas(canvas_result.image_data)
                if tensor is None:
                    st.info("La zone de dessin est vide. Dessinez un chiffre puis réessayez.")
                else:
                    st.session_state.processed_digit = tensor[0, :, :, 0].copy()
                    try:
                        scores = np.asarray(model.predict(tensor, verbose=0))[0]
                        digit = int(np.argmax(scores))
                        st.session_state.digit_prediction = (digit, float(scores[digit]))
                        st.session_state.prediction_status = "analyzing"
                        st.session_state.prediction_reveal = True
                    except Exception:
                        st.error("La prédiction n'a pas abouti. Essayez de dessiner le chiffre à nouveau.")
    
with result_col:
    result_slot = st.empty()
    if st.session_state.prediction_status == "analyzing":
        result_slot.markdown(
            '<div class="analysis-card">'
            '<div class="analysis-visual">'
            '<svg class="analysis-network" viewBox="0 0 180 120" fill="none" xmlns="http://www.w3.org/2000/svg">'
            '<g stroke="#3D78A8" stroke-opacity=".55" stroke-width="1.5"><path d="M24 25 78 18M24 25 78 60M24 25 78 101M24 60 78 18M24 60 78 60M24 60 78 101M24 95 78 18M24 95 78 60M24 95 78 101M78 18 132 31M78 18 132 88M78 60 132 31M78 60 132 88M78 101 132 31M78 101 132 88M132 31 158 60M132 88 158 60"/></g>'
            '<g fill="#FFFFFF" stroke="#25466D" stroke-width="2"><circle cx="24" cy="25" r="5"/><circle cx="24" cy="60" r="5"/><circle cx="24" cy="95" r="5"/><circle cx="78" cy="18" r="5"/><circle cx="78" cy="60" r="6"/><circle cx="78" cy="101" r="5"/><circle cx="132" cy="31" r="5"/><circle cx="132" cy="88" r="5"/><circle cx="158" cy="60" r="7" fill="#62C6D9"/></g></svg>'
            '<div class="analysis-scan"></div></div>'
            '<div class="analysis-title">AI is analyzing your digit...</div>'
            '<div class="analysis-subtitle">Extracting features • CNN processing</div>'
            '<div class="analysis-progress"></div></div>',
            unsafe_allow_html=True,
        )
        time.sleep(1.3)
        st.session_state.prediction_status = "completed"

    if st.session_state.prediction_status == "completed" and "digit_prediction" in st.session_state:
        digit, confidence = st.session_state.digit_prediction
        digit_names = ("ZERO", "ONE", "TWO", "THREE", "FOUR", "FIVE", "SIX", "SEVEN", "EIGHT", "NINE")
        digit_name = digit_names[digit]
        reveal_class = " prediction-reveal" if st.session_state.get("prediction_reveal", False) else ""
        result_slot.markdown(
            f'<div class="result-card{reveal_class}">'
            '<div class="result-topline"><div class="result-brand"><span>✦</span> AI VISION ANALYSIS</div>'
            '<div class="result-status"><span class="result-status-dot"></span> Prediction completed</div></div>'
            '<div class="result-main">'
            '<div class="neural-visual" aria-hidden="true"><svg viewBox="0 0 180 120" fill="none" xmlns="http://www.w3.org/2000/svg">'
            '<g stroke="#62C6D9" stroke-opacity=".5" stroke-width="1.2"><path d="M24 25 78 18M24 25 78 60M24 25 78 101M24 60 78 18M24 60 78 60M24 60 78 101M24 95 78 18M24 95 78 60M24 95 78 101M78 18 132 31M78 18 132 88M78 60 132 31M78 60 132 88M78 101 132 31M78 101 132 88M132 31 158 60M132 88 158 60"/></g>'
            '<g fill="#FFFFFF" stroke="#3D78A8" stroke-width="2"><circle cx="24" cy="25" r="5"/><circle cx="24" cy="60" r="5"/><circle cx="24" cy="95" r="5"/><circle cx="78" cy="18" r="5"/><circle cx="78" cy="60" r="6"/><circle cx="78" cy="101" r="5"/><circle cx="132" cy="31" r="5"/><circle cx="132" cy="88" r="5"/><circle cx="158" cy="60" r="7" fill="#62C6D9"/></g></svg></div>'
            '<div class="result-digit-wrap"><div class="result-side-label">PREDICTED DIGIT</div>'
            f'<div class="result-digit">{digit}</div><div class="result-name">{digit_name}</div></div>'
            f'<div class="confidence-panel"><div><div class="result-side-label">AI CONFIDENCE SCORE</div><div class="confidence-caption">Model certainty</div></div><div class="confidence-value">{confidence:.1%}</div></div>'
            '</div>'
            '<div class="result-progress">'
            '<div class="result-progress-label"><strong>Prediction confidence</strong>'
            f'<span>{confidence:.1%}</span></div><div class="result-track"><div class="result-fill result-fill-animated" style="--confidence-target:{confidence * 100:.2f}%;width:{confidence * 100:.2f}%"></div></div>'
            '</div>'
            '</div>',
            unsafe_allow_html=True,
        )
        st.session_state.prediction_reveal = False
    elif st.session_state.prediction_status == "idle":
        result_slot.markdown(
            '<div class="result-card result-empty">'
            '<div class="result-topline"><div class="result-brand"><span>✦</span> AI VISION ANALYSIS</div>'
            '<div class="result-status"><span class="result-status-dot result-status-idle"></span> En attente d\'une prédiction</div></div>'
            '<div class="result-empty-content"><div class="result-empty-icon">0</div>'
            '<div class="result-empty-title">Votre résultat apparaîtra ici</div>'
            '<div class="result-empty-copy">Dessinez un chiffre, puis sélectionnez « Prédire le chiffre ».</div></div>'
            '</div>',
            unsafe_allow_html=True,
        )

    if "processed_digit" in st.session_state:
        with st.expander("Debug — image 28 × 28 envoyée au modèle", expanded=False):
            processed_digit = st.session_state.processed_digit
            st.image(processed_digit, width=168, clamp=True, caption="Grayscale MNIST style · fond noir, chiffre blanc")
            st.caption(
                f"Shape du tenseur complet : (1, 28, 28, 1) · dtype : {processed_digit.dtype} · "
                f"plage : {processed_digit.min():.3f}–{processed_digit.max():.3f}"
            )
    
st.markdown('<h2 class="section-title">Comment utiliser l\'application ?</h2>', unsafe_allow_html=True)
steps = [
    ("01", "Dessinez", "Dessinez un chiffre entre 0 et 9 dans la zone de dessin."),
    ("02", "Lancez l'analyse", 'Cliquez sur le bouton « Prédire le chiffre ». '),
    ("03", "Consultez le résultat", "Consultez le chiffre détecté et le niveau de confiance du modèle."),
    ("04", "Recommencez", 'Utilisez « Effacer » pour effectuer une nouvelle prédiction.'),
]
step_columns = st.columns(4)
for column, (number, heading, description) in zip(step_columns, steps):
    with column:
        st.markdown(
            f'<div class="step-card"><div class="step-number">{number}</div>'
            f'<strong>{heading}</strong>{description}</div>',
            unsafe_allow_html=True,
        )

st.markdown('<h2 class="section-title">À propos du projet</h2>', unsafe_allow_html=True)
st.markdown(
    '<div class="info-card">Ce projet a pour objectif de développer un système intelligent de reconnaissance des chiffres manuscrits en utilisant les techniques du Deep Learning. Le modèle apprend à identifier les caractéristiques visuelles des chiffres à partir d\'exemples d\'entraînement.</div>',
    unsafe_allow_html=True,
)

st.markdown('<h2 class="section-title">Technologies utilisées</h2>', unsafe_allow_html=True)
technologies = ["Python", "TensorFlow / Keras", "Convolutional Neural Network (CNN)", "Dataset MNIST", "Streamlit", "NumPy"]
tech_columns = st.columns(3)
for index, technology in enumerate(technologies):
    with tech_columns[index % 3]:
        st.markdown(
            f'<div class="tech-card"><span class="tech-icon">✦</span>{technology}</div>',
            unsafe_allow_html=True,
        )

st.markdown('<h2 class="section-title">Architecture du modèle</h2>', unsafe_allow_html=True)
architecture = [
    ("Convolution", "Extraction des caractéristiques visuelles."),
    ("Max Pooling", "Réduction des dimensions des représentations."),
    ("Flatten", "Transformation des caractéristiques en vecteur."),
    ("Dense", "Classification du chiffre à partir des caractéristiques."),
    ("Softmax", "Calcul des probabilités pour les 10 classes."),
]
architecture_columns = st.columns(5)
for column, (heading, description) in zip(architecture_columns, architecture):
    with column:
        st.markdown(
            f'<div class="architecture-card"><strong>{heading}</strong>{description}</div>',
            unsafe_allow_html=True,
        )

st.markdown(
    '<div class="site-footer">Projet académique – Deep Learning | Reconnaissance des chiffres manuscrits</div>',
    unsafe_allow_html=True,
)
