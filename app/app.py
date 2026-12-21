"""Premium Streamlit interface for the trained MNIST digit classifier."""

from pathlib import Path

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
    :root { --ink:#f4f2ff; --muted:#a7a3bd; --purple:#a78bfa; --violet:#7c3aed; }
    .stApp { background: radial-gradient(ellipse at 50% -18%, #4c1d95 0, #241244 34%, #101225 72%); color:var(--ink); }
    [data-testid="stHeader"] { background:transparent; }
    [data-testid="stMainBlockContainer"] { max-width:1120px; padding-top:3.2rem; padding-bottom:3rem; }
    html, body, [class*="css"] { font-family:'DM Sans', sans-serif; }
    h1,h2,h3 { font-family:'Space Grotesk', sans-serif !important; color:var(--ink) !important; }
    .hero { text-align:center; padding:1rem 0 2rem; }
    .eyebrow { display:inline-block; padding:.42rem .85rem; border:1px solid #ffffff20; border-radius:999px; color:#d7c7ff; background:#ffffff0a; font-size:.75rem; letter-spacing:.12em; text-transform:uppercase; }
    .hero h1 { font-size:clamp(2.2rem,5vw,3.55rem); letter-spacing:-.045em; margin:.9rem 0 .45rem; }
    .hero p { color:#c5bfd8; font-size:1.08rem; margin:0; }
    .section-label { color:#d9d3ed; font-size:.88rem; font-weight:600; margin:0 0 .8rem .15rem; }
    div[data-testid="stCanvas"] { margin:auto; }
    div[data-testid="stCanvas"] canvas { border-radius:18px; box-shadow:0 18px 55px #05051080; }
    .stButton button { border-radius:13px; min-height:3rem; font-weight:700; transition:all .18s ease; }
    div[data-testid="stHorizontalBlock"] .stButton button[kind="primary"] { background:linear-gradient(110deg,#8b5cf6,#6d28d9); border:1px solid #c4b5fd55; color:white; box-shadow:0 8px 25px #7c3aed50; }
    div[data-testid="stHorizontalBlock"] .stButton button[kind="primary"]:hover { transform:translateY(-1px); box-shadow:0 12px 30px #7c3aed70; }
    div[data-testid="stHorizontalBlock"] .stButton button:not([kind="primary"]) { background:#ffffff0b; border:1px solid #ffffff20; color:#e7e2f5; }
    .result-card { background:linear-gradient(145deg,#ffffff12,#ffffff06); border:1px solid #ffffff1b; border-radius:22px; padding:1.5rem 1.65rem; box-shadow:0 18px 45px #05051035; }
    .result-label { color:#bdb6d1; text-transform:uppercase; letter-spacing:.12em; font-size:.72rem; font-weight:700; }
    .result-digit { font:600 5rem/1 'Space Grotesk',sans-serif; color:white; margin:.45rem 0 .35rem; text-shadow:0 0 35px #a78bfa90; }
    .result-confidence { color:#ded9ec; font-size:.96rem; }
    .result-confidence strong { color:#c4b5fd; }
    .stProgress > div > div > div > div { background:linear-gradient(90deg,#a78bfa,#7c3aed); }
    .info-card { background:#ffffff08; border:1px solid #ffffff14; border-radius:17px; padding:1rem 1.15rem; color:#c5bfd8; line-height:1.65; font-size:.9rem; }
    .info-card strong { color:#eee9ff; }
    .section-title { font-size:1.25rem; margin:2.7rem 0 1rem; letter-spacing:-.025em; }
    .step-card,.tech-card,.architecture-card { height:100%; background:linear-gradient(145deg,#ffffff0d,#ffffff05); border:1px solid #ffffff16; border-radius:16px; padding:1rem 1.05rem; color:#c5bfd8; line-height:1.55; }
    .step-number { color:#c4b5fd; font:600 1.25rem 'Space Grotesk',sans-serif; margin-bottom:.35rem; }
    .step-card strong,.architecture-card strong { color:#f0ebff; display:block; margin-bottom:.22rem; }
    .tech-card { min-height:74px; display:flex; align-items:center; gap:.65rem; color:#eee9ff; font-weight:600; }
    .tech-icon { color:#c4b5fd; font-size:1.15rem; }
    .site-footer { border-top:1px solid #ffffff16; margin-top:3rem; padding:1.25rem 0 .2rem; text-align:center; color:#aaa3bf; font-size:.82rem; }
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
    """Convert black-on-white canvas pixels to normalized MNIST input."""
    image = Image.fromarray(rgba.astype(np.uint8), mode="RGBA").convert("L")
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

left, center, right = st.columns([1, 1.4, 1])
with center:
    st.markdown('<div class="section-label">Zone de dessin · chiffres de 0 à 9</div>', unsafe_allow_html=True)
    canvas_result = st_canvas(
        fill_color="rgba(255, 255, 255, 0)",
        stroke_width=18,
        stroke_color="#111827",
        background_color="#FFFFFF",
        height=340,
        width=340,
        drawing_mode="freedraw",
        key=f"digit_canvas_{st.session_state.canvas_version}",
        return_image_data=True,
    )

    predict_col, clear_col = st.columns([1.5, 1])
    with predict_col:
        predict_clicked = st.button("✦  Prédire le chiffre", type="primary", use_container_width=True)
    with clear_col:
        clear_clicked = st.button("Effacer", use_container_width=True)

    if clear_clicked:
        st.session_state.canvas_version += 1
        st.session_state.pop("digit_prediction", None)
        st.rerun()

    if predict_clicked:
        if canvas_result.image_data is None:
            st.info("Dessinez d'abord un chiffre dans la zone de dessin.")
        else:
            tensor = preprocess_canvas(canvas_result.image_data)
            if tensor is None:
                st.info("La zone de dessin est vide. Dessinez un chiffre puis réessayez.")
            else:
                try:
                    scores = np.asarray(model.predict(tensor, verbose=0))[0]
                    digit = int(np.argmax(scores))
                    st.session_state.digit_prediction = (digit, float(scores[digit]))
                except Exception:
                    st.error("La prédiction n'a pas abouti. Essayez de dessiner le chiffre à nouveau.")

    if "digit_prediction" in st.session_state:
        digit, confidence = st.session_state.digit_prediction
        st.markdown(
            '<div class="result-card">'
            '<div class="result-label">Chiffre détecté</div>'
            f'<div class="result-digit">{digit}</div>'
            f'<div class="result-confidence">Niveau de confiance &nbsp;<strong>{confidence:.1%}</strong></div>'
            '</div>',
            unsafe_allow_html=True,
        )
        st.progress(confidence)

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
