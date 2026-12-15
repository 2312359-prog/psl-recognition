import os, urllib.request
import numpy as np, cv2, joblib, streamlit as st
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from PIL import Image, ImageOps

st.set_page_config(page_title="PSL Recognition", page_icon="🤟", layout="centered")

TASK_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
TASK_FILE = "hand_landmarker.task"
MODEL_FILE = "psl_model_v2.pkl"

# Urdu display text (please verify each one with your teacher / a PSL signer)
URDU = {"Alif": "ا", "Bay": "ب", "Laam": "ل", "Wao": "و", "Hamza": "ء", "Kaaf": "ک",
        "Hay": "ح", "Fay": "ف", "Allah": "اللہ", "Kab": "کب", "Iski": "اس کی", "Samjhna": "سمجھنا"}

CONN = [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),(5,9),(9,10),(10,11),(11,12),
        (9,13),(13,14),(14,15),(15,16),(13,17),(17,18),(18,19),(19,20),(0,17)]

def feat(P):
    P = P.reshape(-1, 21, 3)[:, :, :2].copy()
    P -= P[:, 0:1, :]
    L = np.linalg.norm(P[:, 9, :], axis=1)[:, None, None]
    P /= np.maximum(L, 1e-6)
    return P.reshape(-1, 42)

@st.cache_resource
def load_all():
    if not os.path.exists(TASK_FILE):
        urllib.request.urlretrieve(TASK_URL, TASK_FILE)
    opts = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=TASK_FILE),
        num_hands=1, min_hand_detection_confidence=0.5)
    detector = vision.HandLandmarker.create_from_options(opts)
    bundle = joblib.load(MODEL_FILE)
    return detector, bundle["model"]

detector, model = load_all()

def run(rgb, aspect_fix, mirror):
    h, w = rgb.shape[:2]
    res = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
    if not res.hand_landmarks:
        return None, None, rgb
    P = np.array([[p.x, p.y, p.z] for p in res.hand_landmarks[0]])
    Q = P.copy()
    if aspect_fix:
        Q[:, 0] *= (w / h) / (4 / 3)
    if mirror:
        Q[:, 0] *= -1
    probs = model.predict_proba(feat(Q))[0]
    order = np.argsort(probs)[::-1][:3]
    top = [(str(model.classes_[i]), float(probs[i])) for i in order]
    out = rgb.copy()
    pts = [(int(p[0] * w), int(p[1] * h)) for p in P]
    for a, b in CONN:
        cv2.line(out, pts[a], pts[b], (0, 200, 0), max(2, w // 300))
    for x, y in pts:
        cv2.circle(out, (x, y), max(3, w // 200), (255, 0, 0), -1)
    return top, P, out

st.title("🤟 Pakistan Sign Language Recognition")
st.write("This demo recognises **12 selected PSL signs** (not the whole language) from a single hand image, "
         "using MediaPipe hand landmarks and an SVM classifier.")

with st.sidebar:
    st.header("How to use")
    st.markdown("1. Show **one hand** clearly to the camera.\n"
                "2. Keep good light and a plain background.\n"
                "3. Hold the sign and take the photo.\n"
                "4. Read the result and the confidence score.")
    st.header("Settings")
    thresh = st.slider("Confidence threshold", 0.3, 0.95, 0.60, 0.05)
    aspect_fix = st.checkbox("Convert to 4:3 shape (try both)", value=True)
    mirror = st.checkbox("Mirror the hand (try if results look wrong)", value=False)
    st.header("Signs this model knows")
    st.write(", ".join(f"{k} ({v})" for k, v in URDU.items()))

tab1, tab2 = st.tabs(["📷 Camera", "🖼️ Upload image"])
img = None
with tab1:
    shot = st.camera_input("Take a photo of your hand sign")
    if shot is not None:
        img = shot
with tab2:
    up = st.file_uploader("Or upload a photo", type=["jpg", "jpeg", "png"])
    if up is not None:
        img = up

if img is not None:
    rgb = np.array(ImageOps.exif_transpose(Image.open(img)).convert("RGB"))
    top, P, shown = run(rgb, aspect_fix, mirror)
    st.image(shown, caption="Detected hand landmarks", use_container_width=True)
    if top is None:
        st.warning("No hand detected. Move your hand closer, use better light and try again.")
    else:
        label, conf = top[0]
        if conf < thresh:
            st.info(f"Unknown gesture (best guess {label} at only {conf:.0%}, below the {thresh:.0%} threshold).")
        else:
            st.markdown(f"<div style='text-align:center;font-size:64px'>{URDU.get(label, '')}</div>", unsafe_allow_html=True)
            st.success(f"Recognised sign: **{label}**")
        st.progress(min(conf, 1.0), text=f"Confidence: {conf:.0%}")
        st.table({"Sign": [t[0] for t in top], "Confidence": [f"{t[1]:.0%}" for t in top]})

st.caption("Limitation: trained on 12 signs from a public dataset with little variety. Accuracy on new people or cameras can be lower.")
