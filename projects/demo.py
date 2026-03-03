import streamlit as st
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import fitz
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import inch
import pytesseract
from PIL import Image
import cv2
import numpy as np
import tempfile
import os

# ---------------- TESSERACT PATH ----------------
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="AI Intelligent Answer Evaluator",
    page_icon="🤖",
    layout="centered"
)

# ---------------- ADVANCED CSS DESIGN ----------------
st.markdown("""
<link href="https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600;700&display=swap" rel="stylesheet">

<style>
html, body, [class*="css"]  {
    font-family: 'Poppins', sans-serif;
}

.stApp {
    background: linear-gradient(-45deg, #1e3c72, #2a5298, #6a11cb, #2575fc);
    background-size: 400% 400%;
    animation: gradientBG 15s ease infinite;
    color: white;
}

@keyframes gradientBG {
    0% {background-position: 0% 50%;}
    50% {background-position: 100% 50%;}
    100% {background-position: 0% 50%;}
}

.main-title {
    background: rgba(255, 255, 255, 0.1);
    padding: 25px;
    border-radius: 20px;
    text-align: center;
    font-size: 34px;
    font-weight: 700;
    color: #ffffff;
    backdrop-filter: blur(10px);
    box-shadow: 0px 8px 32px rgba(0,0,0,0.3);
    margin-bottom: 30px;
}

.glass-box {
    background: rgba(255,255,255,0.1);
    padding: 20px;
    border-radius: 18px;
    backdrop-filter: blur(8px);
    box-shadow: 0 4px 20px rgba(0,0,0,0.3);
    margin-bottom: 20px;
}

.stButton>button {
    background: linear-gradient(90deg, #00c6ff, #0072ff);
    color: white;
    border-radius: 30px;
    padding: 10px 25px;
    font-weight: 600;
    border: none;
    transition: 0.3s;
}

.stButton>button:hover {
    transform: scale(1.05);
    box-shadow: 0px 0px 15px rgba(0,198,255,0.8);
}

.result-box {
    background: rgba(255,255,255,0.15);
    padding: 20px;
    border-radius: 20px;
    backdrop-filter: blur(10px);
    box-shadow: 0px 6px 25px rgba(0,0,0,0.4);
}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-title">🤖 AI Intelligent Answer Evaluator</div>', unsafe_allow_html=True)

# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_model():
    return SentenceTransformer('all-MiniLM-L6-v2')

model = load_model()

# ---------------- INPUT MODE ----------------
st.markdown('<div class="glass-box">', unsafe_allow_html=True)
input_mode = st.radio(
    "📌 Choose Input Method",
    ("✍ Type Answers", "📂 Upload PDF", "📷 Upload Image")
)
st.markdown('</div>', unsafe_allow_html=True)

model_text = ""
student_text = ""

# ---------------- TEXT MODE ----------------
if input_mode == "✍ Type Answers":
    st.markdown('<div class="glass-box">', unsafe_allow_html=True)
    st.subheader("✍ Model Answer")
    model_text = st.text_area("", height=150)

    st.subheader("🧑‍🎓 Student Answer")
    student_text = st.text_area("", height=150)
    st.markdown('</div>', unsafe_allow_html=True)

# ---------------- PDF MODE ----------------
elif input_mode == "📂 Upload PDF":

    def extract_pdf(uploaded_file):
        text = ""
        with fitz.open(stream=uploaded_file.read(), filetype="pdf") as doc:
            for page in doc:
                text += page.get_text()
        return text

    st.markdown('<div class="glass-box">', unsafe_allow_html=True)
    model_pdf = st.file_uploader("Upload Model Answer PDF", type=["pdf"])
    student_pdf = st.file_uploader("Upload Student Answer PDF", type=["pdf"])
    st.markdown('</div>', unsafe_allow_html=True)

    if model_pdf:
        model_text = extract_pdf(model_pdf)

    if student_pdf:
        student_text = extract_pdf(student_pdf)

# ---------------- IMAGE MODE ----------------
elif input_mode == "📷 Upload Image":

    def extract_image(image_file):
        image = Image.open(image_file)
        img_np = np.array(image)
        gray = cv2.cvtColor(img_np, cv2.COLOR_BGR2GRAY)
        text = pytesseract.image_to_string(gray)
        return text

    st.markdown('<div class="glass-box">', unsafe_allow_html=True)
    model_image = st.file_uploader("Upload Model Answer Image", type=["png","jpg","jpeg"])
    student_image = st.file_uploader("Upload Student Answer Image", type=["png","jpg","jpeg"])
    st.markdown('</div>', unsafe_allow_html=True)

    if model_image:
        model_text = extract_image(model_image)

    if student_image:
        student_text = extract_image(student_image)

# ---------------- MARKS ----------------
max_marks = st.number_input("🎯 Enter Maximum Marks", min_value=1, max_value=100, value=10)

# ---------------- EVALUATION ----------------
if st.button("🚀 Evaluate Answer"):

    if model_text.strip() != "" and student_text.strip() != "":

        with st.spinner("Evaluating with AI... ⏳"):

            emb1 = model.encode([model_text])
            emb2 = model.encode([student_text])
            semantic_score = cosine_similarity(emb1, emb2)[0][0]

            model_keywords = set(model_text.lower().split())
            student_words = set(student_text.lower().split())
            common = model_keywords.intersection(student_words)
            keyword_ratio = len(common) / max(len(model_keywords), 1)

            final_score = (0.7 * semantic_score) + (0.3 * keyword_ratio)
            marks = round(final_score * max_marks, 2)

        st.markdown('<div class="result-box">', unsafe_allow_html=True)
        st.subheader("📊 Evaluation Result")
        st.write("🔎 Final Score:", round(final_score, 2))
        st.progress(float(final_score))
        st.write("📝 Marks Awarded:", marks, "/", max_marks)

        if final_score > 0.8:
            feedback = "🌟 Excellent Answer"
            st.success(feedback)
        elif final_score > 0.5:
            feedback = "👍 Good Answer"
            st.info(feedback)
        else:
            feedback = "⚠ Needs Improvement"
            st.error(feedback)

        st.markdown('</div>', unsafe_allow_html=True)

        # Export PDF
        file_path = os.path.join(tempfile.gettempdir(), "Evaluation_Report.pdf")
        doc = SimpleDocTemplate(file_path, pagesize=A4)
        styles = getSampleStyleSheet()
        elements = []

        elements.append(Paragraph("<b>AI Answer Evaluation Report</b>", styles["Title"]))
        elements.append(Spacer(1, 0.5 * inch))
        elements.append(Paragraph(f"Final Score: {round(final_score,2)}", styles["Normal"]))
        elements.append(Paragraph(f"Marks Awarded: {marks}/{max_marks}", styles["Normal"]))
        elements.append(Paragraph(f"Feedback: {feedback}", styles["Normal"]))

        doc.build(elements)

        with open(file_path, "rb") as f:
            st.download_button(
                label="📥 Download Evaluation Report",
                data=f,
                file_name="Evaluation_Report.pdf",
                mime="application/pdf"
            )

    else:
        st.warning("⚠ Please provide both Model and Student answers.")