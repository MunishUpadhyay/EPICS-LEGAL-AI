import streamlit as st
import tempfile
import os
from collections import Counter
from pdf2image import convert_from_path

from ocr import extract_text_from_image
from preprocess import clean_text
from predict import predict_document

# -------- CONFIG --------
POPPLER_PATH = r"C:\Program Files\poppler-25.12.0\Library\bin"

st.set_page_config(
    page_title="AI Legal Document Classifier",
    layout="wide"
)

st.title("⚖️ AI Legal Document Classifier")
st.markdown(
    """
    Upload **legal document images or PDFs**, then click **Submit for Review**.
    Each review is processed independently.
    """
)

# -------- SESSION STATE INIT --------
if "analysis_done" not in st.session_state:
    st.session_state.analysis_done = False

if "results" not in st.session_state:
    st.session_state.results = None

if "temp_files" not in st.session_state:
    st.session_state.temp_files = []

# -------- FILE UPLOAD --------
uploaded_files = st.file_uploader(
    "Upload image(s) or PDF(s)",
    type=["jpg", "jpeg", "png", "pdf"],
    accept_multiple_files=True
)

# Clear previous results + temp files on new upload
if uploaded_files and st.session_state.get("last_upload") != uploaded_files:
    for f in st.session_state.temp_files:
        try:
            os.remove(f)
        except:
            pass
    st.session_state.temp_files = []
    st.session_state.results = None
    st.session_state.analysis_done = False
    st.session_state.last_upload = uploaded_files

def interpret_confidence(conf):
    if conf >= 0.85:
        return "HIGH"
    elif conf >= 0.65:
        return "MEDIUM"
    else:
        return "LOW"

# -------- SUBMIT BUTTON --------
submit = st.button("🔍 Submit for Review", disabled=not uploaded_files)

# -------- ANALYSIS --------
if submit and uploaded_files:

    page_predictions = []
    page_details = []
    page_number = 1

    for uploaded_file in uploaded_files:

        suffix = os.path.splitext(uploaded_file.name)[1].lower()

        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded_file.read())
            temp_path = tmp.name
            st.session_state.temp_files.append(temp_path)

        image_paths = []

        # ---- PDF → Images ----
        if suffix == ".pdf":
            pages = convert_from_path(
                temp_path,
                dpi=300,
                poppler_path=POPPLER_PATH
            )
            for i, page in enumerate(pages):
                img_path = f"{temp_path}_page{i}.jpg"
                page.save(img_path, "JPEG")
                image_paths.append(img_path)
                st.session_state.temp_files.append(img_path)
        else:
            image_paths.append(temp_path)

        # ---- Page-wise processing ----
        for img_path in image_paths:
            raw_text = extract_text_from_image(img_path)
            cleaned_text = clean_text(raw_text)
            label, confidence = predict_document(cleaned_text)

            page_predictions.append((label, confidence))

            page_details.append({
                "page": page_number,
                "image": img_path,
                "label": label,
                "confidence": confidence,
                "text": cleaned_text
            })

            page_number += 1

    # ---- Aggregate ----
    labels = [p[0] for p in page_predictions]
    confidences = [p[1] for p in page_predictions]

    final_label = Counter(labels).most_common(1)[0][0]
    avg_confidence = sum(confidences) / len(confidences)

    st.session_state.results = {
        "pages": page_details,
        "final_label": final_label,
        "final_confidence": avg_confidence
    }
    st.session_state.analysis_done = True

# -------- DISPLAY RESULTS --------
if st.session_state.analysis_done and st.session_state.results:

    st.divider()
    st.subheader("📄 Page-wise Analysis")

    for page in st.session_state.results["pages"]:
        col1, col2 = st.columns([1.2, 1])

        with col1:
            st.markdown(f"### Page {page['page']}")
            st.image(page["image"], width=450)

        with col2:
            st.markdown("#### Prediction Result")
            st.markdown(f"**Document Type:** `{page['label'].upper()}`")
            st.markdown(
                f"**Confidence:** `{page['confidence']:.4f}` "
                f"({interpret_confidence(page['confidence'])})"
            )

            with st.expander("View extracted text"):
                st.text(page["text"])

        st.divider()

    st.subheader("✅ Final Document Decision")
    st.markdown(f"### **{st.session_state.results['final_label'].upper()}**")
    st.markdown(
        f"**Overall Confidence:** "
        f"`{st.session_state.results['final_confidence']:.4f}` "
        f"({interpret_confidence(st.session_state.results['final_confidence'])})"
    )

else:
    st.info("⬆️ Upload files and click **Submit for Review** to begin.")