import os
import sys
import logging

from pathlib import Path
from io import BytesIO
from html import escape

import pandas as pd
import streamlit as st

from PIL import Image


# =========================================
# CONFIGURATION
# =========================================

st.set_page_config(
    page_title="JobShield AI",
    page_icon="🛡️",
    layout="wide"
)

os.environ["JOBSHIELD_ALLOW_MODEL_DOWNLOAD"] = "1"

os.environ.setdefault("OMP_NUM_THREADS", "2")

os.environ.setdefault("MKL_NUM_THREADS", "2")

APP_PATH = Path(__file__).resolve().parent

PROJECT_ROOT = APP_PATH.parent

sys.path.insert(0, str(APP_PATH))


# =========================================
# LOAD PREDICTION MODEL
# =========================================

@st.cache_resource(
    show_spinner="Loading JobShield AI models..."
)
def load_engine():

    from predictor import (
        predict_job_fraud,
        get_metadata_options
    )

    return (
        predict_job_fraud,
        get_metadata_options()
    )


try:

    predict_job_fraud, metadata_options = load_engine()

except Exception:

    logging.exception("Model initialization failed")

    st.error(
        "Model loading failed. Check the deployment logs."
    )

    st.stop()


# =========================================
# WEBSITE STYLING
# =========================================

st.html('\n<style>\n\n.stApp {\n    background: #0b1324;\n    color: #f1f5f9;\n}\n\nh1, h2, h3, p, label, summary {\n    color: #e2e8f0 !important;\n}\n\n.hero {\n\n    background: linear-gradient(\n        120deg,\n        #164e63,\n        #172554,\n        #0f172a\n    );\n\n    padding: 35px;\n\n    border: 1px solid #31516b;\n\n    border-radius: 22px;\n\n    margin-bottom: 30px;\n\n}\n\n.hero h1 {\n\n    font-size: 48px;\n\n    margin: 0;\n\n    font-weight: 800;\n\n}\n\n.hero span {\n\n    color: #5eead4;\n\n}\n\n.hero p {\n\n    color: #cbd5e1 !important;\n\n    font-size: 16px;\n\n    line-height: 1.7;\n\n}\n\n.stButton button,\n.stFormSubmitButton button {\n\n    background: linear-gradient(\n        120deg,\n        #0f766e,\n        #0e7490\n    );\n\n    color: white;\n\n    font-weight: 700;\n\n    border: none;\n\n    border-radius: 10px;\n\n    padding: 12px 20px;\n\n}\n\n.stButton button:hover,\n.stFormSubmitButton button:hover {\n\n    background: #0d9488;\n\n    color: white;\n\n}\n\n.risk-card {\n\n    text-align: center;\n\n    padding: 24px;\n\n    border-radius: 16px;\n\n    margin-bottom: 20px;\n\n    border: 1px solid var(--state);\n\n}\n\n.high-risk {\n\n    --state: #fb7185;\n\n    --panel: #301e30;\n\n    background: var(--panel);\n\n    color: var(--state);\n\n}\n\n.medium-risk {\n\n    --state: #fbbf24;\n\n    --panel: #30291e;\n\n    background: var(--panel);\n\n    color: var(--state);\n\n}\n\n.low-risk {\n\n    --state: #34d399;\n\n    --panel: #102d2a;\n\n    background: var(--panel);\n\n    color: var(--state);\n\n}\n\n.risk-ring {\n\n    width: 185px;\n\n    height: 185px;\n\n    margin: 8px auto 22px;\n\n    padding: 10px;\n\n    border-radius: 50%;\n\n    background: conic-gradient(\n\n        var(--state) 0 var(--score),\n\n        rgba(255,255,255,.13) var(--score) 100%\n\n    );\n\n    display: grid;\n\n    place-items: center;\n\n}\n\n.ring-inner {\n\n    width: 100%;\n\n    height: 100%;\n\n    border-radius: 50%;\n\n    background: var(--panel);\n\n    display: flex;\n\n    flex-direction: column;\n\n    justify-content: center;\n\n    align-items: center;\n\n}\n\n.risk-number {\n\n    font-size: 34px;\n\n    font-weight: 800;\n\n    color: var(--state);\n\n}\n\n.risk-label {\n\n    font-size: 12px;\n\n    color: #b8c7d9;\n\n}\n\n.result-label {\n\n    font-size: 20px;\n\n    font-weight: 700;\n\n}\n\n.empty-card {\n\n    background: #142238;\n\n    border: 1px solid #293d57;\n\n    padding: 50px 24px;\n\n    border-radius: 18px;\n\n    text-align: center;\n\n}\n\n.empty-icon {\n\n    font-size: 40px;\n\n    color: #5eead4;\n\n}\n\n</style>\n')


# =========================================
# WEBSITE HEADER
# =========================================

st.html('\n\n<div class="hero">\n\n    <h1>🛡️ JobShield <span>AI</span></h1>\n\n    <h2>Your Career. Your Safety.</h2>\n\n    <p>\n        Detect potentially fraudulent recruitment\n        advertisements using multimodal deep learning,\n        DistilBERT and Optical Character Recognition.\n    </p>\n\n</div>\n\n')


# =========================================
# METADATA FIELDS
# =========================================

field_labels = {

    "telecommuting": "Remote Work",

    "has_company_logo": "Company Logo Available",

    "has_questions": "Screening Questions",

    "employment_type": "Employment Type",

    "required_experience": "Required Experience",

    "required_education": "Required Education",

    "industry": "Industry",

    "function": "Job Function"

}

binary_fields = {

    "telecommuting",

    "has_company_logo",

    "has_questions"

}


def display_option(column, value):

    if value == "Unknown":

        return "Not Provided"

    if column in binary_fields:

        if value.lower() in ["1", "1.0", "true"]:

            return "Yes"

        if value.lower() in ["0", "0.0", "false"]:

            return "No"

    return value


# =========================================
# MAIN WORKSPACE
# =========================================

left, right = st.columns(

    [1.1, 1],

    gap="large"
)


# =========================================
# JOB INPUT SECTION
# =========================================

with left:

    st.subheader("📋 Job Advertisement")

    st.caption(
        "Enter job details or upload a recruitment poster."
    )

    with st.form("job_analysis_form"):

        title = st.text_input(

            "Job Title",

            placeholder="e.g. Python Developer",

            max_chars=500
        )

        description = st.text_area(

            "Job Description",

            placeholder=(
                "Paste the job description, requirements, "
                "salary and company details..."
            ),

            height=180,

            max_chars=19500
        )

        poster = st.file_uploader(

            "📷 Recruitment Poster",

            type=["jpg", "jpeg", "png", "webp"]
        )

        metadata = {}

        with st.expander("Additional Job Information"):

            for column, options in metadata_options.items():

                choices = ["Unknown"] + [

                    value

                    for value in options

                    if value != "Unknown"

                ]

                metadata[column] = st.selectbox(

                    field_labels.get(
                        column,
                        column.replace("_", " ").title()
                    ),

                    choices,

                    key=f"metadata_{column}",

                    format_func=lambda value, col=column:
                        display_option(col, value)
                )

        analyse = st.form_submit_button(

            "✦ Analyse Advertisement",

            use_container_width=True
        )

    image_input = None

    upload_error = False

    if poster is not None:

        try:

            image_bytes = poster.getvalue()

            if len(image_bytes) > 10 * 1024 * 1024:

                raise ValueError(
                    "File exceeds 10 MB."
                )

            with Image.open(BytesIO(image_bytes)) as image:

                if image.format not in [
                    "PNG", "JPEG", "WEBP"
                ]:

                    raise ValueError("Unsupported image format.")

                if image.width * image.height > 20000000:

                    raise ValueError(
                        "Image resolution is too large."
                    )

                image.verify()

            st.image(

                image_bytes,

                caption="Uploaded Recruitment Poster",

                width=300
            )

            image_input = BytesIO(image_bytes)

        except Exception:

            upload_error = True

            st.error(
                "Upload a valid PNG, JPG or WEBP image "
                "within the size limit."
            )

    if analyse:

        st.session_state.pop(
            "analysis_result",
            None
        )

        if upload_error:

            st.warning("Correct the uploaded image first.")

        elif not title.strip() and not description.strip() and image_input is None:

            st.warning(
                "Enter job details or upload a poster."
            )

        else:

            try:

                with st.spinner("Analysing Advertisement..."):

                    result = predict_job_fraud(

                        job_text=title + " " + description,

                        metadata=metadata,

                        image_path=image_input
                    )

                    st.session_state["analysis_result"] = result

            except ValueError as error:

                st.warning(str(error))

            except Exception:

                logging.exception(
                    "Prediction failed"
                )

                st.error(
                    "The analysis failed. Check the application logs."
                )


# =========================================
# RESULT SECTION
# =========================================

with right:

    st.subheader("🎯 Risk Analysis")

    result = st.session_state.get(
        "analysis_result"
    )

    if result is not None:

        score = float(result["Risk Score"])

        if result["Is Suspicious"]:

            card_class = "high-risk"

        elif result["Review Required"]:

            card_class = "medium-risk"

        else:

            card_class = "low-risk"

        status = escape(
            result["Display Status"]
        )

        st.html(f'\n\n        <div class="risk-card {card_class}">\n\n            <div class="risk-ring"\n                 style="--score: {score}%;">\n\n                <div class="ring-inner">\n\n                    <div class="risk-number">\n\n                        {score:.2f}%\n\n                    </div>\n\n                    <div class="risk-label">\n\n                        Model Risk Score\n\n                    </div>\n\n                </div>\n\n            </div>\n\n            <div class="result-label">\n\n                {status}\n\n            </div>\n\n        </div>\n\n        ')

        st.caption(
            "Model score, not a verified probability of fraud."
        )

        if result["Review Required"]:

            for reason in result["Review Reasons"]:

                st.warning(reason)

        st.subheader("⚠️ Potential Warning Signs")

        if result["Warning Signs"]:

            for warning in result["Warning Signs"]:

                st.warning(warning)

        else:

            st.success(
                "No rule-based warning signs found."
            )

        if result["Poster Provided"]:

            with st.expander(

                "📄 Extracted Poster Text",

                expanded=True
            ):

                if result["Extracted Poster Text"]:

                    st.text(
                        result["Extracted Poster Text"]
                    )

                else:

                    st.write(
                        "No readable poster text was extracted."
                    )

        st.info(

            "Independently verify employers before applying, "

            "sharing personal information or paying money. "

            "Poster-based classification has not been "
            "independently validated."

        )

    else:

        st.html('\n\n        <div class="empty-card">\n\n            <div class="empty-icon">◎</div>\n\n            <h2>Ready to Analyse</h2>\n\n            <p>\n\n                Submit a recruitment poster or job description\n                to view the risk assessment.\n\n            </p>\n\n        </div>\n\n        ')


# =========================================
# MODEL PERFORMANCE
# =========================================

st.divider()

st.subheader("📊 Model Performance Comparison")

results_file = (

    PROJECT_ROOT

    / "models"

    / "final_test_results.csv"

)

if results_file.exists():

    results = pd.read_csv(
        results_file
    )

    metrics = [

        "Accuracy",

        "Precision",

        "Recall",

        "F1 Score"

    ]

    display_results = results[
        ["Model"] + metrics
    ].copy()

    for column in metrics:

        display_results[column] = (

            display_results[column] * 100

        ).map(lambda value: f"{value:.2f}%")

    st.dataframe(

        display_results,

        hide_index=True
    )

    st.bar_chart(

        results.set_index("Model")[metrics]
    )

    st.caption(

        "Actual results from the reserved text and "
        "structured metadata test dataset."

    )

else:

    st.info(
        "Model performance results are not available."
    )


# =========================================
# FOOTER
# =========================================

st.divider()

st.markdown("### 🛡️ JobShield AI")

st.caption(
    "Multimodal Deep Learning for Fake Job Advertisement Detection"
)

st.caption(
    "Developed by Siripuram Laharika | Anurag University"
)