from pathlib import Path

import shutil
import torch
import torch.nn as nn
import pandas as pd
import joblib
import pytesseract

from PIL import Image, ImageOps
from transformers import AutoTokenizer, AutoModel


# =====================================
# PROJECT CONFIGURATION
# =====================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODELS_PATH = PROJECT_ROOT / "models"

DEVICE = torch.device("cpu")


# =====================================
# CROSS-PLATFORM TESSERACT CONFIGURATION
# =====================================

tesseract_path = shutil.which("tesseract")

if tesseract_path is None:

    tesseract_path = (
        r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    )

pytesseract.pytesseract.tesseract_cmd = tesseract_path


# =====================================
# MULTIMODAL MODEL
# =====================================

class MultimodalFraudDetection(nn.Module):

    def __init__(self, text_dim, meta_dim):

        super().__init__()

        self.text_branch = nn.Sequential(
            nn.Linear(text_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU()
        )

        self.metadata_branch = nn.Sequential(
            nn.Linear(meta_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU()
        )

        self.classifier = nn.Sequential(
            nn.Linear(96, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 1)
        )

    def forward(self, text, metadata):

        text_features = self.text_branch(text)

        metadata_features = self.metadata_branch(
            metadata
        )

        combined = torch.cat(
            [text_features, metadata_features],
            dim=1
        )

        return self.classifier(combined).squeeze(-1)


# =====================================
# LOAD TRAINED MODEL
# =====================================

checkpoint = torch.load(
    MODELS_PATH / "multimodal_fraud_model.pt",
    map_location=DEVICE,
    weights_only=True
)

metadata_bundle = joblib.load(
    MODELS_PATH / "metadata_encoder.pkl"
)

metadata_encoder = metadata_bundle["encoder"]

metadata_columns = metadata_bundle["columns"]

MODEL_NAME = checkpoint["model_name"]

MAX_LENGTH = checkpoint["max_length"]

THRESHOLD = checkpoint["threshold"]


# =====================================
# LOAD DISTILBERT
# =====================================

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    local_files_only=True,
    trust_remote_code=False
)

bert_model = AutoModel.from_pretrained(
    MODEL_NAME,
    local_files_only=True,
    use_safetensors=True,
    trust_remote_code=False
).to(DEVICE)

bert_model.eval()


# =====================================
# LOAD MULTIMODAL WEIGHTS
# =====================================

fusion_model = MultimodalFraudDetection(
    text_dim=checkpoint["text_dim"],
    meta_dim=checkpoint["meta_dim"]
).to(DEVICE)

fusion_model.load_state_dict(
    checkpoint["model_state_dict"]
)

fusion_model.eval()


# =====================================
# OCR PROCESSING
# =====================================

def extract_poster_text(image_path):

    with Image.open(image_path) as image:

        image = ImageOps.exif_transpose(image)

        image.thumbnail((2400, 2400))

        image = image.convert("L")

        image = ImageOps.autocontrast(image)

        text = pytesseract.image_to_string(
            image,
            lang="eng",
            config="--psm 6",
            timeout=20
        )

    return text.strip()


# =====================================
# DISTILBERT EMBEDDINGS
# =====================================

def get_text_embedding(job_text, poster_text=""):

    job_text = job_text.strip()

    poster_text = poster_text.strip()

    if job_text and poster_text:

        inputs = tokenizer(
            job_text,
            text_pair=poster_text,
            truncation="longest_first",
            max_length=MAX_LENGTH,
            return_token_type_ids=False,
            return_tensors="pt"
        )

    else:

        inputs = tokenizer(
            job_text or poster_text,
            truncation=True,
            max_length=MAX_LENGTH,
            return_token_type_ids=False,
            return_tensors="pt"
        )

    inputs = {
        key: value.to(DEVICE)
        for key, value in inputs.items()
    }

    with torch.inference_mode():

        outputs = bert_model(**inputs)

        hidden = outputs.last_hidden_state

        mask = (
            inputs["attention_mask"]
            .unsqueeze(-1)
            .float()
        )

        embedding = (
            (hidden * mask).sum(dim=1)
            / mask.sum(dim=1).clamp(min=1e-9)
        )

    return embedding


# =====================================
# WARNING SIGN IDENTIFICATION
# =====================================

def identify_warning_signs(text):

    text = text.lower()

    patterns = {

        "registration fee":
            "Registration fee mentioned",

        "processing fee":
            "Processing fee mentioned",

        "pay upfront":
            "Upfront payment mentioned",

        "no experience required":
            "No experience requirement mentioned",

        "guaranteed income":
            "Guaranteed income claim",

        "immediate payment":
            "Immediate payment mentioned",

        "earn money fast":
            "Fast earnings claim",

        "bank account details":
            "Bank account details mentioned",

        "urgent hiring":
            "Urgent hiring language"
    }

    return [
        message
        for pattern, message in patterns.items()
        if pattern in text
    ]


# =====================================
# METADATA OPTIONS
# =====================================

def get_metadata_options():

    return {

        column: [
            str(value)
            for value in categories
        ]

        for column, categories in zip(
            metadata_columns,
            metadata_encoder.categories_
        )

    }


# =====================================
# MANUAL REVIEW LOGIC
# =====================================

def get_review_status(
    is_suspicious,
    warnings,
    has_poster
):

    reasons = []

    if not is_suspicious:

        if warnings:

            reasons.append(
                "Potential warning signs were identified."
            )

        if has_poster:

            reasons.append(
                "Poster-based predictions have not been "
                "validated on a labelled poster dataset."
            )

    if is_suspicious:

        status = "Potentially Suspicious"

    elif reasons:

        status = "Manual Review Recommended"

    else:

        status = "Lower Model-Estimated Risk"

    return status, bool(reasons), reasons


# =====================================
# FINAL PREDICTION
# =====================================

def predict_job_fraud(
    job_text="",
    metadata=None,
    image_path=None
):

    if metadata is None:

        metadata = {}

    poster_text = ""

    if image_path is not None:

        poster_text = extract_poster_text(
            image_path
        )

    if not (job_text.strip() or poster_text.strip()):

        raise ValueError(
            "Provide job text or a readable recruitment poster."
        )

    text_vector = get_text_embedding(
        job_text,
        poster_text
    )

    metadata_row = pd.DataFrame([{

        col: metadata.get(col, "Unknown")

        for col in metadata_columns

    }])

    metadata_row = (
        metadata_row
        .astype("string")
        .fillna("Unknown")
        .astype(str)
    )

    metadata_vector = metadata_encoder.transform(
        metadata_row
    )

    metadata_tensor = torch.tensor(
        metadata_vector,
        dtype=torch.float32
    ).to(DEVICE)

    with torch.inference_mode():

        output = fusion_model(
            text_vector,
            metadata_tensor
        )

        score = torch.sigmoid(output).item()

    is_suspicious = score >= THRESHOLD

    if is_suspicious:

        prediction = "Potentially Suspicious"

    else:

        prediction = "Lower Model-Estimated Risk"

    warnings = identify_warning_signs(
        job_text + " " + poster_text
    )

    display_status, review_required, review_reasons = (
        get_review_status(
            is_suspicious,
            warnings,
            image_path is not None
        )
    )

    return {

        "Prediction": prediction,

        "Display Status": display_status,

        "Risk Score": round(score * 100, 2),

        "Is Suspicious": is_suspicious,

        "Review Required": review_required,

        "Review Reasons": review_reasons,

        "Warning Signs": warnings,

        "Extracted Poster Text": poster_text,

        "Poster Provided": image_path is not None
    }


# =====================================
# BACKEND TEST
# =====================================

if __name__ == "__main__":

    print("All models loaded successfully!")

    sample_path = (
        PROJECT_ROOT
        / "dataset"
        / "posters"
        / "sample_poster.png"
    )

    if sample_path.exists():

        result = predict_job_fraud(
            image_path=sample_path
        )

    else:

        result = predict_job_fraud(
            job_text="Python developer technical interview."
        )

    print(result)