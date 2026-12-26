from flask import Flask, render_template, request

from pathlib import Path

from PIL import Image, UnidentifiedImageError

import pandas as pd

from predictor import (
    predict_job_fraud,
    get_metadata_options
)


app = Flask(__name__)

app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

PROJECT_ROOT = Path(__file__).resolve().parent.parent


# =====================================
# METADATA FIELDS
# =====================================

metadata_options = get_metadata_options()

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

fields = []

for column, options in metadata_options.items():

    choices = []

    for value in options:

        if value.lower() == "unknown":
            continue

        label = value

        if column in binary_fields:

            if value.lower() in ["1", "1.0", "true"]:
                label = "Yes"

            elif value.lower() in ["0", "0.0", "false"]:
                label = "No"

        choices.append({
            "value": value,
            "label": label
        })

    fields.append({
        "name": column,

        "label": field_labels.get(
            column,
            column.replace("_", " ").title()
        ),

        "choices": choices
    })


# =====================================
# LOAD MODEL PERFORMANCE
# =====================================

results_file = (
    PROJECT_ROOT
    / "models"
    / "final_test_results.csv"
)

performance = []

if results_file.exists():

    try:

        data = pd.read_csv(results_file)

        required_columns = [
            "Model",
            "Accuracy",
            "Precision",
            "Recall",
            "F1 Score"
        ]

        if set(required_columns).issubset(data.columns):

            performance = (
                data[required_columns]
                .dropna()
                .to_dict("records")
            )

    except (OSError, pd.errors.ParserError):

        app.logger.warning(
            "Could not read model performance results."
        )


# =====================================
# RENDER WEBSITE
# =====================================

def render_page(result=None, error=None, form=None):

    return render_template(

        "index.html",

        result=result,

        error=error,

        fields=fields,

        performance=performance,

        form=form or {}
    )


# =====================================
# MAIN ROUTE
# =====================================

@app.route("/", methods=["GET", "POST"])
def index():

    if request.method == "GET":

        return render_page()

    title = request.form.get(
        "job_title", ""
    ).strip()

    description = request.form.get(
        "job_description", ""
    ).strip()

    form = {
        "job_title": title,
        "job_description": description
    }

    metadata = {}

    for column, options in metadata_options.items():

        value = request.form.get(
            column,
            "Unknown"
        )

        if value not in options:

            value = "Unknown"

        metadata[column] = value

        form[column] = value

    poster = request.files.get("poster")

    image_input = None

    try:

        if len(title) + len(description) > 20000:

            raise ValueError(
                "Please limit the text to 20,000 characters."
            )

        if poster and poster.filename:

            try:

                with Image.open(poster.stream) as image:

                    if image.format not in [
                        "PNG", "JPEG", "WEBP"
                    ]:

                        raise ValueError(
                            "Upload a PNG, JPG or WEBP image."
                        )

                    if image.width * image.height > 20000000:

                        raise ValueError(
                            "The image resolution is too large."
                        )

                    image.verify()

            except (
                UnidentifiedImageError,
                OSError,
                Image.DecompressionBombError
            ):

                raise ValueError(
                    "The selected file is not a readable image."
                )

            poster.stream.seek(0)

            image_input = poster.stream

        job_text = title + " " + description

        result = predict_job_fraud(

            job_text=job_text,

            metadata=metadata,

            image_path=image_input
        )

        return render_page(
            result=result,
            form=form
        )

    except ValueError as e:

        return render_page(
            error=str(e),
            form=form
        )

    except Exception:

        app.logger.exception("Prediction failed")

        return render_page(

            error=(
                "Unable to complete the analysis. "
                "Check the image or VS Code terminal."
            ),

            form=form
        )


# =====================================
# FILE SIZE ERROR
# =====================================

@app.errorhandler(413)
def file_too_large(error):

    return render_page(
        error="The uploaded request exceeds 10 MB."
    ), 413


# =====================================
# START APPLICATION
# =====================================

if __name__ == "__main__":

    app.run(

        host="127.0.0.1",

        port=5000,

        debug=False
    )