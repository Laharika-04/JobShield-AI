# 🛡️ JobShield AI

### Multimodal Deep Learning for Fake Job Advertisement Detection

JobShield AI is an intelligent fraud risk assessment web application designed to identify potentially suspicious job advertisements. It combines natural language processing, structured job information and Optical Character Recognition (OCR) to help job seekers make informed decisions before applying.

---

## 📌 Project Overview

Online recruitment platforms and social media have become increasingly popular for job searching. However, fraudulent advertisements can mislead job seekers through fake employment opportunities, registration fees, unrealistic salary promises and requests for sensitive personal information.

JobShield AI addresses this problem by analysing job advertisement text, available company details and text extracted from recruitment posters. The application provides a model-generated risk score, potential warning signs and recommendations for further verification.

---

## ✨ Key Features

- AI-powered job advertisement analysis
- Recruitment poster image upload
- Automatic text extraction using Tesseract OCR
- Contextual text embeddings using DistilBERT
- Structured job metadata processing
- Multimodal neural network for feature fusion
- Model-generated fraud risk score
- Rule-based warning sign identification
- Manual review recommendation
- Machine learning and deep learning model comparison
- Responsive Flask web application

---

## 🎯 Prediction Categories

| Category | Description |
|---|---|
| 🟢 Lower Model-Estimated Risk | A lower model score without detected warning signs or a poster requiring review |
| 🟡 Manual Review Recommended | Additional verification is recommended despite a lower model score |
| 🔴 Potentially Suspicious | The model score meets the suspicious classification threshold |

The manual review recommendation is an additional decision-support layer and does not modify the trained model's risk score.

---

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pandas & NumPy | Data processing and analysis |
| Matplotlib & Seaborn | Data visualization |
| Scikit-learn | Traditional machine learning |
| TF-IDF | Text feature extraction for baseline models |
| DistilBERT | Contextual text representation |
| PyTorch | Deep neural network and feature fusion |
| Tesseract OCR | Recruitment poster text extraction |
| Pillow | Image preprocessing |
| Flask | Backend web application |
| HTML, CSS & JavaScript | Responsive frontend |
| Jupyter Notebook | Model experimentation and training |
| Git & GitHub | Version control and source code management |

---

## 🏗️ System Architecture

```mermaid
flowchart TD

    A[Job Advertisement Input]

    A --> B[Job Description]
    A --> C[Recruitment Poster]
    A --> D[Company and Job Metadata]

    C --> E[OCR Text Extraction]

    B --> F[DistilBERT Text Embedding]
    E --> F

    D --> G[Metadata Encoding]

    F --> H[Text Feature Branch]
    G --> I[Metadata Feature Branch]

    H --> J[Multimodal Feature Fusion]
    I --> J

    J --> K[Deep Neural Network Classifier]

    K --> L[Model Risk Score]

    L --> M[Decision Support and Warning Signs]

    M --> N[Web Application Result]
```

---

## ⚙️ Project Workflow

1. Collect labelled job advertisement data.
2. Perform data cleaning and exploratory data analysis.
3. Generate TF-IDF features for traditional machine learning.
4. Train Logistic Regression and Random Forest baseline models.
5. Extract contextual embeddings using pretrained DistilBERT.
6. Train a deep neural network using the text embeddings.
7. Encode structured job metadata.
8. Combine text and metadata features through a multimodal neural network.
9. Integrate OCR for recruitment poster text extraction.
10. Evaluate the models using a reserved test dataset.
11. Integrate the trained model into a Flask web application.

---

## 🧠 Implemented Models

| Model | Methodology |
|---|---|
| Logistic Regression | TF-IDF-based text classification |
| Random Forest | Ensemble-based text classification |
| DistilBERT + DNN | Contextual text embeddings with a neural network classifier |
| Multimodal Deep Learning | Fusion of DistilBERT embeddings and structured job metadata |

The multimodal neural network contains separate text and metadata processing branches. Their learned feature representations are concatenated before the final classification layer.

---

## 📊 Model Evaluation

The implemented models were evaluated using the following metrics:

- Accuracy
- Precision
- Recall
- F1 Score
- Average Precision
- Confusion Matrix

All models use the same reserved test dataset for comparison. Feature extraction and metadata encoding are fitted using training data to reduce data leakage.

The actual evaluation results are available here:

[View Final Model Evaluation Results](models/final_test_results.csv)

---

## 🖥️ Application Functionality

The web application allows users to:

1. Enter a job title and description.
2. Upload a recruitment poster.
3. Provide optional employment and company details.
4. Analyse the advertisement using the trained model.
5. View the model-generated risk score.
6. Identify potential warning signs.
7. Inspect extracted poster text.
8. Compare model evaluation results.

---

## 📁 Repository Structure

```text
JobShield-AI/
│
├── app/
│   ├── app.py
│   ├── predictor.py
│   ├── templates/
│   │   └── index.html
│   └── static/
│       └── style.css
│
├── models/
│   ├── multimodal_fraud_model.pt
│   ├── metadata_encoder.pkl
│   └── final_test_results.csv
│
├── .gitignore
└── README.md
```

The original dataset, virtual environments and intermediate
embeddings are excluded from this repository.

---

## 🚀 Run the Application Locally

The current configuration is intended for Windows.

### Prerequisites

- Python 3.13
- Git
- Tesseract OCR with English language data
- Internet access for the initial pretrained model download

### 1. Clone the repository

```bash
git clone https://github.com/Laharika-04/JobShield-AI.git

cd JobShield-AI
```

### 2. Create a Python virtual environment

```powershell
python -m venv venv_ml

.\venv_ml\Scripts\Activate.ps1
```

### 3. Install the required dependencies

```powershell
python -m pip install scikit-learn==1.9.0

python -m pip install torch==2.16.0+cpu --index-url https://download.pytorch.org/whl/cpu

python -m pip install flask pandas numpy joblib transformers safetensors pytesseract pillow
```

These are the main dependencies. Exact compatibility may depend
on the Python environment and saved model versions.

### 4. Install Tesseract OCR

Install Tesseract OCR for Windows and ensure the executable
is available at:

```text
C:\Program Files\Tesseract-OCR\tesseract.exe
```

If installed elsewhere, update the Tesseract path in
`app/predictor.py`.

### 5. Download the pretrained DistilBERT model

```powershell
python -c "from transformers import AutoTokenizer, AutoModel; name='distilbert/distilbert-base-uncased'; AutoTokenizer.from_pretrained(name); AutoModel.from_pretrained(name, use_safetensors=True)"
```

The application reuses the locally cached pretrained model.

### 6. Start the Flask application

```powershell
python app/app.py
```

Open the application at:

http://127.0.0.1:5000

---

## 🌍 Real-World Applications

- Online job portals
- Campus placement assistance
- Recruitment advertisement screening
- Social media recruitment posts
- Job seeker awareness and digital safety

---

## ⚠️ Limitations

- The model's risk score is not a calibrated probability of fraud.
- A low risk score does not guarantee employer legitimacy.
- OCR accuracy depends on poster quality and text readability.
- Poster processing extracts text; a separate visual image classifier has not been trained.
- Classification accuracy on labelled recruitment poster images has not been independently validated.

Users should independently verify employers before sharing
personal information or making payments.

---

## 🔮 Future Enhancements

- Train and evaluate a separate visual classifier using labelled recruitment poster images.
- Expand multilingual advertisement detection.
- Improve model probability calibration.
- Explore verified employer information integration.
- Improve robustness against emerging recruitment fraud patterns.

---

## 👩‍💻 Developer

**Siripuram Laharika**

B.Tech — Computer Science and Engineering (Data Science)  
Anurag University

**Areas of Interest:** Artificial Intelligence, Machine Learning,
Deep Learning, Data Science and Full-Stack Development.

[GitHub Profile](https://github.com/Laharika-04)

---

*JobShield AI is an academic decision-support project developed
to promote safer and more informed job searching.*
