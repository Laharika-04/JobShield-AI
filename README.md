---
title: JobShield AI
emoji: 🛡️
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
---

# 🛡️ JobShield AI

### Multimodal Deep Learning for Fake Job Advertisement Detection

JobShield AI is an intelligent web application that helps job seekers identify potentially fraudulent recruitment advertisements. It combines natural language processing, structured job metadata and Optical Character Recognition (OCR) to analyse job advertisements and provide a model-generated fraud risk score.

---

## 📖 Project Overview

Online recruitment platforms and social media have made job searching easier. However, fraudulent recruitment advertisements can mislead job seekers through unrealistic salary promises, upfront registration fees and requests for sensitive personal information.

JobShield AI addresses this challenge by analysing job descriptions, company-related information and text extracted from recruitment posters.

The application provides a risk assessment and potential warning signs, helping users make more informed decisions before applying.

---

## ✨ Key Features

- Intelligent job advertisement analysis
- Recruitment poster upload and image preview
- Optical Character Recognition using Tesseract
- Contextual text embeddings using DistilBERT
- Structured job metadata processing
- Multimodal deep learning feature fusion
- Model-generated fraud risk score
- Potential warning sign identification
- Manual review recommendation
- Machine learning model comparison
- Interactive and responsive web interface

---

## 🚦 Prediction Categories

| Category | Description |
|---|---|
| 🟢 Lower Model-Estimated Risk | Lower model score without detected warning signs or a poster requiring review |
| 🟡 Manual Review Recommended | Additional verification is recommended |
| 🔴 Potentially Suspicious | Model score meets the suspicious classification threshold |

The manual review recommendation provides an additional decision-support layer without modifying the original model score.

---

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Data preprocessing and analysis |
| NumPy | Numerical computations |
| Matplotlib and Seaborn | Data visualization |
| Scikit-learn | Machine learning model development |
| TF-IDF | Baseline text feature extraction |
| DistilBERT | Contextual text embeddings |
| PyTorch | Deep learning model development |
| Tesseract OCR | Text extraction from recruitment posters |
| Pillow | Image preprocessing |
| Flask | Backend web application |
| HTML, CSS, JavaScript | Frontend development |
| Docker | Application containerization |
| Git and GitHub | Version control |

---

## 🏗️ System Architecture

```mermaid
flowchart TD

    A[Job Advertisement Input]

    A --> B[Job Description]
    A --> C[Recruitment Poster]
    A --> D[Structured Metadata]

    C --> E[Tesseract OCR]

    B --> F[DistilBERT Text Embeddings]
    E --> F

    D --> G[Metadata Encoding]

    F --> H[Text Feature Branch]
    G --> I[Metadata Feature Branch]

    H --> J[Multimodal Feature Fusion]
    I --> J

    J --> K[Deep Neural Network]

    K --> L[Fraud Risk Score]

    L --> M[Warning Signs and Review Recommendation]

    M --> N[Web Application Results]
```

---

## ⚙️ Project Workflow

1. Dataset collection and preprocessing.
2. Exploratory data analysis.
3. TF-IDF feature extraction.
4. Logistic Regression model training.
5. Random Forest model training.
6. DistilBERT contextual embedding extraction.
7. Deep neural network classifier training.
8. Structured metadata encoding.
9. Multimodal feature fusion.
10. Recruitment poster OCR integration.
11. Final model evaluation.
12. Flask web application development.
13. Docker deployment preparation.

---

## 🧠 Implemented Models

| Model | Methodology |
|---|---|
| Logistic Regression | TF-IDF-based classification |
| Random Forest | Ensemble-based text classification |
| DistilBERT + DNN | Contextual embeddings with a deep neural network |
| Multimodal Deep Learning | Fusion of contextual text and structured metadata features |

---

## 📊 Model Evaluation

The models were evaluated on a reserved test dataset using:

- Accuracy
- Precision
- Recall
- F1 Score
- Average Precision
- Confusion Matrix

All models use the same test dataset for a fair comparison.

[View Actual Model Evaluation Results](models/final_test_results.csv)

The evaluation measures text and structured metadata classification performance. Poster image classification accuracy has not been independently validated.

---

## 🖥️ Web Application

The application provides a modern AI dashboard where users can:

- Enter advertisement details.
- Upload recruitment posters.
- Provide optional structured company information.
- View the model-generated risk score.
- Review potential warning signs.
- Inspect extracted poster text.
- Compare model performance.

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
├── Dockerfile
├── requirements.txt
├── .dockerignore
├── .gitignore
└── README.md
```

Raw datasets, virtual environments and intermediate embeddings are excluded from the public repository.

---

## 🚀 Run Locally

### Prerequisites

- Python 3.13
- Git
- Tesseract OCR with English language data

### 1. Clone the repository

```bash
git clone https://github.com/Laharika-04/JobShield-AI.git

cd JobShield-AI
```

### 2. Create a virtual environment

```powershell
python -m venv venv_ml

.\venv_ml\Scripts\Activate.ps1
```

### 3. Install PyTorch CPU

```powershell
python -m pip install torch==2.16.0+cpu --index-url https://download.pytorch.org/whl/cpu
```

### 4. Install required libraries

```powershell
python -m pip install -r requirements.txt
```

### 5. Download the pretrained DistilBERT model

```powershell
python -c "from transformers import AutoTokenizer, AutoModel; name='distilbert/distilbert-base-uncased'; AutoTokenizer.from_pretrained(name); AutoModel.from_pretrained(name, use_safetensors=True)"
```

### 6. Configure Tesseract OCR

Install Tesseract OCR and ensure that the executable is available at:

```text
C:\Program Files\Tesseract-OCR\tesseract.exe
```

### 7. Run the application

```powershell
python app/app.py
```

Open:

http://127.0.0.1:5000

---

## 🐳 Docker Deployment

The repository includes a Dockerfile that prepares the Python environment, installs Tesseract OCR, loads the pretrained DistilBERT model and launches the Flask application using Gunicorn.

```bash
docker build -t jobshield-ai .

docker run -p 7860:7860 jobshield-ai
```

Open:

http://localhost:7860

The cloud deployment configuration has been prepared. The live application link will be added after deployment and verification.

---

## 🌍 Real-World Applications

- Online recruitment platforms
- Campus placement assistance
- Social media job advertisement screening
- Recruitment fraud awareness
- Job seeker decision support

---

## ⚠️ Limitations

- Model risk scores are not calibrated probabilities of fraud.
- A lower score does not guarantee employer legitimacy.
- OCR performance depends on image quality.
- Poster processing extracts text rather than using a separately trained visual image classifier.
- Users should independently verify employers before sharing personal information or making payments.

---

## 🔮 Future Enhancements

- Labelled recruitment poster dataset development.
- Visual image classification using convolutional neural networks.
- Multilingual job advertisement analysis.
- Improved probability calibration.
- Integration with reliable employer verification services.

---

## 👩‍💻 Developer

**Siripuram Laharika**

B.Tech – Computer Science and Engineering (Data Science)  
Anurag University

Interested in Artificial Intelligence, Machine Learning, Deep Learning, Data Science and Full-Stack Development.

[GitHub Profile](https://github.com/Laharika-04)

---

**JobShield AI — Your Career. Your Safety.**

An academic project focused on intelligent recruitment fraud risk assessment and informed job-seeking decisions.
