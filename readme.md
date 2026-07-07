# 🤖 AI Career Advisor System

An AI-powered Career Advisor System that analyzes resumes and recommends suitable career paths using **Machine Learning**, **Natural Language Processing (NLP)**, and **Google Gemini AI**.

The system classifies resumes into professional domains, extracts skills, identifies skill gaps, provides AI-powered resume feedback, and recommends career opportunities based on the candidate's profile.

---

## 📌 Overview

The **AI Career Advisor System** helps students, job seekers, and professionals evaluate their resumes and discover suitable career paths.

By combining **Machine Learning**, **NLP**, and **Generative AI**, the system delivers personalized career guidance, skill-gap analysis, and actionable recommendations for professional growth.

---

## ✨ Features

- 📄 Resume Upload (PDF, DOCX, TXT)
- 🧹 NLP-Based Resume Preprocessing
- 🤖 Resume Classification using Machine Learning
- 🎯 Career Path Recommendation
- 💡 AI-Powered Resume Analysis using Google Gemini
- 🛠️ Skills Extraction
- ❌ Missing Skills Identification
- 📊 Confidence Score Prediction
- 📈 Career Growth Insights
- 💰 Salary Range Information
- 🏢 Top Hiring Companies Suggestions
- 🌐 Interactive Streamlit Web Application

---

## 🛠️ Technologies Used

### Programming & Frameworks
- Python
- Streamlit

### Machine Learning & NLP
- Scikit-learn
- TF-IDF Vectorization
- NLTK
- Cosine Similarity
- Joblib

### Generative AI
- Google Gemini AI

### Data Processing
- Pandas
- NumPy

### File Handling
- PyPDF2
- python-docx

---

## 📊 Dataset

This project uses the **ResumeAtlas Dataset** from Hugging Face for resume classification and career analysis.

### Dataset Source

```python
from datasets import load_dataset

ds = load_dataset("ahmedheakl/resume-atlas")
df = ds["train"].to_pandas()
```

Dataset: https://huggingface.co/datasets/ahmedheakl/resume-atlas

---

## 📂 Project Structure

```text
AI-Career-Advisor-System/
│
├── app.py
├── requirements.txt
├── README.md
├── image.png
│
├── models/
│   ├── career_skills_map.json
│   ├── dataset_stats.json
│   ├── full_config.json
│   ├── model_comparison.csv
│   ├── model_metrics.json
│   ├── pipeline_info.json
│   └── svd_variance.png
│
└── ai_career_advisor_training.ipynb
```

---

## 🚀 How It Works

### Step 1: Resume Upload
Users upload their resume in PDF, DOCX, or TXT format.

### Step 2: Text Extraction
The system extracts and cleans resume content.

### Step 3: NLP Processing
- Tokenization
- Stopword Removal
- Lemmatization
- Text Cleaning

### Step 4: Resume Classification
The trained Machine Learning model predicts the most suitable professional domain.

### Step 5: Gemini AI Analysis
Google Gemini analyzes the resume and provides:

- Resume Assessment
- Identified Skills
- Missing Skills
- Improvement Suggestions
- Career Guidance

### Step 6: Career Recommendation
The recommendation engine suggests relevant career paths using skill similarity matching.

### Step 7: Insights Generation
The system displays:

- Career Opportunities
- Salary Information
- Growth Potential
- Required Skills
- Top Hiring Companies

---

## 🧠 Machine Learning Pipeline

```text
Resume Data
     │
     ▼
Data Cleaning
     │
     ▼
NLP Preprocessing
     │
     ▼
TF-IDF Vectorization
     │
     ▼
Resume Classification Model
     │
     ▼
Career Recommendation Engine
     │
     ▼
Google Gemini Analysis
     │
     ▼
Career Insights & Suggestions
```

---

## 📈 Key Capabilities

- Resume Classification using Machine Learning
- NLP-Based Feature Engineering
- TF-IDF Vectorization
- Career Recommendation using Similarity Matching
- AI-Powered Resume Feedback with Gemini
- Personalized Career Guidance
- Skill Gap Analysis
- Career Growth Insights

---

## ⚙️ Installation

### 1️⃣ Clone the Repository

```bash
git clone https://github.com/sumank-cse/AI-Career-Advisor-NLP.git
```

### 2️⃣ Navigate to Project Directory

```bash
cd AI-Career-Advisor-NLP
```

### 3️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

### 4️⃣ Run the Application

```bash
streamlit run app.py
```

---

## 🔑 Gemini API Configuration

Add your Gemini API Key inside `app.py`:

```python
GEMINI_API_KEY = "YOUR_API_KEY"
```

Create your API key from:

https://aistudio.google.com/

---

## 🎯 Future Enhancements

- ATS Resume Score Analysis
- Interview Question Generator
- Personalized Learning Roadmaps
- LinkedIn Profile Analysis
- Job Recommendation Integration
- Resume PDF Report Generation
- User Authentication & Dashboard
- Cloud Deployment

---

## 👩‍💻 Author

**Sumanpreet Kaur**  
Final-Year B.Tech (Computer Science Engineering – AI & ML)  
GNA University

### Areas of Interest

Artificial Intelligence • Machine Learning • Deep Learning • Generative AI • Data Science • Natural Language Processing • Computer Vision

---

## ⭐ Support

If you found this project useful, consider giving it a **Star ⭐** on GitHub.
