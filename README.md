#  Email Spam Detection API

A machine learning-powered API that classifies emails as **Spam** or **Ham (Not Spam)** using Natural Language Processing (NLP) techniques.

---

##  Features

* Classifies email text as **Spam** or **Ham**
* Uses **TF-IDF vectorization** for text processing
* Trained with **Logistic Regression**
* Exposes a **REST API using FastAPI**
* Returns prediction with confidence score
* Interactive API testing via Swagger UI

---

##  Tech Stack

* Python
* Scikit-learn
* FastAPI
* Uvicorn
* Pandas
* Pydantic

---

##  Project Structure

```
email-spam-classifier/
│
├── app/
│   └── app.py              # FastAPI application
│
├── src/
│   └── main.py             # Model training script
│
├── model/
│   ├── model.pkl           # Trained ML model
│   └── vectorizer.pkl      # TF-IDF vectorizer
│
├── dataset/                # (Not included in repo)
│
├── .gitignore
└── requirements.txt
```

---

##  Installation & Setup

### 1. Clone the repository

```
git clone https://github.com/P-R-ROHITH/email-spam-classifier.git
cd email-spam-classifier
```

---

### 2. Install dependencies

```
pip install -r requirements.txt
```

---

### 3. Run the API

```
python -m uvicorn app.app:app --reload
```

---

### 4. Open in browser

```
http://127.0.0.1:8000/docs
```

---

##  API Usage

### POST `/predict`

#### Request:

```json
{
  "message": "Congratulations! You have won a free iPhone"
}
```

---

#### Response:

```json
{
  "prediction": "spam",
  "confidence": 0.973
}
```

---

##  Model Details

* Algorithm: Logistic Regression
* Feature Extraction: TF-IDF Vectorization
* Evaluation: Accuracy, Precision, Recall, F1-score
* Dataset: Email spam dataset (not included due to size)

---

##  Note on Dataset

The dataset is not included in this repository due to GitHub file size limits.

You can use any public spam email dataset or your own dataset to retrain the model.

---

##  Future Improvements

* Add text preprocessing (cleaning, stopwords removal)
* Deploy API to cloud (Render / Railway)
* Build a frontend interface (Streamlit or React)
* Upgrade model using deep learning / LLMs

---

##  Author

**P-R-ROHITH**

---

##  If you found this useful, consider giving it a star!
