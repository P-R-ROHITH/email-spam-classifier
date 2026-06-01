from fastapi import FastAPI
from pydantic import BaseModel
import pickle

app = FastAPI()

model = pickle.load(open('model/model.pkl', 'rb'))
vectorizer = pickle.load(open('model/vectorizer.pkl', 'rb'))

class EmailRequest(BaseModel):
    message: str

def predict_email(message):
    text_vec = vectorizer.transform([message])
    prediction = model.predict(text_vec)[0]
    probability = model.predict_proba(text_vec)[0][1]

    return {'prediction': 'spam' if prediction == 1 else 'ham', 'probability': round(probability,3)}

@app.get("/")
def home():
    return {"message": "Welcome to the Email Spam Detection API!"}

@app.post("/predict")
def predict(user_input: EmailRequest):
    result = predict_email(user_input.message)
    return result