import pickle

model = pickle.load(open('model/model.pkl', 'rb'))
vectorizer = pickle.load(open('model/vectorizer.pkl', 'rb'))

def predict_email(email_text):

    text_vec = vectorizer.transform([email_text])
    prediction = model.predict(text_vec)[0]

    return 'spam' if prediction == 1 else 'ham'


if __name__ == "__main__":
    email_text = input("Enter the email text: ")
    result = predict_email(email_text)
    print(f'The email is classified as: {result}')