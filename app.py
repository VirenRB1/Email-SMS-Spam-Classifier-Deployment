import os
import pickle
import string

from flask import Flask, request, render_template
from flask_cors import CORS
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

# ensure required NLTK resources are available
nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True) 
nltk.download("stopwords", quiet=True)

ps = PorterStemmer()


def transform_text(text: str) -> str:
    text = text.lower()
    text = nltk.word_tokenize(text)

    y = []
    for i in text:
        if i.isalnum():
            y.append(i)

    text = y[:]
    y.clear()

    for i in text:
        if i not in stopwords.words("english") and i not in string.punctuation:
            y.append(i)

    text = y[:]
    y.clear()

    for i in text:
        y.append(ps.stem(i))

    return " ".join(y)


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load the model and vectorizer
tfidf = pickle.load(open(os.path.join(BASE_DIR, "vectorizer.pkl"), "rb"))
model = pickle.load(open(os.path.join(BASE_DIR, "model.pkl"), "rb"))

app = Flask(__name__, template_folder=os.path.join(BASE_DIR, "templates"))
CORS(app)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        input_text = request.form.get("message", "").strip()

        if not input_text:
            return render_template("index.html", prediction=None, message="")

        transformed_text = transform_text(input_text)
        vectorized_text = tfidf.transform([transformed_text]).toarray()
        prediction = model.predict(vectorized_text)[0]
        result = "spam" if prediction == 1 else "legitimate"

        return render_template("index.html", prediction=result, message=input_text)

    except Exception as e:
        print("ERROR:", e)
        import traceback
        traceback.print_exc()
        return render_template("index.html", prediction=None, message=input_text)


if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5000)
