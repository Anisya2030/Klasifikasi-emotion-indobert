from flask import Flask, render_template, request
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

app = Flask(__name__)

# Load model dan tokenizer
model_path = "indobert_emotion_model"

tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForSequenceClassification.from_pretrained(model_path)

# Label emosi
labels = ['anger', 'fear', 'happy', 'love', 'sadness']


@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    text = ""

    if request.method == 'POST':
        text = request.form['text']

        inputs = tokenizer(
            text,
            return_tensors='pt',
            truncation=True,
            padding=True,
            max_length=128
        )

        with torch.no_grad():
            outputs = model(**inputs)

        pred = torch.argmax(outputs.logits, dim=1).item()
        prediction = labels[pred]

    return render_template(
        'index.html',
        prediction=prediction,
        text=text
    )


if __name__ == '__main__':
    app.run(debug=True)