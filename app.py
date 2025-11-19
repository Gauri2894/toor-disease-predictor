import os
import pickle
from flask import Flask, request, jsonify, render_template

app = Flask(__name__)

BASE = os.path.dirname(os.path.abspath(__file__))

def load(file):
    return pickle.load(open(os.path.join(BASE, file), "rb"))

model = load("toor_model.pkl")
le_crop = load("le_crop.pkl")
le_stage = load("le_stage.pkl")
le_disease = load("le_disease.pkl")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        crop = request.form.get("crop")
        stage = request.form.get("stage")

        print("Received:", crop, stage)

        crop_enc = le_crop.transform([crop])[0]
        stage_enc = le_stage.transform([stage])[0]

        pred = model.predict([[crop_enc, stage_enc]])[0]
        disease = le_disease.inverse_transform([pred])[0]

        return jsonify({"disease": disease})

    except Exception as e:
        print("SERVER ERROR:", e)
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True)
