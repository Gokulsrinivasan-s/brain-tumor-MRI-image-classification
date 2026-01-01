from flask import Flask, render_template, request
import cv2 as cv
import numpy as np
import pickle
import os

app = Flask(__name__)

model = pickle.load(open("brain_tumor_model.pkl", "rb"))

label_map = {
    0: "Glioma",
    1: "Meningioma",
    2: "Pituitary",
    3: "Healthy"
}


@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    prediction = None

    if "image" not in request.files:
        return render_template("index.html", prediction="No file uploaded")

    file = request.files["image"]

    if file.filename == "":
        return render_template("index.html", prediction="No file selected")


    file_path = os.path.join("static", "uploaded.jpg")
    file.save(file_path)


    img = cv.imread(file_path, cv.IMREAD_GRAYSCALE)

    
    img = cv.resize(img, (28, 28))
    features = img.flatten().reshape(1, -1) / 255.0


    pred = model.predict(features)[0]
    prediction = label_map[pred]

    return render_template("index.html", prediction=prediction, image_path=file_path)


if __name__ == "__main__":
    app.run(debug=True)
