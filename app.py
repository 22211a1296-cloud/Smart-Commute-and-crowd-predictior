from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Load model
model = joblib.load("crowd_model.pkl")
encoder = joblib.load("encoder.pkl")

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None

    if request.method == "POST":
        hour = int(request.form["hour"])
        traffic = int(request.form["traffic"])
        users = int(request.form["users"])

        data = np.array([[hour, traffic, users]])
        result = model.predict(data)
        prediction = encoder.inverse_transform(result)[0]

    return render_template("index.html", prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)
