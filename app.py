from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Load your trained XGBoost model
model = joblib.load("Coastal_Data_System.pkl")

@app.route("/")
def index():
    return render_template("predict.html", prediction=None)

@app.route("/predict", methods=["POST"])
def predict():
    try:
        hmax          = float(request.form["Hmax"])
        tz            = float(request.form["Tz"])
        tp            = float(request.form["Tp"])
        peak_dir      = float(request.form["Peak Direction"])
        sst           = float(request.form["SST"])
        year          = int(request.form["Year"])
        month         = int(request.form["Month"])
        day           = int(request.form["Day"])
        hour          = int(request.form["Hour"])

        # Feature order must match training:
        # [Hmax, Tz, Tp, Peak Direction, SST, year, month, day, hour]
        features = np.array([[hmax, tz, tp, peak_dir, sst, year, month, day, hour]])

        # XGBoost was trained with 0-indexed labels (y - 1),
        # so add 1 back to get the original sea-state class.
        raw_pred  = model.predict(features)[0]
        sea_state = int(raw_pred) + 1          # classes 1-4
        # Clamp to valid range just in case
        sea_state = max(0, min(4, sea_state))

    except Exception as e:
        print(f"Prediction error: {e}")
        sea_state = None

    return render_template("predict.html", prediction=sea_state)


if __name__ == "__main__":
    app.run(debug=True)
