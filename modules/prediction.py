from pathlib import Path

import os
import joblib
import pandas as pd

PROJECT_DIR = str(Path(__file__).resolve().parent.parent)
MODEL_PATH = os.path.join(
    PROJECT_DIR,
    "models",
    "best_model_bench_factor_of_safety_fs.pkl"
)

model_a = joblib.load(MODEL_PATH)

FEATURES_A = [
    "Unit Weight (kN/mÂ³)",
    "Cohesion (kPa)",
    "Internal Friction Angle (Â°)",
    "Slope Angle (Â°)",
    "Slope Height (m)",
    "Pore Water Pressure Ratio",
    "Reinforcement Type",
    "Reinforcement Numeric"
]


def predict_model_a(inputs):

    data = inputs.copy()

    # Keep Reinforcement Type as a categorical string
    # Keep Reinforcement Numeric as a numerical value

    input_df = pd.DataFrame([data], columns=FEATURES_A)

    prediction = model_a.predict(input_df)[0]

    return float(prediction)
