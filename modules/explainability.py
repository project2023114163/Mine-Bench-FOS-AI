from pathlib import Path

import os
import joblib
import shap
import pandas as pd
import matplotlib.pyplot as plt

PROJECT_DIR = str(Path(__file__).resolve().parent.parent)

MODEL_PATH = os.path.join(
    PROJECT_DIR,
    "models",
    "best_model_bench_factor_of_safety_fs.pkl"
)

DATA_PATH = os.path.join(
    PROJECT_DIR,
    "data",
    "train9k.xlsx"
)


def load_explainability_data(sample_size=1000):

    model = joblib.load(MODEL_PATH)
    df = pd.read_excel(DATA_PATH)

    X = df.drop(columns=["Factor of Safety (FS)"])

    if sample_size and sample_size < len(X):
        X = X.sample(
            n=sample_size,
            random_state=42
        )

    preprocessor = model.named_steps["preprocessor"]
    xgb_model = model.named_steps["model"]

    X_transformed = preprocessor.transform(X)

    feature_names = preprocessor.get_feature_names_out()

    X_transformed = pd.DataFrame(
        X_transformed,
        columns=feature_names,
        index=X.index
    )

    return model, xgb_model, X_transformed


def calculate_shap_values(sample_size=1000):

    model, xgb_model, X_transformed = (
        load_explainability_data(sample_size)
    )

    explainer = shap.TreeExplainer(xgb_model)

    shap_values = explainer.shap_values(
        X_transformed
    )

    return X_transformed, shap_values, explainer


def plot_shap_importance(X_transformed, shap_values):

    importance = pd.DataFrame({
        "Feature": X_transformed.columns,
        "Mean Absolute SHAP": abs(shap_values).mean(axis=0)
    })

    importance = importance.sort_values(
        "Mean Absolute SHAP",
        ascending=True
    )

    fig, ax = plt.subplots(figsize=(10, 8))

    ax.barh(
        importance["Feature"],
        importance["Mean Absolute SHAP"]
    )

    ax.set_xlabel("Mean Absolute SHAP Value")
    ax.set_title("Global Feature Importance - XGBoost")

    plt.tight_layout()

    return fig, importance


def plot_shap_summary(X_transformed, shap_values):

    fig = plt.figure(figsize=(11, 8))

    shap.summary_plot(
        shap_values,
        X_transformed,
        show=False
    )

    plt.title("SHAP Summary Plot - Factor of Safety")
    plt.tight_layout()

    return fig


def explain_individual_prediction(inputs):

    import pandas as pd
    import shap
    import joblib

    model = joblib.load(MODEL_PATH)

    input_df = pd.DataFrame([inputs])

    preprocessor = model.named_steps["preprocessor"]
    estimator = model.named_steps["model"]

    transformed = preprocessor.transform(input_df)

    feature_names = preprocessor.get_feature_names_out()

    transformed_df = pd.DataFrame(
        transformed,
        columns=feature_names
    )

    explainer = shap.TreeExplainer(estimator)

    shap_values = explainer(transformed_df)

    prediction = float(model.predict(input_df)[0])

    contributions = pd.DataFrame({
        "Transformed Feature": feature_names,
        "SHAP Contribution": shap_values.values[0]
    })

    return {
        "prediction": prediction,
        "baseline": float(explainer.expected_value),
        "contributions": contributions,
        "shap_values": shap_values
    }
