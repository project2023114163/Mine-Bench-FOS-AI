
import os
import pandas as pd
from google import genai
from google.genai import types

DEFAULT_MODEL = "gemini-3.5-flash-lite"


def get_gemini_client():
    # Read the API key inherited from the Colab notebook environment.
    api_key = os.environ.get("GEMINI_API_KEY")

    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is missing from the application environment."
        )

    return genai.Client(api_key=api_key)


def explain_model_output(
    prediction,
    baseline,
    contributions,
    question="Explain this mine bench FOS prediction."
):
    client = get_gemini_client()

    if isinstance(contributions, pd.DataFrame):
        contributions = contributions.to_dict(orient="records")

    prompt = f"""
You are a professional mining engineering AI assistant.

Analyse the following actual machine learning results.

PREDICTED FACTOR OF SAFETY: {prediction}

SHAP BASELINE: {baseline}

FEATURE CONTRIBUTIONS: {contributions}

USER QUESTION: {question}

Instructions:
1. Do not modify or invent numerical predictions.
2. Explain positive and negative SHAP contributions.
3. Identify the dominant influencing features.
4. Distinguish model behaviour from physical slope behaviour.
5. Do not invent safety criteria or engineering measurements.
6. Explain limitations of the prediction.
7. Use professional mining engineering terminology.
"""

    response = client.models.generate_content(
        model=os.getenv("GEMINI_MODEL", DEFAULT_MODEL),
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.2
        )
    )

    return response.text
