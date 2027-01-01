
import numpy as np
import pandas as pd
import plotly.express as px

from modules.prediction import predict_model_a


FEATURES = {
    "Unit Weight (kN/mÂ³)": (15, 25),
    "Cohesion (kPa)": (5, 50),
    "Internal Friction Angle (Â°)": (20, 45),
    "Slope Angle (Â°)": (10, 60),
    "Slope Height (m)": (5, 50),
    "Pore Water Pressure Ratio": (0, 1)
}


def perform_sensitivity_analysis(
    baseline_inputs,
    parameter,
    steps=30
):
    """
    One-at-a-time sensitivity analysis.

    Varies one input parameter while keeping all
    remaining parameters at their baseline values.
    """

    if parameter not in FEATURES:
        raise ValueError("Invalid sensitivity parameter")

    minimum, maximum = FEATURES[parameter]

    values = np.linspace(minimum, maximum, steps)

    results = []

    for value in values:

        inputs = baseline_inputs.copy()
        inputs[parameter] = float(value)

        fos = predict_model_a(inputs)

        results.append({
            "Parameter": parameter,
            "Parameter Value": value,
            "Predicted FOS": fos
        })

    return pd.DataFrame(results)


def calculate_sensitivity_summary(results):

    return {
        "Minimum FOS": results["Predicted FOS"].min(),
        "Maximum FOS": results["Predicted FOS"].max(),
        "FOS Change": (
            results["Predicted FOS"].max()
            - results["Predicted FOS"].min()
        )
    }


def create_sensitivity_plot(results):

    fig = px.line(
        results,
        x="Parameter Value",
        y="Predicted FOS",
        markers=True,
        title=f"Sensitivity of FOS to {results['Parameter'].iloc[0]}"
    )

    fig.update_layout(
        template="plotly_white",
        xaxis_title=results["Parameter"].iloc[0],
        yaxis_title="Predicted Factor of Safety"
    )

    return fig

