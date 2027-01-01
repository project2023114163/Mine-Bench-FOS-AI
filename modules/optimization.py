from pathlib import Path

import os
import joblib
import pandas as pd
import numpy as np

# --------------------------------------------------
# PATH CONFIGURATION
# --------------------------------------------------

PROJECT_DIR = str(Path(__file__).resolve().parent.parent)

MODEL_PATH = os.path.join(
    PROJECT_DIR,
    "models",
    "best_model_bench_factor_of_safety_fs.pkl"
)

# --------------------------------------------------
# MODEL CONFIGURATION
# --------------------------------------------------

FEATURES = [
    "Unit Weight (kN/mÂ³)",
    "Cohesion (kPa)",
    "Internal Friction Angle (Â°)",
    "Slope Angle (Â°)",
    "Slope Height (m)",
    "Pore Water Pressure Ratio",
    "Reinforcement Type",
    "Reinforcement Numeric"
]

REINFORCEMENT_MAPPING = {
    "Retaining Wall": 0,
    "Soil Nailing": 1,
    "Geosynthetics": 2,
    "Drainage": 3
}

PARAMETER_BOUNDS = {
    "Unit Weight (kN/mÂ³)": (15.0, 25.0),
    "Cohesion (kPa)": (5.0, 50.0),
    "Internal Friction Angle (Â°)": (20.0, 45.0),
    "Slope Angle (Â°)": (10.0, 60.0),
    "Slope Height (m)": (5.0, 50.0),
    "Pore Water Pressure Ratio": (0.0, 1.0)
}


# --------------------------------------------------
# LOAD TRAINED MODEL
# --------------------------------------------------

def load_optimization_model():

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    return joblib.load(MODEL_PATH)


# --------------------------------------------------
# VALIDATE INPUT PARAMETERS
# --------------------------------------------------

def validate_scenario(scenario):

    missing = [
        feature for feature in FEATURES
        if feature not in scenario
    ]

    if missing:
        raise ValueError(
            f"Missing input features: {missing}"
        )

    for parameter, (minimum, maximum) in PARAMETER_BOUNDS.items():

        value = scenario[parameter]

        if not minimum <= value <= maximum:
            raise ValueError(
                f"{parameter} must be between "
                f"{minimum} and {maximum}"
            )

    reinforcement = scenario["Reinforcement Type"]

    if reinforcement not in REINFORCEMENT_MAPPING:
        raise ValueError(
            f"Invalid reinforcement type: {reinforcement}"
        )

    expected_code = REINFORCEMENT_MAPPING[reinforcement]

    if scenario["Reinforcement Numeric"] != expected_code:
        raise ValueError(
            "Reinforcement Type and Numeric code do not match."
        )

    return True


# --------------------------------------------------
# PREDICT FOS FOR A SCENARIO
# --------------------------------------------------

def predict_scenario(scenario):

    validate_scenario(scenario)

    model = load_optimization_model()

    input_df = pd.DataFrame(
        [scenario],
        columns=FEATURES
    )

    prediction = float(model.predict(input_df)[0])

    return {
        "Predicted FOS": prediction,
        "Upper Limit Warning": prediction >= 2.99
    }


# --------------------------------------------------
# GENERATE MULTIPLE OPTIMISATION SCENARIOS
# --------------------------------------------------

def generate_scenarios(number_of_scenarios=100, random_state=42):

    if number_of_scenarios <= 0:
        raise ValueError(
            "Number of scenarios must be greater than zero."
        )

    rng = np.random.default_rng(random_state)

    scenarios = []

    reinforcement_types = list(
        REINFORCEMENT_MAPPING.keys()
    )

    for i in range(number_of_scenarios):

        reinforcement = rng.choice(
            reinforcement_types
        )

        scenario = {
            "Unit Weight (kN/mÂ³)": rng.uniform(15, 25),
            "Cohesion (kPa)": rng.uniform(5, 50),
            "Internal Friction Angle (Â°)": rng.uniform(20, 45),
            "Slope Angle (Â°)": rng.uniform(10, 60),
            "Slope Height (m)": rng.uniform(5, 50),
            "Pore Water Pressure Ratio": rng.uniform(0, 1),
            "Reinforcement Type": reinforcement,
            "Reinforcement Numeric": REINFORCEMENT_MAPPING[reinforcement]
        }

        scenarios.append(scenario)

    return pd.DataFrame(
        scenarios,
        columns=FEATURES
    )


# --------------------------------------------------
# PREDICT ALL GENERATED SCENARIOS
# --------------------------------------------------

def evaluate_scenarios(scenarios):

    if not isinstance(scenarios, pd.DataFrame):
        raise TypeError(
            "Scenarios must be supplied as a pandas DataFrame."
        )

    if scenarios.empty:
        raise ValueError("Scenario dataset is empty.")

    model = load_optimization_model()

    # Validate every scenario
    for _, row in scenarios.iterrows():
        validate_scenario(row.to_dict())

    predictions = model.predict(
        scenarios[FEATURES]
    )

    results = scenarios.copy()

    results["Predicted FOS"] = predictions

    results["Upper Limit Warning"] = (
        results["Predicted FOS"] >= 2.99
    )

    return results


# --------------------------------------------------
# RANK AND COMPARE SCENARIOS
# --------------------------------------------------

def rank_scenarios(results, top_n=10):

    if not isinstance(results, pd.DataFrame):
        raise TypeError("Results must be a DataFrame.")

    if "Predicted FOS" not in results.columns:
        raise ValueError("Predicted FOS column is missing.")

    if top_n <= 0:
        raise ValueError("top_n must be greater than zero.")

    # Highest predicted FOS
    highest = results.sort_values(
        by="Predicted FOS",
        ascending=False
    ).head(top_n).copy()

    # Lowest predicted FOS
    lowest = results.sort_values(
        by="Predicted FOS",
        ascending=True
    ).head(top_n).copy()

    return {
        "highest_scenarios": highest.reset_index(drop=True),
        "lowest_scenarios": lowest.reset_index(drop=True)
    }


# --------------------------------------------------
# REINFORCEMENT CATEGORY COMPARISON
# --------------------------------------------------

def compare_reinforcement_types(results):

    if "Reinforcement Type" not in results.columns:
        raise ValueError("Reinforcement Type column is missing.")

    comparison = (
        results.groupby("Reinforcement Type")
        ["Predicted FOS"]
        .agg(
            Scenario_Count="count",
            Mean_FOS="mean",
            Minimum_FOS="min",
            Maximum_FOS="max",
            Standard_Deviation="std"
        )
        .reset_index()
    )

    return comparison.sort_values(
        by="Mean_FOS",
        ascending=False
    ).reset_index(drop=True)


# --------------------------------------------------
# CONTROLLED REINFORCEMENT COMPARISON
# --------------------------------------------------

def generate_controlled_reinforcement_scenarios(
    number_of_base_scenarios=100,
    random_state=42
):

    if number_of_base_scenarios <= 0:
        raise ValueError(
            "Number of base scenarios must be positive."
        )

    rng = np.random.default_rng(random_state)

    reinforcement_types = list(
        REINFORCEMENT_MAPPING.keys()
    )

    scenarios = []

    for scenario_id in range(number_of_base_scenarios):

        # Generate one common geotechnical condition
        base = {
            "Unit Weight (kN/mÂ³)": rng.uniform(15, 25),
            "Cohesion (kPa)": rng.uniform(5, 50),
            "Internal Friction Angle (Â°)": rng.uniform(20, 45),
            "Slope Angle (Â°)": rng.uniform(10, 60),
            "Slope Height (m)": rng.uniform(5, 50),
            "Pore Water Pressure Ratio": rng.uniform(0, 1)
        }

        # Apply all four reinforcement categories
        for reinforcement in reinforcement_types:

            scenario = base.copy()

            scenario["Reinforcement Type"] = reinforcement

            scenario["Reinforcement Numeric"] = (
                REINFORCEMENT_MAPPING[reinforcement]
            )

            scenario["Base Scenario ID"] = scenario_id

            scenarios.append(scenario)

    return pd.DataFrame(scenarios)


# --------------------------------------------------
# CONTROLLED REINFORCEMENT ANALYSIS
# --------------------------------------------------

def analyse_controlled_reinforcement(results):

    required = [
        "Base Scenario ID",
        "Reinforcement Type",
        "Predicted FOS"
    ]

    if not all(col in results.columns for col in required):
        raise ValueError("Required columns are missing.")

    comparison = (
        results.groupby("Reinforcement Type")
        ["Predicted FOS"]
        .agg(["count", "mean", "min", "max", "std"])
        .reset_index()
    )

    paired = results.pivot(
        index="Base Scenario ID",
        columns="Reinforcement Type",
        values="Predicted FOS"
    )

    paired_differences = (
        paired.subtract(
            paired["Retaining Wall"],
            axis=0
        )
    )

    return comparison, paired, paired_differences


# --------------------------------------------------
# REINFORCEMENT WIN FREQUENCY AND EFFECT SIZE
# --------------------------------------------------

def reinforcement_effect_summary(controlled_results):

    paired = controlled_results.pivot(
        index="Base Scenario ID",
        columns="Reinforcement Type",
        values="Predicted FOS"
    )

    # Count the number of times each category
    # produces the highest prediction.
    winners = paired.idxmax(axis=1)

    win_frequency = (
        winners.value_counts()
        .reindex(
            list(REINFORCEMENT_MAPPING.keys()),
            fill_value=0
        )
        .rename("Highest Prediction Count")
        .reset_index()
    )

    win_frequency.columns = [
        "Reinforcement Type",
        "Highest Prediction Count"
    ]

    win_frequency["Percentage"] = (
        win_frequency["Highest Prediction Count"]
        / len(paired) * 100
    )

    # Range of predictions across reinforcement types
    paired["Reinforcement Prediction Range"] = (
        paired.max(axis=1) - paired.min(axis=1)
    )

    effect_statistics = (
        paired["Reinforcement Prediction Range"]
        .describe()
    )

    return win_frequency, effect_statistics


# --------------------------------------------------
# OPTIMISATION VISUALISATIONS
# --------------------------------------------------

import matplotlib.pyplot as plt
import seaborn as sns


def plot_fos_distribution(results):

    fig, ax = plt.subplots(figsize=(9, 5))

    sns.histplot(
        data=results,
        x="Predicted FOS",
        bins=25,
        kde=True,
        ax=ax
    )

    ax.axvline(
        3.0,
        linestyle="--",
        label="Training target ceiling = 3.0"
    )

    ax.set_title("Distribution of Predicted Factor of Safety")
    ax.set_xlabel("Predicted Factor of Safety")
    ax.set_ylabel("Number of Scenarios")
    ax.legend()

    plt.tight_layout()

    return fig


def plot_reinforcement_comparison(controlled_results):

    comparison = (
        controlled_results.groupby("Reinforcement Type")
        ["Predicted FOS"]
        .mean()
        .sort_values(ascending=False)
    )

    fig, ax = plt.subplots(figsize=(9, 5))

    sns.barplot(
        x=comparison.index,
        y=comparison.values,
        ax=ax
    )

    ax.set_title("Mean Predicted FOS by Reinforcement Type")
    ax.set_xlabel("Reinforcement Type")
    ax.set_ylabel("Mean Predicted FOS")

    plt.xticks(rotation=15)

    plt.tight_layout()

    return fig


def plot_paired_reinforcement_difference(controlled_results):

    paired = controlled_results.pivot(
        index="Base Scenario ID",
        columns="Reinforcement Type",
        values="Predicted FOS"
    )

    reference = paired["Retaining Wall"]

    differences = paired.subtract(reference, axis=0)

    differences = differences.drop(
        columns=["Retaining Wall"]
    )

    fig, ax = plt.subplots(figsize=(10, 5))

    differences.plot(
        kind="box",
        ax=ax
    )

    ax.axhline(0, linestyle="--")

    ax.set_title(
        "Paired FOS Differences Relative to Retaining Wall"
    )

    ax.set_ylabel("Predicted FOS Difference")
    ax.set_xlabel("Reinforcement Type")

    plt.tight_layout()

    return fig


# --------------------------------------------------
# CONSOLIDATED OPTIMISATION SUMMARY
# --------------------------------------------------

def generate_optimization_summary(
    results,
    controlled_results
):

    if results.empty or controlled_results.empty:
        raise ValueError("Input results cannot be empty.")

    fos = results["Predicted FOS"]

    # General prediction statistics
    prediction_summary = {
        "Total Scenarios": len(results),
        "Mean FOS": float(fos.mean()),
        "Median FOS": float(fos.median()),
        "Minimum FOS": float(fos.min()),
        "Maximum FOS": float(fos.max()),
        "Standard Deviation": float(fos.std()),
        "Predictions >= 2.99": int((fos >= 2.99).sum()),
        "Upper Limit Percentage": float(
            (fos >= 2.99).mean() * 100
        )
    }

    # Highest and lowest predictions
    highest = results.loc[fos.idxmax()].to_dict()
    lowest = results.loc[fos.idxmin()].to_dict()

    # Controlled reinforcement comparison
    reinforcement_summary = (
        controlled_results.groupby("Reinforcement Type")
        ["Predicted FOS"]
        .agg(
            Mean_FOS="mean",
            Minimum_FOS="min",
            Maximum_FOS="max",
            Standard_Deviation="std"
        )
        .reset_index()
    )

    # Paired differences across reinforcement categories
    paired = controlled_results.pivot(
        index="Base Scenario ID",
        columns="Reinforcement Type",
        values="Predicted FOS"
    )

    paired_range = paired.max(axis=1) - paired.min(axis=1)

    reinforcement_effect = {
        "Mean Paired FOS Range": float(paired_range.mean()),
        "Median Paired FOS Range": float(paired_range.median()),
        "Maximum Paired FOS Range": float(paired_range.max())
    }

    return {
        "prediction_summary": prediction_summary,
        "highest_scenario": highest,
        "lowest_scenario": lowest,
        "reinforcement_summary": reinforcement_summary,
        "reinforcement_effect": reinforcement_effect
    }


# --------------------------------------------------
# TRAINING-DOMAIN VALIDITY SCREENING
# --------------------------------------------------

from sklearn.neighbors import NearestNeighbors


def prepare_domain_features(model, input_df):

    preprocessor = model.named_steps["preprocessor"]

    transformed = preprocessor.transform(input_df[FEATURES])

    feature_names = preprocessor.get_feature_names_out()

    # Retain scaled numerical features and one-hot
    # encoded reinforcement categories.
    selected_indices = [
        i for i, name in enumerate(feature_names)
        if name.startswith("num__scaler__")
        or name.startswith("cat__")
    ]

    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()

    return transformed[:, selected_indices]


def screen_scenario_domain(
    scenarios,
    training_data,
    percentile=95
):

    if not 0 < percentile <= 100:
        raise ValueError("Percentile must be between 0 and 100.")

    model = load_optimization_model()

    # Transform training and generated scenarios
    X_train = prepare_domain_features(
        model,
        training_data
    )

    X_scenarios = prepare_domain_features(
        model,
        scenarios
    )

    # Calculate nearest training neighbour for each
    # training record, excluding the record itself.
    neighbour_model = NearestNeighbors(
        n_neighbors=2,
        metric="euclidean"
    )

    neighbour_model.fit(X_train)

    training_distances, _ = neighbour_model.kneighbors(
        X_train
    )

    training_reference_distances = training_distances[:, 1]

    threshold = float(
        np.percentile(
            training_reference_distances,
            percentile
        )
    )

    # Calculate distance from each scenario to
    # its nearest training record.
    scenario_neighbour = NearestNeighbors(
        n_neighbors=1,
        metric="euclidean"
    )

    scenario_neighbour.fit(X_train)

    scenario_distances, _ = scenario_neighbour.kneighbors(
        X_scenarios
    )

    results = scenarios.copy()

    results["Nearest Training Distance"] = (
        scenario_distances[:, 0]
    )

    results["Domain Threshold"] = threshold

    results["Domain Status"] = np.where(
        results["Nearest Training Distance"] > threshold,
        "Potentially Out-of-Domain",
        "Within Screening Threshold"
    )

    return results, threshold


# --------------------------------------------------
# COMBINED FOS AND DOMAIN SCREENING
# --------------------------------------------------

def combine_optimization_screening(
    prediction_results,
    domain_results
):

    if len(prediction_results) != len(domain_results):
        raise ValueError(
            "Prediction and domain result counts do not match."
        )

    combined = prediction_results.reset_index(drop=True).copy()

    domain_columns = [
        "Nearest Training Distance",
        "Domain Threshold",
        "Domain Status"
    ]

    combined[domain_columns] = (
        domain_results[domain_columns].reset_index(drop=True)
    )

    combined["Prediction Domain Flag"] = np.where(
        combined["Domain Status"] == "Potentially Out-of-Domain",
        "Review Domain",
        "Within Screening Threshold"
    )

    combined["Combined Warning"] = np.where(
        (combined["Upper Limit Warning"]) &
        (combined["Domain Status"] == "Potentially Out-of-Domain"),
        "Upper FOS and Domain Warning",
        np.where(
            combined["Upper Limit Warning"],
            "Upper FOS Warning",
            np.where(
                combined["Domain Status"] == "Potentially Out-of-Domain",
                "Domain Warning",
                "No Statistical Screening Flag"
            )
        )
    )

    return combined
