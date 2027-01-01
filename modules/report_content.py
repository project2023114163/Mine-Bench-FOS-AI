
import pandas as pd
import numpy as np


def safe_value(value, digits=4):
    try:
        if isinstance(value, (int, float, np.integer, np.floating)):
            return round(float(value), digits)
        return str(value)
    except Exception:
        return str(value)


def build_report_sections(state):
    sections = []

    def add(title, content=None, bullets=None, tables=None):
        sections.append({
            "title": title,
            "content": content or [],
            "bullets": bullets or [],
            "tables": tables or []
        })

    # 1. Introduction
    add(
        "Introduction",
        [
            "Open-pit mining involves the excavation of rock and soil "
            "in successive benches. The stability of individual benches "
            "is an important consideration in mine slope management.",
            "The Factor of Safety (FOS) is commonly used in geotechnical "
            "engineering to express the relationship between available "
            "resisting forces and driving forces along a potential "
            "failure mechanism.",
            "This project develops an artificial intelligence-based "
            "platform for predicting mine bench FOS and examining "
            "geotechnical parameter influence through machine learning, "
            "sensitivity analysis, explainability and scenario evaluation.",
            "The developed platform is intended as a research and "
            "decision-support tool. Its predictions require independent "
            "geotechnical verification before any engineering application."
        ]
    )

    # 2. Background
    add(
        "Background of Mine Bench Stability",
        [
            "Mine bench stability is influenced by geological structure, "
            "rock mass characteristics, bench geometry, groundwater "
            "conditions, excavation practices and reinforcement measures.",
            "Potential instability mechanisms may include planar sliding, "
            "wedge failure, toppling and circular or rotational failure, "
            "depending on the geological and geometrical conditions.",
            "Geotechnical assessment therefore requires consideration "
            "of both material properties and structural discontinuities.",
            "Machine learning can identify patterns within available "
            "datasets, but it does not independently establish the "
            "physical failure mechanism of a particular slope."
        ],
        [
            "Geotechnical material properties.",
            "Bench height and slope angle.",
            "Groundwater and pore pressure conditions.",
            "Reinforcement and drainage measures.",
            "Geological discontinuities and structural orientation."
        ]
    )

    # 3. Problem statement
    add(
        "Problem Statement and Research Objectives",
        [
            "Conventional slope stability assessment requires "
            "geotechnical investigation, engineering interpretation "
            "and suitable analytical or numerical methods.",
            "The present project investigates whether a trained "
            "machine learning model can estimate FOS from the "
            "available input parameters and provide an interactive "
            "environment for analysing alternative scenarios."
        ],
        [
            "Develop a machine learning-based mine bench FOS prediction system.",
            "Examine the influence of geotechnical input parameters.",
            "Apply SHAP-based methods to interpret model predictions.",
            "Evaluate alternative input and reinforcement scenarios.",
            "Integrate prediction and analysis into a dashboard.",
            "Identify limitations and requirements for future validation."
        ]
    )

    # 4. FOS fundamentals
    add(
        "Fundamentals of Factor of Safety",
        [
            "In general geotechnical engineering terminology, the "
            "Factor of Safety expresses the ratio of available "
            "resistance to the corresponding driving action.",
            "For a simplified limit-equilibrium representation, "
            "the relationship may be expressed as:"
        ],
        [
            "FOS = Resisting forces / Driving forces",
            "For moment equilibrium: FOS = Resisting moments / Driving moments",
            "The applicable formulation depends on the selected "
            "stability method and failure mechanism.",
            "A predicted FOS from a machine learning model is not "
            "automatically equivalent to a limit-equilibrium result."
        ]
    )

    # 5. Geotechnical parameters
    add(
        "Geotechnical Parameters Considered",
        [
            "The model uses eight input features representing "
            "material properties, bench geometry, pore pressure "
            "and reinforcement information."
        ],
        [
            "Unit weight (kN/m³): represents the weight per unit volume.",
            "Cohesion (kPa): represents the cohesive component of shear strength.",
            "Internal friction angle (degrees): represents frictional shear resistance.",
            "Slope angle (degrees): describes the inclination of the slope.",
            "Slope height (m): represents the vertical bench or slope dimension.",
            "Pore water pressure ratio: represents the modelled influence of pore pressure.",
            "Reinforcement type: categorical reinforcement input.",
            "Reinforcement numeric: numerical representation used by the model."
        ]
    )

    # 6. Dataset
    add(
        "Dataset Description and Preparation",
        [
            "The project uses the supplied training dataset named "
            "train9k.xlsx. The dataset contains geotechnical input "
            "features and a target variable representing Factor of Safety.",
            "The training dataset contains 8,999 observations and "
            "eight model input features. The data source and its "
            "field provenance must be independently documented "
            "before the results are interpreted as site-specific evidence.",
            "The target variable has an observed upper limit of 3.0 "
            "in the supplied training data. This ceiling is important "
            "when interpreting predictions near the upper boundary."
        ],
        [
            "Training observations: 8,999.",
            "Input features: 8.",
            "Target variable: Factor of Safety.",
            "Dataset file: train9k.xlsx.",
            "Independent field validation has not been established "
            "by the information currently available."
        ]
    )

    # 7. Machine learning methodology
    add(
        "Machine Learning Methodology",
        [
            "The project uses a trained machine learning regression "
            "pipeline to estimate FOS from the supplied input features.",
            "The saved pipeline includes preprocessing and a "
            "regression estimator. Keeping preprocessing within "
            "the pipeline ensures that incoming prediction data "
            "is processed using the fitted transformations.",
            "The trained model is loaded from the saved model file "
            "and used for prediction and scenario evaluation.",
            "The training process, hyperparameter selection and "
            "independent test protocol should be documented using "
            "the original training records and experiment logs."
        ],
        [
            "Input data preparation.",
            "Feature preprocessing.",
            "Regression model inference.",
            "Predicted FOS generation.",
            "Interpretation and engineering review."
        ]
    )

    # 8. Model performance
    metrics = pd.DataFrame([
        ["R²", 0.998002],
        ["MAE", 0.017525],
        ["MSE", 0.000897],
        ["RMSE", 0.029951],
        ["MAPE (%)", 0.9360]
    ], columns=["Evaluation Metric", "Recorded Value"])

    add(
        "Model Performance Evaluation",
        [
            "The recorded model evaluation metrics indicate a close "
            "agreement between predicted and reference target values "
            "within the evaluated dataset.",
            "R² describes the proportion of target variance explained "
            "by the model under the evaluation conditions. MAE and "
            "RMSE express prediction error in the target variable's "
            "units, while MSE represents the mean squared error.",
            "These metrics should be interpreted in the context of "
            "the dataset composition, train-test separation and "
            "target distribution. The upper target concentration "
            "at 3.0 may influence apparent model performance.",
            "The recorded MAPE is an error metric and must not be "
            "interpreted as classification accuracy."
        ],
        tables=[metrics]
    )

    # 9. Prediction
    prediction = state.get("last_prediction")
    inputs = state.get("last_inputs", {})

    prediction_tables = []
    prediction_text = [
        "The prediction module accepts geotechnical and reinforcement "
        "parameters and returns an estimated Factor of Safety."
    ]

    if prediction is not None:
        prediction_text.append(
            f"The latest recorded model prediction is "
            f"{safe_value(prediction, 6)}."
        )

    if isinstance(inputs, dict) and inputs:
        prediction_tables.append(
            pd.DataFrame(
                [{"Parameter": k, "Input value": v}
                 for k, v in inputs.items()]
            )
        )

    add(
        "Mine Bench Factor of Safety Prediction",
        prediction_text,
        [
            "The prediction represents model output for the submitted inputs.",
            "The result should be checked against site investigation "
            "and an appropriate engineering stability assessment."
        ],
        prediction_tables
    )

    # 10. Sensitivity
    sensitivity = state.get("sensitivity_summary")

    sensitivity_tables = []
    if isinstance(sensitivity, pd.DataFrame):
        sensitivity_tables.append(sensitivity.copy())
    elif isinstance(sensitivity, (dict, list)):
        try:
            sensitivity_tables.append(pd.DataFrame(sensitivity))
        except Exception:
            pass

    add(
        "Sensitivity Analysis",
        [
            "Sensitivity analysis examines changes in model-predicted "
            "FOS when selected input parameters are varied.",
            "In a one-factor-at-a-time approach, one input parameter "
            "is changed while the remaining baseline inputs are held "
            "constant. The resulting prediction changes describe "
            "the response of the trained model to those variations.",
            "Model sensitivity should not automatically be interpreted "
            "as a causal physical relationship. Input interactions "
            "and the validity of the selected parameter ranges "
            "must also be considered."
        ],
        tables=sensitivity_tables
    )

    # 11. Global SHAP
    importance = state.get("global_shap_importance")
    shap_tables = []

    if isinstance(importance, pd.DataFrame):
        shap_tables.append(importance.copy())

    add(
        "Global SHAP Model Explainability",
        [
            "SHAP (SHapley Additive exPlanations) provides a framework "
            "for attributing model output to individual input features.",
            "Global feature importance summarises feature contributions "
            "across the analysed observations. It provides insight "
            "into which variables influence the trained model output.",
            "SHAP importance describes model attribution and does not "
            "prove that a feature causes a corresponding physical "
            "change in slope stability."
        ],
        tables=shap_tables
    )

    # 12. Individual SHAP
    individual = state.get("individual_shap_explanation")
    individual_tables = []
    individual_text = [
        "Individual SHAP analysis examines feature contributions "
        "for a particular model prediction."
    ]

    if isinstance(individual, dict):
        if "prediction" in individual:
            individual_text.append(
                f"Recorded individual prediction: "
                f"{safe_value(individual['prediction'])}."
            )
        if "baseline" in individual:
            individual_text.append(
                f"Recorded SHAP baseline: "
                f"{safe_value(individual['baseline'])}."
            )
        contributions = individual.get("contributions")
        if isinstance(contributions, pd.DataFrame):
            individual_tables.append(contributions.copy())

    add(
        "Individual Prediction Explanation",
        individual_text,
        tables=individual_tables
    )

    # 13. Gemini
    gemini_text = []
    for key in state.keys():
        if "gemini" in str(key).lower():
            value = state.get(key)
            if isinstance(value, str) and value.strip():
                gemini_text.append(value.strip())

    add(
        "AI-Assisted Interpretation",
        gemini_text or [
            "No stored Gemini interpretation was available when "
            "the report content was generated. This section can "
            "be populated when an interpretation is saved in "
            "the application session state."
        ],
        [
            "AI-generated interpretations should be reviewed for "
            "technical accuracy and consistency with the input data."
        ]
    )

    # 14. Optimisation
    optimisation = state.get("opt_combined")
    opt_tables = []

    if isinstance(optimisation, pd.DataFrame):
        opt_tables.append(optimisation.head(20).copy())

    add(
        "Scenario Optimisation and Domain Screening",
        [
            "Scenario optimisation evaluates alternative combinations "
            "of model input parameters using the trained regression pipeline.",
            "The project also applies statistical domain screening "
            "to examine whether generated scenarios fall within "
            "the statistical range represented by the training data.",
            "Statistical screening is not a substitute for geological "
            "assessment, physical feasibility checks or numerical "
            "slope stability analysis."
        ],
        tables=opt_tables
    )

    # 15. Scenario ranking and reinforcement
    ranking = state.get("opt_ranked", {})
    ranking_tables = []

    if isinstance(ranking, dict):
        for key in ["highest_scenarios", "lowest_scenarios"]:
            value = ranking.get(key)
            if isinstance(value, pd.DataFrame):
                ranking_tables.append(value.copy())

    add(
        "Scenario Ranking and Comparison",
        [
            "Scenario ranking organises generated cases according "
            "to their predicted FOS values. The highest and lowest "
            "ranked cases provide a comparison of model outputs "
            "within the generated scenario set.",
            "Ranking is a computational comparison and does not "
            "establish that a scenario is physically implementable."
        ],
        tables=ranking_tables
    )

    reinforcement = state.get("opt_controlled")
    reinforcement_tables = []

    if isinstance(reinforcement, pd.DataFrame):
        reinforcement_tables.append(reinforcement.head(40).copy())

    summary = state.get("opt_summary", {})
    if isinstance(summary, dict):
        rs = summary.get("reinforcement_summary")
        if isinstance(rs, pd.DataFrame):
            reinforcement_tables.append(rs.copy())

    add(
        "Controlled Reinforcement Scenario Evaluation",
        [
            "Controlled reinforcement evaluation compares alternative "
            "reinforcement categories under generated base conditions.",
            "The predicted differences reflect the behaviour of the "
            "trained model for the selected feature representations.",
            "Small numerical differences should not be treated as "
            "proof of equal physical performance or as evidence "
            "that one reinforcement method is universally superior."
        ],
        tables=reinforcement_tables
    )

    # 16. Discussion and limitations
    add(
        "Engineering Discussion and Limitations",
        [
            "The developed platform integrates prediction, sensitivity "
            "analysis, explainability and scenario evaluation within "
            "a single application.",
            "The usefulness of the results depends on the quality, "
            "representativeness and provenance of the training data.",
            "The concentration of target values at the upper limit "
            "of 3.0 restricts the ability to distinguish predictions "
            "that approach or exceed that boundary.",
            "Statistical domain screening identifies differences "
            "from the training-data distribution but does not "
            "confirm geological or engineering feasibility."
        ],
        [
            "Independent field validation is required.",
            "The model does not replace limit-equilibrium or numerical analysis.",
            "SHAP values represent model attribution, not causation.",
            "Reinforcement categories require physically meaningful definitions.",
            "Site-specific geological structures and groundwater conditions "
            "must be considered separately.",
            "Predicted FOS must not be used alone for mine design approval."
        ]
    )

    # 17. Conclusion
    add(
        "Conclusion and Future Scope",
        [
            "The project demonstrates an integrated machine learning "
            "framework for mine bench Factor of Safety prediction "
            "and model-based scenario evaluation.",
            "The dashboard combines prediction, sensitivity analysis, "
            "SHAP explainability, AI-assisted interpretation and "
            "scenario optimisation.",
            "The developed system provides a research-oriented "
            "decision-support environment. Its outputs require "
            "independent engineering verification before application "
            "to operational mine slope design."
        ],
        [
            "Validate the model using independently sourced field data.",
            "Expand the dataset across geological and geotechnical conditions.",
            "Investigate target saturation and prediction uncertainty.",
            "Incorporate physically constrained scenario generation.",
            "Compare predictions with suitable numerical and "
            "limit-equilibrium analyses."
        ]
    )

    return sections
