from pathlib import Path

import streamlit as st
import pandas as pd
import sys
import os

# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_DIR = str(Path(__file__).resolve().parent)

if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

os.chdir(PROJECT_DIR)

st.set_page_config(
    page_title="Mine Bench FOS AI",
    page_icon="⛏️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------------------------------
# MODULE IMPORTS
# --------------------------------------------------

from modules.prediction import predict_model_a

# --------------------------------------------------
# APPLICATION HEADER
# --------------------------------------------------

st.title("⛏️ Mine Bench Factor of Safety AI System")

st.markdown(
    """
    **AI-Based Mine Bench Stability Prediction and Decision Support System**

    An integrated platform for predicting bench Factor of Safety (FOS),
    analysing geotechnical parameters and evaluating reinforcement scenarios.
    """
)

st.divider()

# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Module",
    [
        "FOS Prediction",
        "Sensitivity Analysis",
        "Model Explainability",
        "Gemini AI Assistant",
        "Optimisation",
        "Technical Report"
    ]
)

st.sidebar.divider()

st.sidebar.caption(
    "Mine Bench FOS AI | Research Project"
)

# --------------------------------------------------
# FOS PREDICTION PAGE
# --------------------------------------------------

if page == "FOS Prediction":

    st.header("Bench Factor of Safety Prediction")

    st.write(
        "Enter the geotechnical and reinforcement parameters "
        "to estimate the Factor of Safety using the trained ML model."
    )

    st.subheader("Geotechnical Parameters")

    col1, col2 = st.columns(2)

    with col1:

        unit_weight = st.number_input(
            "Unit Weight (kN/m³)",
            min_value=15.0,
            max_value=25.0,
            value=20.0,
            step=0.1
        )

        cohesion = st.number_input(
            "Cohesion (kPa)",
            min_value=5.0,
            max_value=50.0,
            value=30.0,
            step=0.5
        )

        friction_angle = st.number_input(
            "Internal Friction Angle (°)",
            min_value=20.0,
            max_value=45.0,
            value=32.0,
            step=0.5
        )

    with col2:

        slope_angle = st.number_input(
            "Slope Angle (°)",
            min_value=10.0,
            max_value=60.0,
            value=35.0,
            step=0.5
        )

        slope_height = st.number_input(
            "Slope Height (m)",
            min_value=5.0,
            max_value=50.0,
            value=25.0,
            step=0.5
        )

        pwp_ratio = st.number_input(
            "Pore Water Pressure Ratio",
            min_value=0.0,
            max_value=1.0,
            value=0.3,
            step=0.01
        )

    st.subheader("Reinforcement Parameters")

    reinforcement_mapping = {
        "Retaining Wall": 0,
        "Soil Nailing": 1,
        "Geosynthetics": 2,
        "Drainage": 3
    }

    reinforcement_type = st.selectbox(
        "Select Reinforcement Type",
        list(reinforcement_mapping.keys())
    )

    reinforcement_numeric = reinforcement_mapping[
        reinforcement_type
    ]

    st.divider()

    # --------------------------------------------------
    # PREDICTION
    # --------------------------------------------------

    if st.button(
        "Predict Factor of Safety",
        type="primary",
        use_container_width=True
    ):

        inputs = {
            "Unit Weight (kN/mÂ³)": unit_weight,
            "Cohesion (kPa)": cohesion,
            "Internal Friction Angle (Â°)": friction_angle,
            "Slope Angle (Â°)": slope_angle,
            "Slope Height (m)": slope_height,
            "Pore Water Pressure Ratio": pwp_ratio,
            "Reinforcement Type": reinforcement_type,
            "Reinforcement Numeric": reinforcement_numeric
        }

        try:

            predicted_fos = predict_model_a(inputs)

            st.session_state["last_prediction"] = predicted_fos
            st.session_state["last_inputs"] = inputs

            st.subheader("Prediction Result")

            st.metric(
                label="Predicted Factor of Safety",
                value=f"{predicted_fos:.4f}"
            )

            if predicted_fos >= 2.99:
                st.warning(
                    "Upper model prediction limit warning: "
                    "the prediction is close to or above the "
                    "training target ceiling of 3.0."
                )

            st.info(
                "This is an ML-based research prediction. "
                "It is not an independent slope stability analysis "
                "or a declaration of bench safety."
            )

            st.subheader("Input Parameters")

            st.dataframe(
                pd.DataFrame(
                    list(inputs.items()),
                    columns=["Parameter", "Input Value"]
                ),
                use_container_width=True,
                hide_index=True
            )

        except Exception as error:

            st.error(
                f"Prediction failed: {str(error)}"
            )

# --------------------------------------------------
# OTHER MODULES - TO BE DEVELOPED
# --------------------------------------------------

elif page == "Sensitivity Analysis":

    from modules import sensitivity

    st.header("Sensitivity Analysis")

    st.markdown(
        "Evaluate how individual geotechnical parameters influence "
        "the predicted Factor of Safety using One-at-a-Time analysis."
    )

    # Baseline inputs
    default_inputs = {
        "Unit Weight (kN/mÂ³)": 20.0,
        "Cohesion (kPa)": 30.0,
        "Internal Friction Angle (Â°)": 32.0,
        "Slope Angle (Â°)": 35.0,
        "Slope Height (m)": 25.0,
        "Pore Water Pressure Ratio": 0.3,
        "Reinforcement Type": "Retaining Wall",
        "Reinforcement Numeric": 0
    }

    baseline_inputs = st.session_state.get(
        "last_inputs",
        default_inputs
    ).copy()

    st.subheader("Baseline Geotechnical Parameters")

    st.caption(
        "The latest prediction inputs are used as the baseline. "
        "If no prediction has been performed, default values are used."
    )

    baseline_df = pd.DataFrame(
        list(baseline_inputs.items()),
        columns=["Parameter", "Baseline Value"]
    )

    st.dataframe(
        baseline_df,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    st.subheader("Sensitivity Configuration")

    parameter = st.selectbox(
        "Select parameter for sensitivity analysis",
        options=list(sensitivity.FEATURES.keys())
    )

    steps = st.slider(
        "Number of analysis steps",
        min_value=10,
        max_value=100,
        value=30,
        step=5
    )

    minimum, maximum = sensitivity.FEATURES[parameter]

    st.caption(
        f"Analysis range: {minimum:.4f} to {maximum:.4f}"
    )

    if st.button(
        "Run Sensitivity Analysis",
        type="primary",
        use_container_width=True
    ):

        try:

            with st.spinner("Calculating sensitivity..."):

                results = sensitivity.perform_sensitivity_analysis(
                    baseline_inputs=baseline_inputs,
                    parameter=parameter,
                    steps=steps
                )

                summary = sensitivity.calculate_sensitivity_summary(
                    results
                )

                figure = sensitivity.create_sensitivity_plot(
                    results
                )

            st.success("Sensitivity analysis completed!")

            st.subheader("Sensitivity Results")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Minimum FOS",
                f"{summary['Minimum FOS']:.4f}"
            )

            col2.metric(
                "Maximum FOS",
                f"{summary['Maximum FOS']:.4f}"
            )

            col3.metric(
                "FOS Change",
                f"{summary['FOS Change']:.4f}"
            )

            st.subheader("FOS Sensitivity Curve")

            st.plotly_chart(
                figure,
                use_container_width=True
            )

            st.subheader("Numerical Results")

            st.dataframe(
                results,
                use_container_width=True,
                hide_index=True
            )

            st.session_state["sensitivity_results"] = results
            st.session_state["sensitivity_summary"] = summary

        except Exception as error:

            st.error(
                f"Sensitivity analysis failed: {str(error)}"
            )

elif page == "Model Explainability":

    from modules import explainability

    st.header("SHAP Model Explainability")

    st.markdown(
        """
        Understand how the trained XGBoost model uses geotechnical
        parameters and reinforcement categories to predict bench FOS.
        """
    )

    # --------------------------------------------------
    # GLOBAL EXPLAINABILITY
    # --------------------------------------------------

    st.subheader("1. Global Model Explainability")

    st.write(
        "Global SHAP analysis identifies the features that have "
        "the greatest average influence on model predictions."
    )

    sample_size = st.selectbox(
        "Select dataset sample size",
        options=[250, 500, 1000, 2000, 5000],
        index=2
    )

    if st.button(
        "Calculate Global SHAP Analysis",
        type="primary",
        use_container_width=True
    ):

        try:

            with st.spinner(
                "Calculating SHAP values. This may take some time..."
            ):

                X_transformed, shap_values, explainer = (
                    explainability.calculate_shap_values(
                        sample_size=sample_size
                    )
                )

                importance_fig, importance_df = (
                    explainability.plot_shap_importance(
                        X_transformed,
                        shap_values
                    )
                )

                summary_fig = (
                    explainability.plot_shap_summary(
                        X_transformed,
                        shap_values
                    )
                )

            st.session_state["global_shap_values"] = shap_values
            st.session_state["global_shap_data"] = X_transformed
            st.session_state["global_shap_importance"] = importance_df

            st.success("Global SHAP analysis completed!")

            st.subheader("Global Feature Importance")

            st.pyplot(
                importance_fig,
                use_container_width=True
            )

            st.dataframe(
                importance_df.sort_values(
                    "Mean Absolute SHAP",
                    ascending=False
                ),
                use_container_width=True,
                hide_index=True
            )

            st.subheader("SHAP Summary Plot")

            st.pyplot(
                summary_fig,
                use_container_width=True
            )

        except Exception as error:

            st.error(
                f"Global SHAP analysis failed: {str(error)}"
            )

    # --------------------------------------------------
    # INDIVIDUAL PREDICTION EXPLANATION
    # --------------------------------------------------

    st.divider()

    st.subheader("2. Individual Prediction Explanation")

    st.write(
        "Analyse the contribution of each transformed model feature "
        "to an individual bench FOS prediction."
    )

    if "last_inputs" not in st.session_state:

        st.warning(
            "Please perform a FOS prediction first. "
            "The latest prediction inputs will be used here."
        )

    else:

        individual_inputs = st.session_state["last_inputs"]

        st.caption(
            "The latest inputs from the FOS Prediction page "
            "will be used for this explanation."
        )

        st.dataframe(
            pd.DataFrame(
                list(individual_inputs.items()),
                columns=["Input Parameter", "Value"]
            ),
            use_container_width=True,
            hide_index=True
        )

        if st.button(
            "Explain Individual Prediction",
            type="primary",
            use_container_width=True
        ):

            try:

                with st.spinner(
                    "Calculating individual SHAP contributions..."
                ):

                    explanation = (
                        explainability.explain_individual_prediction(
                            individual_inputs
                        )
                    )

                prediction = explanation["prediction"]
                baseline = explanation["baseline"]
                contributions = explanation["contributions"].copy()

                st.session_state["individual_shap_explanation"] = (
                    explanation
                )

                st.success(
                    "Individual prediction explanation completed!"
                )

                col1, col2 = st.columns(2)

                col1.metric(
                    "Predicted FOS",
                    f"{prediction:.4f}"
                )

                col2.metric(
                    "Expected Baseline FOS",
                    f"{baseline:.4f}"
                )

                st.subheader("Feature Contributions")

                contributions = contributions.sort_values(
                    "SHAP Contribution",
                    ascending=False
                )

                st.bar_chart(
                    contributions.set_index(
                        "Transformed Feature"
                    )["SHAP Contribution"],
                    horizontal=True
                )

                st.subheader("SHAP Contribution Table")

                st.dataframe(
                    contributions,
                    use_container_width=True,
                    hide_index=True
                )

                st.info(
                    "SHAP contributions explain the model prediction "
                    "relative to its expected baseline. Positive values "
                    "increase the model output relative to baseline; "
                    "negative values decrease it. They do not establish "
                    "physical causation."
                )

            except Exception as error:

                st.error(
                    f"Individual SHAP explanation failed: {str(error)}"
                )

elif page == "Gemini AI Assistant":

    from modules.gemini_assistant import explain_model_output

    st.header("Gemini Mining Engineering AI Assistant")

    st.markdown(
        """
        Obtain an engineering-oriented interpretation of your
        ML-based Factor of Safety prediction using actual SHAP
        feature contributions.
        """
    )

    if "individual_shap_explanation" not in st.session_state:

        st.warning(
            "First open Model Explainability and run "
            "Individual Prediction Explanation."
        )

    else:

        explanation = st.session_state[
            "individual_shap_explanation"
        ]

        prediction = explanation["prediction"]
        baseline = explanation["baseline"]
        contributions = explanation["contributions"]

        st.subheader("Current Model Results")

        col1, col2 = st.columns(2)

        col1.metric(
            "Predicted FOS",
            f"{prediction:.4f}"
        )

        col2.metric(
            "SHAP Baseline",
            f"{baseline:.4f}"
        )

        st.write("SHAP feature contributions:")

        st.dataframe(
            contributions.sort_values(
                "SHAP Contribution",
                ascending=False
            ),
            use_container_width=True,
            hide_index=True
        )

        st.divider()

        st.subheader("Ask the Gemini AI Assistant")

        question = st.text_area(
            "Enter your mining engineering question",
            value=(
                "Explain the dominant parameters influencing "
                "this bench Factor of Safety prediction. "
                "Discuss the model behaviour and engineering "
                "limitations."
            ),
            height=120
        )

        if st.button(
            "Generate AI Interpretation",
            type="primary",
            use_container_width=True
        ):

            if not question.strip():

                st.warning("Please enter a question.")

            else:

                try:

                    with st.spinner(
                        "Gemini is analysing the model results..."
                    ):

                        response = explain_model_output(
                            prediction=prediction,
                            baseline=baseline,
                            contributions=contributions,
                            question=question
                        )

                    st.subheader("Gemini AI Interpretation")

                    st.markdown(response)

                    st.session_state[
                        "gemini_interpretation"
                    ] = response

                except Exception as error:

                    st.error(
                        f"Gemini analysis failed: {str(error)}"
                    )

                    st.info(
                        "Check your Gemini API key, model availability "
                        "and internet connection in Google Colab."
                    )

elif page == "Optimisation":

    import modules.optimization as optimization
    import matplotlib.pyplot as plt

    st.header("Bench Factor of Safety Optimisation")

    st.markdown(
        """
        Generate and evaluate mine bench scenarios using the trained
        machine learning model. Compare reinforcement categories,
        screen prediction domains and examine optimisation results.
        """
    )

    st.divider()

    # ------------------------------------------
    # SCENARIO CONFIGURATION
    # ------------------------------------------

    st.subheader("1. Optimisation Configuration")

    col1, col2, col3 = st.columns(3)

    with col1:
        scenario_count = st.number_input(
            "Number of scenarios",
            min_value=50,
            max_value=2000,
            value=100,
            step=50
        )

    with col2:
        top_n = st.number_input(
            "Top / Bottom scenarios",
            min_value=5,
            max_value=50,
            value=10,
            step=5
        )

    with col3:
        screening_percentile = st.selectbox(
            "Domain screening percentile",
            [90, 95, 97, 99],
            index=1
        )

    st.caption(
        "Domain screening is a statistical similarity check, "
        "not a physical slope stability assessment."
    )

    # ------------------------------------------
    # RUN OPTIMISATION
    # ------------------------------------------

    if st.button(
        "Run Optimisation Analysis",
        type="primary",
        use_container_width=True
    ):

        try:

            with st.spinner(
                "Generating scenarios and evaluating FOS..."
            ):

                training_data = pd.read_excel(
                    os.path.join(
                        PROJECT_DIR,
                        "data",
                        "train9k.xlsx"
                    )
                )

                # Generate scenarios
                scenarios = optimization.generate_scenarios(
                    number_of_scenarios=int(scenario_count),
                    random_state=42
                )

                # Predict FOS
                prediction_results = (
                    optimization.evaluate_scenarios(scenarios)
                )

                # Statistical domain screening
                domain_results, domain_threshold = (
                    optimization.screen_scenario_domain(
                        scenarios,
                        training_data,
                        percentile=screening_percentile
                    )
                )

                # Combine predictions and screening
                combined_results = (
                    optimization.combine_optimization_screening(
                        prediction_results,
                        domain_results
                    )
                )

                # Rank scenarios
                ranked_results = optimization.rank_scenarios(
                    combined_results,
                    top_n=int(top_n)
                )

                # Controlled reinforcement scenarios
                controlled_scenarios = (
                    optimization.generate_controlled_reinforcement_scenarios(
                        number_of_base_scenarios=int(scenario_count),
                        random_state=42
                    )
                )

                controlled_predictions = (
                    optimization.evaluate_scenarios(
                        controlled_scenarios
                    )
                )

                # Consolidated summary
                optimization_summary = (
                    optimization.generate_optimization_summary(
                        combined_results,
                        controlled_predictions
                    )
                )

                # Store results
                st.session_state["opt_combined"] = combined_results
                st.session_state["opt_ranked"] = ranked_results
                st.session_state["opt_controlled"] = controlled_predictions
                st.session_state["opt_summary"] = optimization_summary
                st.session_state["opt_threshold"] = domain_threshold

            st.success("Optimisation analysis completed successfully!")

        except Exception as error:

            st.error(
                f"Optimisation failed: {str(error)}"
            )

    # ------------------------------------------
    # DISPLAY RESULTS
    # ------------------------------------------

    if "opt_combined" in st.session_state:

        results = st.session_state["opt_combined"]
        ranked = st.session_state["opt_ranked"]
        controlled = st.session_state["opt_controlled"]
        summary = st.session_state["opt_summary"]
        threshold = st.session_state["opt_threshold"]

        st.divider()

        st.subheader("2. Optimisation Performance Overview")

        prediction_summary = summary["prediction_summary"]

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Total Scenarios",
            prediction_summary["Total Scenarios"]
        )

        c2.metric(
            "Mean Predicted FOS",
            f'{prediction_summary["Mean FOS"]:.4f}'
        )

        c3.metric(
            "Maximum Predicted FOS",
            f'{prediction_summary["Maximum FOS"]:.4f}'
        )

        c4.metric(
            "Upper Limit Warnings",
            f'{prediction_summary["Upper Limit Percentage"]:.1f}%'
        )

        st.info(
            "The training target has an upper ceiling of 3.0. "
            "Predictions near or above this value are flagged "
            "and should not be interpreted as confirmed optimum designs."
        )

        # --------------------------------------
        # DOMAIN SCREENING
        # --------------------------------------

        st.subheader("3. Statistical Domain Screening")

        domain_counts = results["Domain Status"].value_counts()

        d1, d2 = st.columns(2)

        d1.metric(
            "Within Screening Threshold",
            int(
                domain_counts.get(
                    "Within Screening Threshold", 0
                )
            )
        )

        d2.metric(
            "Potentially Out-of-Domain",
            int(
                domain_counts.get(
                    "Potentially Out-of-Domain", 0
                )
            )
        )

        st.write(
            f"Statistical screening threshold: **{threshold:.6f}**"
        )

        st.dataframe(
            results,
            use_container_width=True,
            hide_index=True
        )

        # --------------------------------------
        # RANKED SCENARIOS
        # --------------------------------------

        st.subheader("4. Scenario Ranking")

        tab1, tab2 = st.tabs(
            ["Highest FOS Scenarios", "Lowest FOS Scenarios"]
        )

        with tab1:

            st.dataframe(
                ranked["highest_scenarios"],
                use_container_width=True,
                hide_index=True
            )

        with tab2:

            st.dataframe(
                ranked["lowest_scenarios"],
                use_container_width=True,
                hide_index=True
            )

        # --------------------------------------
        # REINFORCEMENT ANALYSIS
        # --------------------------------------

        st.subheader("5. Controlled Reinforcement Comparison")

        reinforcement_summary = summary["reinforcement_summary"]

        st.dataframe(
            reinforcement_summary,
            use_container_width=True,
            hide_index=True
        )

        effect = summary["reinforcement_effect"]

        e1, e2, e3 = st.columns(3)

        e1.metric(
            "Mean Paired FOS Range",
            f'{effect["Mean Paired FOS Range"]:.6f}'
        )

        e2.metric(
            "Median Paired FOS Range",
            f'{effect["Median Paired FOS Range"]:.6f}'
        )

        e3.metric(
            "Maximum Paired FOS Range",
            f'{effect["Maximum Paired FOS Range"]:.6f}'
        )

        st.caption(
            "Paired comparisons hold the base geotechnical inputs "
            "constant while changing the reinforcement category."
        )

        # --------------------------------------
        # VISUALISATIONS
        # --------------------------------------

        st.subheader("6. Optimisation Visualisations")

        st.markdown("**Predicted FOS Distribution**")

        fig1 = optimization.plot_fos_distribution(results)
        st.pyplot(fig1)

        st.markdown("**Mean FOS by Reinforcement Type**")

        fig2 = optimization.plot_reinforcement_comparison(
            controlled
        )
        st.pyplot(fig2)

        st.markdown("**Paired Reinforcement FOS Differences**")

        fig3 = optimization.plot_paired_reinforcement_difference(
            controlled
        )
        st.pyplot(fig3)

        # --------------------------------------
        # DOWNLOAD RESULTS - ZIP EXPORT
        # --------------------------------------

        import io
        import zipfile

        st.subheader("7. Export Optimisation Results")

        zip_buffer = io.BytesIO()

        with zipfile.ZipFile(
            zip_buffer,
            mode="w",
            compression=zipfile.ZIP_DEFLATED
        ) as zip_file:

            zip_file.writestr(
                "mine_bench_optimization_results.csv",
                results.to_csv(index=False)
            )

            zip_file.writestr(
                "reinforcement_comparison_results.csv",
                controlled.to_csv(index=False)
            )

        zip_buffer.seek(0)

        st.download_button(
            label="Download Complete Optimisation Results (ZIP)",
            data=zip_buffer.getvalue(),
            file_name="Mine_Bench_FOS_Optimisation_Results.zip",
            mime="application/zip",
            use_container_width=True,
            key="optimization_zip_download"
        )

        st.caption(
            "ZIP contains scenario prediction results and "
            "controlled reinforcement comparison results."
        )

        st.divider()

        st.warning(
            "Engineering limitation: These are machine-learning "
            "predictions based on the available training dataset. "
            "They do not replace numerical slope stability analysis, "
            "field investigation or engineering design verification."
        )

    else:

        st.info(
            "Configure the scenario settings and click "
            "'Run Optimisation Analysis' to begin."
        )

elif page == "Technical Report":

    import tempfile
    import matplotlib.pyplot as plt
    import pandas as pd
    from datetime import datetime
    from modules import report_generator, report_content

    st.header("Technical Report Generator")

    st.markdown(
        """
        Generate a professional technical report using the results
        available from the Mine Bench FOS AI prediction,
        sensitivity, explainability and optimisation modules.
        """
    )

    st.divider()

    # ------------------------------------------
    # REPORT DETAILS
    # ------------------------------------------

    st.subheader("1. Report Information")

    author = st.text_input(
        "Prepared by",
        value="Hari Hara Sudhan T"
    )

    institution = st.text_input(
        "Institution",
        value="College of Engineering Guindy, Anna University, Chennai"
    )

    report_title = st.text_input(
        "Report title",
        value="Mine Bench Factor of Safety Prediction and Optimisation"
    )

    # ------------------------------------------
    # CHECK AVAILABLE RESULTS
    # ------------------------------------------

    st.subheader("2. Available Analysis Results")

    checks = {
        "FOS Prediction": "last_prediction" in st.session_state,
        "Sensitivity Analysis": "sensitivity_results" in st.session_state,
        "Global SHAP Analysis": "global_shap_importance" in st.session_state,
        "Individual SHAP Explanation": (
            "individual_shap_explanation" in st.session_state
        ),
        "Optimisation Analysis": "opt_combined" in st.session_state
    }

    for name, available in checks.items():

        if available:
            st.success(f"{name}: Available")
        else:
            st.info(f"{name}: Not yet generated")

    # ------------------------------------------
    # ------------------------------------------
    # BUILD COMPREHENSIVE ACADEMIC REPORT CONTENT
    # ------------------------------------------

    sections = report_content.build_report_sections(
        st.session_state
    )

    report_data = {
        "project_title": report_title,
        "subtitle": (
            "AI-Based Mine Bench Stability Prediction "
            "and Decision Support System"
        ),
        "author": author,
        "institution": institution,
        "date": datetime.now().strftime("%d %B %Y"),
        "sections": sections
    }

    # ------------------------------------------
    # REPORT PREVIEW
    # ------------------------------------------

    st.subheader("3. Report Content Preview")

    st.write(
        f"Available report sections: **{len(sections)}**"
    )

    for item in sections:

        with st.expander(item["title"]):
            for paragraph in item.get("content", []):
                st.write(paragraph)

            for bullet in item.get("bullets", []):
                st.write("•", bullet)

            for table in item.get("tables", []):
                st.dataframe(
                    table,
                    use_container_width=True
                )

    # ------------------------------------------
    # GENERATE DOCUMENTS
    # ------------------------------------------

    st.divider()

    st.subheader("4. Generate Technical Reports")

    if st.button(
        "Generate DOCX and PDF Reports",
        type="primary",
        use_container_width=True
    ):

        try:

            output_dir = os.path.join(
                PROJECT_DIR,
                "data",
                "technical_reports"
            )

            os.makedirs(output_dir, exist_ok=True)

            # ------------------------------------------
            # EXPORT REPORT FIGURES
            # ------------------------------------------

            from modules import report_figures

            figures_dir = os.path.join(
                output_dir,
                "figures"
            )

            exported_figures = report_figures.export_report_figures(
                st.session_state,
                figures_dir
            )

            # Attach figures to their corresponding chapters
            figure_chapter_map = {
                "figure_sensitivity.png":
                    "Sensitivity Analysis",

                "figure_fos_distribution.png":
                    "Scenario Optimisation and Domain Screening",

                "figure_reinforcement_comparison.png":
                    "Controlled Reinforcement Scenario Evaluation",

                "figure_paired_reinforcement.png":
                    "Controlled Reinforcement Scenario Evaluation",

                "figure_shap_importance.png":
                    "Global SHAP Model Explainability",

                "figure_shap_summary.png":
                    "Global SHAP Model Explainability"
            }

            for figure in exported_figures:

                filename = os.path.basename(figure["path"])
                target_chapter = figure_chapter_map.get(filename)

                if target_chapter:

                    for section in sections:

                        if section["title"] == target_chapter:

                            if "figures" not in section:
                                section["figures"] = []

                            section["figures"].append(figure)
                            break

            st.write(
                f"Report figures exported: {len(exported_figures)}"
            )

            docx_path = os.path.join(
                output_dir,
                "Mine_Bench_FOS_Technical_Report.docx"
            )

            pdf_path = os.path.join(
                output_dir,
                "Mine_Bench_FOS_Technical_Report.pdf"
            )

            with st.spinner(
                "Generating Word and PDF reports..."
            ):

                report_generator.generate_docx_report(
                    report_data,
                    docx_path
                )

                report_generator.generate_pdf_report(
                    report_data,
                    pdf_path
                )

            st.session_state["technical_report_docx"] = docx_path
            st.session_state["technical_report_pdf"] = pdf_path

            st.success(
                "Both technical reports generated successfully!"
            )

        except Exception as error:

            st.error(
                f"Report generation failed: {str(error)}"
            )

    # ------------------------------------------
    # DOWNLOAD REPORTS
    # ------------------------------------------

    if (
        "technical_report_docx" in st.session_state
        and "technical_report_pdf" in st.session_state
    ):

        docx_path = st.session_state["technical_report_docx"]
        pdf_path = st.session_state["technical_report_pdf"]

        st.success("Reports are available for export.")

        col1, col2 = st.columns(2)

        with col1:

            with open(docx_path, "rb") as file:
                st.download_button(
                    "Download Word Report (DOCX)",
                    data=file.read(),
                    file_name="Mine_Bench_FOS_Technical_Report.docx",
                    mime=(
                        "application/vnd.openxmlformats-officedocument."
                        "wordprocessingml.document"
                    ),
                    use_container_width=True
                )

        with col2:

            with open(pdf_path, "rb") as file:
                st.download_button(
                    "Download PDF Report",
                    data=file.read(),
                    file_name="Mine_Bench_FOS_Technical_Report.pdf",
                    mime="application/pdf",
                    use_container_width=True
                )

        st.caption(
            "If the embedded Colab browser cannot download these files, "
            "use the files saved in data/technical_reports through "
            "the Google Colab file browser."
        )
