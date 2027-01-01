
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd


def export_report_figures(state, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    figures = []

    def save_matplotlib(fig, filename, caption):
        if fig is None:
            return

        path = output_dir / filename
        fig.savefig(
            path,
            dpi=300,
            bbox_inches="tight",
            facecolor="white"
        )
        plt.close(fig)

        figures.append({
            "path": str(path),
            "caption": caption
        })

    # Sensitivity Analysis - Plotly
    sensitivity = state.get("sensitivity_results")

    if isinstance(sensitivity, pd.DataFrame) and not sensitivity.empty:
        try:
            from modules.sensitivity import create_sensitivity_plot

            fig = create_sensitivity_plot(sensitivity)

            path = output_dir / "figure_sensitivity.png"

            fig.write_image(
                str(path),
                width=1600,
                height=900,
                scale=2
            )

            figures.append({
                "path": str(path),
                "caption": "Sensitivity of predicted FOS to the selected parameter."
            })

        except Exception as error:
            print("Sensitivity figure skipped:", error)

    # Optimisation FOS distribution
    optimisation = state.get("opt_combined")

    if isinstance(optimisation, pd.DataFrame) and not optimisation.empty:
        try:
            from modules.optimization import plot_fos_distribution

            fig = plot_fos_distribution(optimisation)

            save_matplotlib(
                fig,
                "figure_fos_distribution.png",
                "Distribution of predicted Factor of Safety across generated scenarios."
            )

        except Exception as error:
            print("FOS distribution figure skipped:", error)

    # Reinforcement comparison
    controlled = state.get("opt_controlled")

    if isinstance(controlled, pd.DataFrame) and not controlled.empty:
        try:
            from modules.optimization import plot_reinforcement_comparison

            fig = plot_reinforcement_comparison(controlled)

            save_matplotlib(
                fig,
                "figure_reinforcement_comparison.png",
                "Mean predicted FOS by reinforcement category."
            )

        except Exception as error:
            print("Reinforcement comparison figure skipped:", error)

        try:
            from modules.optimization import plot_paired_reinforcement_difference

            fig = plot_paired_reinforcement_difference(controlled)

            save_matplotlib(
                fig,
                "figure_paired_reinforcement.png",
                "Paired predicted FOS differences relative to retaining wall scenarios."
            )

        except Exception as error:
            print("Paired reinforcement figure skipped:", error)

    # Global SHAP importance
    shap_values = state.get("global_shap_values")
    shap_data = state.get("global_shap_data")

    if shap_values is not None and shap_data is not None:
        try:
            from modules.explainability import plot_shap_importance

            result = plot_shap_importance(shap_data, shap_values)

            fig = result[0] if isinstance(result, tuple) else result

            save_matplotlib(
                fig,
                "figure_shap_importance.png",
                "Global feature importance based on mean absolute SHAP values."
            )

        except Exception as error:
            print("SHAP importance figure skipped:", error)

        try:
            from modules.explainability import plot_shap_summary

            fig = plot_shap_summary(shap_data, shap_values)

            save_matplotlib(
                fig,
                "figure_shap_summary.png",
                "SHAP summary plot showing feature contributions to model predictions."
            )

        except Exception as error:
            print("SHAP summary figure skipped:", error)

    return figures
