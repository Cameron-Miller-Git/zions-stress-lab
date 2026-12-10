"""Streamlit interface for the Zions stress lab."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from datasets import FED, FFIEC, UBPR_REPORT, bank_snapshot, fed_paths
from diagnostics import explore, stationarity_verdict
from forecasting import DRIVERS, prepare_series, scenario_forecasts, scores
from model_validation import MIN_TRAIN, WINDOW, assess_data, assess_models, driver_coverage
from univariate import MODELS, compare_forecasts, seasonal_eligibility

st.set_page_config(page_title="Zions Stress Lab", layout="wide")
COLORS = ("#AABBD5", "#58D8BC", "#F4A777", "#AFA5F5", "#F5D675", "#E491B5", "#80C8FB", "#B8D97C")
SEASONAL_PERIODS = {"Quarterly": 4, "Monthly": 12, "Weekly (Sunday)": 52, "Daily": 7, "Annual": 0}
FREQUENCIES = {"Quarterly": "QE", "Monthly": "ME", "Weekly (Sunday)": "W-SUN", "Daily": "D", "Annual": "YE"}


def figure(series, ylabel, origin=None):
    chart = go.Figure()
    for i, (name, values) in enumerate(series.items()):
        chart.add_scatter(x=values.index, y=values, name=name, mode="lines",
                          line={"color": COLORS[i % len(COLORS)], "width": 2.5,
                                "dash": "dash" if "Forecast" in name else "solid"})
    if origin is not None:
        chart.add_vline(x=origin, line_dash="dot", line_color="#8196B5")
    chart.update_layout(template="plotly_dark", height=340, yaxis_title=ylabel,
                        paper_bgcolor="#0D1625", plot_bgcolor="#0D1625",
                        margin={"l": 10, "r": 10, "t": 20, "b": 10},
                        hovermode="x unified", legend={"orientation": "h", "y": 1.12})
    chart.update_yaxes(gridcolor="#26364E")
    return chart


def decomposition_figure(components):
    chart = make_subplots(rows=4, cols=1, shared_xaxes=True, subplot_titles=list(components), vertical_spacing=0.07)
    for i, name in enumerate(components):
        chart.add_scatter(x=components.index, y=components[name], name=name, row=i + 1, col=1,
                          line={"color": COLORS[i], "width": 2})
    chart.update_layout(template="plotly_dark", height=550, showlegend=False,
                        paper_bgcolor="#0D1625", plot_bgcolor="#0D1625", margin={"l": 10, "r": 10, "t": 25, "b": 10})
    return chart


def correlation_figure(values, sample_size):
    band = 1.96 / np.sqrt(sample_size)
    chart = go.Figure(go.Bar(x=values.index, y=values, marker_color=COLORS[1]))
    chart.add_hrect(y0=-band, y1=band, fillcolor=COLORS[0], opacity=0.15, line_width=0, layer="below")
    chart.update_layout(template="plotly_dark", height=255, xaxis_title="Lag (periods)",
                        yaxis_title="Correlation", yaxis_range=[-1, 1], paper_bgcolor="#0D1625",
                        plot_bgcolor="#0D1625", margin={"l": 10, "r": 10, "t": 10, "b": 10})
    return chart


@st.cache_data(show_spinner=False)
def run_univariate(train, history, steps, models, test_steps, period):
    return compare_forecasts(train, history, test_steps, steps, models, period)


@st.cache_data(show_spinner=False)
def run_assessment(panel, paths, drivers):
    return assess_models(panel, paths, drivers)


@st.cache_data(show_spinner=False)
def run_scenarios(bank, historic, paths, drivers, holdout):
    return scenario_forecasts(bank, historic, paths, drivers, holdout)


st.title("Zions Stress Lab")
st.caption("Zions performance forecasts and Federal Reserve supervisory scenario analysis")

with st.sidebar:
    st.header("Analysis settings")
    source = st.radio("Data source", ["Zions FFIEC UBPR", "Upload CSV"])
    if source == "Upload CSV":
        upload = st.file_uploader("Time-series CSV", type="csv",
                                  help="Provide one row per reporting period with a date and a numeric value.")
        if upload is None:
            st.info("Upload a dated CSV to configure models.")
            st.stop()
        try:
            frame = pd.read_csv(upload, dtype=str)
        except (ValueError, UnicodeError):
            st.error("Upload a UTF-8 CSV with a header row and consistently formatted columns.")
            st.stop()
        if frame.empty or len(frame.columns) < 2:
            st.error("Include at least one row, a date column, and a numeric column.")
            st.stop()
        is_ubpr = st.checkbox("Use as U.S. bank reporting data",
                              help="Enable Fed scenario analysis for quarterly U.S. bank data.")
        institution = st.text_input("Institution name", placeholder="Enter the reporting bank") if is_ubpr else ""
        st.caption("Dates can be ISO dates, YYYYMMDD, or YYYY Q1. Use plain numbers in the target column.")
    else:
        frame = bank_snapshot()
        is_ubpr = True
        institution = "Zions Bancorporation, N.A."
        st.caption("Zions Bancorporation, N.A. · FDIC CERT 2270 · RSSD 276579")
    date_column = st.selectbox("Date column", frame.columns)
    targets = [c for c in frame if c != date_column and pd.to_numeric(frame[c], errors="coerce").notna().any()]
    if not targets:
        st.error("Select the reporting date column and provide a separate column with numeric values.")
        st.stop()
    target = st.selectbox("Numeric target", targets)
    frequency = st.selectbox("Period frequency", list(FREQUENCIES), disabled=source != "Upload CSV")
    missing = st.selectbox("Missing periods", ["Require continuous training", "Forward fill"],
                           help="Forward fill uses only previous observations. Holdout scores always use observed values.")
    try:
        freq = FREQUENCIES[frequency]
        actual = prepare_series(frame, date_column, target, freq)
    except (ValueError, TypeError, OverflowError):
        st.error("Select a recognized date format, a numeric series, and a matching reporting frequency.")
        st.stop()
    count = st.number_input("Reporting periods to include", min_value=1, max_value=len(actual),
                            value=len(actual), key=f"history_window_{source}")
    actual = actual.iloc[-count:]
    history = actual.ffill() if missing == "Forward fill" else actual
    max_holdout = min(24, len(history) - 12)
    holdout = 2 if max_holdout == 2 else 0
    if max_holdout > 2:
        holdout = st.slider("Holdout periods", 2, max_holdout, min(8, max_holdout))
    steps = st.number_input("Forecast horizon (periods)", min_value=1, max_value=36, value=8)

train, test = history.iloc[:len(history) - holdout], actual.iloc[len(actual) - holdout:]
historic, paths = fed_paths()
source_label = ("FFIEC UBPR · Summary Ratios, page 1" if source == "Zions FFIEC UBPR" else
                f"Uploaded CSV · {institution.strip()}" if institution.strip() else "Uploaded CSV")
st.caption(source_label)

overview, eda, model_tab, macro_tab = st.tabs(
    ["Data Overview", "Exploratory Analysis", "Univariate Analysis", "Macroeconomic Regression"]
)

with overview:
    st.subheader("Reporting history")
    left, center, right = st.columns(3)
    left.metric("Latest reported value", f"{actual.dropna().iloc[-1]:,.3f}" if actual.notna().any() else "—")
    center.metric("Observed periods", int(actual.notna().sum()))
    right.metric("Missing periods", int(actual.isna().sum()))
    st.caption(f"{actual.index[0]:%Y-%m-%d} through {actual.index[-1]:%Y-%m-%d} · {frequency} · {target}")
    st.plotly_chart(figure({"Observed": actual}, target), width="stretch")
    st.dataframe(actual.rename(target).to_frame().sort_index(ascending=False), width="stretch")
    with st.expander("Data preparation and sources"):
        st.write(
            "The app sorts dates, aligns observations to the reporting calendar, and averages observations "
            "within each period. Forward fill carries the last observed value into missing periods for "
            "exploration and univariate fitting. Holdout scores and macroeconomic models use observed targets."
        )
        st.markdown(f"[Zions FFIEC UBPR report]({UBPR_REPORT}) · [FFIEC bulk data]({FFIEC}) · [Federal Reserve scenarios]({FED})")

with eda:
    st.subheader("Trend, seasonality, and persistence")
    st.caption(
        f"Training window · {train.index[0]:%Y-%m-%d} through {train.index[-1]:%Y-%m-%d}. "
        "The diagnostics use the same window as the univariate model selection."
    )
    period = st.number_input("Periods per seasonal cycle", 0, 52, SEASONAL_PERIODS[frequency],
                             key=f"seasonal_cycle_{frequency}", help="Use 0 for a nonseasonal series and 2–52 for a recurring cycle.")
    try:
        components, correlations, tests = explore(train, period)
    except ValueError as exc:
        st.info(str(exc))
    else:
        st.markdown("#### Series decomposition")
        if components is None:
            st.info("Select a recurring cycle and include at least two complete cycles for STL decomposition.")
        else:
            st.caption("Robust STL separates the observed series into trend, recurring seasonality, and the residual.")
            st.plotly_chart(decomposition_figure(components), width="stretch")
        st.markdown("#### Lag correlations")
        if correlations is None:
            st.info("Use a varying series with at least 12 periods to assess lag correlations.")
        else:
            left, right = st.columns(2)
            for column, label in [(left, "ACF"), (right, "PACF")]:
                column.markdown(f"**{label}**")
                column.plotly_chart(correlation_figure(correlations[label], len(train)), width="stretch")
            st.caption(
                "ACF shows total correlation by lag. PACF shows the association after accounting for shorter lags. "
                "The shaded bands show approximate 95% white-noise reference limits."
            )
        st.markdown("#### Stationarity assessment")
        if tests is None:
            st.info("Use a varying training series with sufficient observations for ADF and KPSS.")
        else:
            st.write(stationarity_verdict(tests))
            displayed = tests.copy()
            kpss_p = tests.loc["KPSS", "p-value"]
            displayed["p-value"] = [f"{tests.loc['ADF', 'p-value']:.4f}",
                                    "≤ 0.01" if kpss_p <= 0.01 else "≥ 0.10" if kpss_p >= 0.10 else f"{kpss_p:.4f}"]
            st.dataframe(displayed.round(3), width="stretch")
            st.caption("At the 5% threshold, ADF tests for a unit root and KPSS tests for level stationarity.")

with model_tab:
    st.subheader("Forecast comparison")
    seasonal = seasonal_eligibility(len(train), period)
    st.write("Forecast models")
    models = tuple(
        model for column, model in zip(st.columns(len(MODELS)), MODELS)
        if column.checkbox(model, value=model != "SARIMA" or seasonal,
                           disabled=model == "SARIMA" and not seasonal,
                           key=f"univariate_{model}_{seasonal if model == 'SARIMA' else 'available'}")
    )
    if not seasonal:
        st.caption("SARIMA is available with a cycle of 2–24 periods and at least 24 training observations spanning three cycles.")
    if holdout:
        st.caption(
            f"Holdout · {test.index[0]:%Y-%m-%d} through {test.index[-1]:%Y-%m-%d}. "
            f"Future horizon · {steps} periods. ARIMA, SARIMA, and ETS select specifications on training AICc."
        )
    if not holdout:
        st.info("Select at least 14 reporting periods to compare models on a chronological holdout.")
    elif not models:
        st.info("Select a forecast model to compare results.")
    else:
        try:
            with st.spinner("Evaluating forecast models"):
                result, messages = run_univariate(train, history, steps, models, holdout, period)
        except ValueError as exc:
            st.info(str(exc))
        else:
            if messages:
                with st.expander("Model fit details", expanded=True):
                    for model, message in messages.items():
                        st.write(f"**{model}.** {message}")
            if result:
                future_index = pd.date_range(history.index[-1], periods=steps + 1, freq=freq)[1:]
                comparison = pd.DataFrame({"Observed": test})
                export = pd.DataFrame(index=actual.index.union(future_index), data={"Observed": actual})
                metric_rows = []
                for model, (specification, fitted, future) in result.items():
                    metric_rows.append({"Model": model, "Specification": specification, **scores(test, fitted)})
                    comparison[model] = fitted
                    export[f"{model} holdout"] = comparison[model]
                    if future is not None:
                        export[f"{model} future"] = pd.Series(future, index=future_index)
                st.markdown("#### Holdout performance")
                st.dataframe(pd.DataFrame(metric_rows).set_index("Model").round(3), width="stretch")
                st.caption(
                    "Lower errors indicate closer forecasts. MAE and RMSE use the selected metric’s units. "
                    "MAPE uses nonzero observations and increases in sensitivity near zero."
                )
                st.plotly_chart(figure(dict(comparison), target), width="stretch")
                model = st.selectbox("View forecast by model", list(result))
                lines = {"Observed": actual, "Forecast · holdout": export[f"{model} holdout"]}
                if f"{model} future" in export:
                    lines["Forecast · future"] = export[f"{model} future"]
                st.plotly_chart(figure(lines, target, origin=train.index[-1]), width="stretch")
                st.download_button("Download forecasts and observed values", export.rename_axis("Date").to_csv(),
                                   "forecasts.csv", "text/csv")
                with st.expander("Univariate methodology"):
                    st.write(
                        "ARIMA models recent values and forecast errors. SARIMA adds recurring lag effects. "
                        "ETS estimates a level with optional additive trend and seasonality. Random Forest uses bank "
                        "lags and a trailing mean. Last value supplies the benchmark. The app evaluates each fit "
                        "from a common origin and refits the selected specification on the full history for future projections."
                    )

with macro_tab:
    st.subheader("Federal Reserve assumptions")
    st.caption(
        "The final 2026 domestic Baseline and Severely Adverse paths describe hypothetical economic conditions. "
        "The chart variable controls the display. The regression drivers below control the model inputs."
    )
    macro = st.selectbox("View macro variable", paths["Baseline"].columns,
                         index=list(paths["Baseline"].columns).index("Unemployment rate"))
    macro_series = {"Historical": historic[macro].tail(12)}
    macro_series.update({label: path[macro] for label, path in paths.items()})
    st.plotly_chart(figure(macro_series, macro, origin=historic.index[-1]), width="stretch")
    st.markdown(f"[Federal Reserve scenario release]({FED})")

    st.subheader("Macroeconomic model assessment")
    st.caption("Evaluate alternative models against common historical forecast windows and the published Fed paths.")
    if frequency != "Quarterly" or not is_ubpr:
        st.info("Select quarterly U.S. bank reporting data for the macroeconomic regression.")
    else:
        review_drivers = tuple(st.multiselect("Assessment macro drivers", DRIVERS, default=DRIVERS))
        if not review_drivers:
            st.info("Select at least one macroeconomic driver.")
        else:
            try:
                panel, audit = assess_data(actual, historic, paths, review_drivers)
            except ValueError as exc:
                st.warning(str(exc))
            else:
                st.markdown("#### Data assessment")
                st.caption(
                    f"Quarter-end alignment from {panel.index[0]:%Y-%m-%d} through {panel.index[-1]:%Y-%m-%d}. "
                    "The assessment uses observed quarters and the published Fed historical vintage."
                )
                st.dataframe(audit.round(3), width="stretch")
                with st.expander("Scenario inputs and historical coverage"):
                    st.dataframe(driver_coverage(panel, paths, review_drivers).round(3), width="stretch")
                    st.caption("Range coverage describes individual drivers. Combinations can differ from historical experience.")
                st.caption(
                    "The data review, benchmark comparisons, and outcomes analysis support model-risk review. "
                    "Institutional use requires applicability review and independent validation."
                )
                if len(panel) < MIN_TRAIN + 3 * WINDOW or panel.isna().any().any():
                    st.info("Provide 60 complete consecutive quarters for the expanding-window comparison.")
                    if st.toggle("Run reference models"):
                        try:
                            fits, validation, backtest = run_scenarios(actual, historic, paths, review_drivers, holdout)
                        except ValueError as exc:
                            st.info(str(exc))
                        else:
                            st.caption("Reference models use one chronological holdout with observed macro inputs.")
                            st.dataframe(validation.set_index("Model").round(3), width="stretch")
                            st.plotly_chart(figure(dict(backtest), target), width="stretch")
                            reference = st.selectbox("Reference scenario model", list(fits))
                            st.plotly_chart(figure(dict(fits[reference]), target), width="stretch")
                            st.dataframe(fits[reference].round(3), width="stretch")
                            reference_export = pd.concat([frame.assign(Model=name) for name, frame in fits.items()])
                            st.download_button("Download reference scenario projections", reference_export.to_csv(),
                                               "reference_scenarios.csv", "text/csv")
                elif st.toggle("Run model comparison"):
                    try:
                        with st.spinner("Evaluating rolling forecasts and Fed scenario paths"):
                            assessment = run_assessment(panel, paths, review_drivers)
                    except ValueError as exc:
                        st.warning(str(exc))
                    else:
                        st.markdown("#### Methodology and development results")
                        st.caption(
                            f"Each expanding training window forecasts {WINDOW} quarters using observed macro inputs. "
                            "Development MAPE selects one configuration per family. MAE resolves ties "
                            "and ranks results when MAPE is undefined."
                        )
                        st.dataframe(assessment["development"].sort_values(["MAPE (%)", "MAE"]).round(3),
                                     width="stretch")
                        st.write("Benchmarks include last value, seasonal last value, and bank-only ridge.")
                        st.caption(
                            "The percentage-weighted boosting candidate emphasizes observations with lower "
                            "absolute values and caps weights using the training data in each fold."
                        )
                        st.markdown("#### Reserved holdout results")
                        holdout_records = assessment["holdout"]
                        last_window = holdout_records["Quarter"]
                        st.caption(
                            f"{last_window.min():%Y-%m-%d} through {last_window.max():%Y-%m-%d}. "
                            "Observed macro inputs support conditional evaluation. Positive bias indicates an average overforecast."
                        )
                        st.dataframe(assessment["holdout_scores"].round(3), width="stretch")
                        st.caption(
                            f"MAPE uses nonzero observations. The sensitivity column uses observations with absolute "
                            f"values at or above {assessment['near_zero']:.4g}, based on 10% of the development median "
                            "absolute ratio. Compare WAPE and MAE when small actual values amplify MAPE."
                        )
                        holdout_lines = holdout_records.pivot(index="Quarter", columns="Model", values="Forecast")
                        holdout_lines.insert(0, "Actual", holdout_records.groupby("Quarter")["Actual"].first())
                        st.plotly_chart(figure(dict(holdout_lines), target), width="stretch")
                        export_context = {
                            "Target": target, "Bank data source": source_label,
                            "Macro drivers": ", ".join(review_drivers),
                            "Scenario cutoff": panel.index[-1].date().isoformat(),
                        }
                        first, second = st.columns(2)
                        first.download_button(
                            "Download rolling development forecasts",
                            assessment["rolling"].assign(**export_context).to_csv(index=False),
                            "rolling_development.csv", "text/csv",
                        )
                        second.download_button(
                            "Download reserved holdout forecasts",
                            holdout_records.assign(
                                Configuration=holdout_records["Model"].replace(assessment["finalists"]),
                                **export_context,
                            ).to_csv(index=False),
                            "reserved_holdout.csv", "text/csv",
                        )

                        st.markdown("#### Scenario output analysis")
                        projection_table = assessment["projections"].copy()
                        projection_table["Adverse − baseline"] = (
                            projection_table["Severely adverse"] - projection_table["Baseline"]
                        )
                        gaps = projection_table.pivot(columns="Model", values="Adverse − baseline")
                        st.plotly_chart(figure(dict(gaps), "Adverse minus baseline"), width="stretch")
                        st.caption(
                            "The paths show sensitivity to the Fed inputs. "
                            "Tree models can level off beyond historical ranges. Linear models can extend historical slopes."
                        )
                        family = st.selectbox("View scenario results by model", list(assessment["finalists"]))
                        st.caption(f"Selected configuration: {assessment['finalists'][family]}")
                        selected = projection_table.loc[projection_table["Model"].eq(family)].drop(columns="Model")
                        st.plotly_chart(figure(dict(selected[["Baseline", "Severely adverse"]]), target), width="stretch")
                        st.dataframe(selected.round(3), width="stretch")
                        with st.expander("Sensitivity to individual macro drivers"):
                            st.caption(
                                "Each test adds one percentage point to one baseline macro driver in every "
                                "quarter and holds the other drivers fixed. Changes use the bank metric’s units "
                                "and reflect model behavior under the specified shock."
                            )
                            st.dataframe(assessment["sensitivity"].round(3), width="stretch")
                        st.download_button(
                            "Download all assessment scenario projections",
                            projection_table.assign(
                                Configuration=projection_table["Model"].map(assessment["finalists"]), **export_context,
                            ).to_csv(),
                            "assessment_scenarios.csv", "text/csv",
                        )
