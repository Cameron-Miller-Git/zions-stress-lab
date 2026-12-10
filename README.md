# Zions Stress Lab

A Core Track Streamlit app that forecasts Zions Bancorporation, N.A. performance ratios and compares the bank’s modeled response under the Federal Reserve’s final 2026 domestic supervisory scenarios.

## Download and run on Windows

Install [Git for Windows](https://git-scm.com/install/windows) and [Python 3.12](https://www.python.org/downloads/release/python-31210/). Open a new **Command Prompt** from any folder and run each command separately. The clone downloads the public app into your Windows user folder.

```bat
git clone --single-branch --branch main https://github.com/Cameron-Miller-Git/zions-stress-lab.git "%USERPROFILE%\zions-stress-lab"
```

If you already cloned the app into that folder, start here:

```bat
cd /d "%USERPROFILE%\zions-stress-lab"
```

```bat
py -3.12 -m venv .venv
```

```bat
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

```bat
.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

Keep Command Prompt open and visit [the local app](http://localhost:8501).

For a ZIP download, [download the public app](https://github.com/Cameron-Miller-Git/zions-stress-lab/archive/refs/heads/main.zip) and extract it. In File Explorer, open the folder containing `streamlit_app.py`, type `cmd` in the address bar, and press Enter. Continue with the Python environment command above.

## Run on macOS or Linux

With Git and Python 3.12 installed, run:

```bash
git clone --single-branch --branch main https://github.com/Cameron-Miller-Git/zions-stress-lab.git
cd zions-stress-lab
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run streamlit_app.py
```

Open [the local app](http://localhost:8501). For Streamlit Community Cloud, choose this repository, the `main` branch, the `streamlit_app.py` entry point, and Python 3.12. The app uses bundled data.

## Data

- **Zions UBPR.** The bundled FFIEC Summary Ratios (page 1) cover 2002 Q4 to 2026 Q3 for Zions Bancorporation, N.A. (RSSD 276579, FDIC certificate 2270). The eight series use the bank observation from each report cell. The snapshot was retrieved December 7, 2026. The concept identifiers are recorded in the CSV and in `datasets.py`. [FFIEC UBPR](https://www.ffiec.gov/data/ubpr/uniform-bank-performance-report) · [Zions public report](https://cdr.ffiec.gov/public/Reports/UbprReport.html?rptid=283&idrssd=276579&rptCycleIds=154,152,151,150,145)
- **Macro data.** The three unmodified Federal Reserve domestic CSVs contain final 2026 historical, baseline, and severely adverse data. The history ends in 2025 Q4, and the published scenarios run from 2026 Q1 through 2029 Q1. [Federal Reserve 2026 stress test materials](https://www.federalreserve.gov/supervisionreg/dfa-stress-tests-2026.htm)
- **CSV uploads.** Use one column for dates and another for plain numeric values, for example `date,return_on_assets` and `2025-12-31,0.99`. ISO dates, YYYYMMDD and `YYYY Qn` work. For quarterly U.S. bank ratios, select **Use as U.S. bank reporting data** to enable scenario analysis and enter the reporting institution’s name. Convert FFIEC bulk files to one row per quarter for the institution’s RSSD before uploading. [FFIEC bulk download](https://cdr.ffiec.gov/public/PWS/DownloadBulkData.aspx)

## Forecast pipeline

### Data Overview

Choose a dataset, date column, target, frequency, and reporting window. The app sorts dates and averages observations within a reporting period. Forward fill uses the last observed value for exploration and univariate fitting. Scoring uses observed holdout targets, and the macro analysis uses observed bank history.

### Exploratory Analysis

The training window supports robust additive STL decomposition, ACF and PACF by lag, and ADF and KPSS stationarity tests. Choose the seasonal cycle for the data frequency. STL uses at least two complete cycles. ACF and PACF show approximate 95% white-noise reference limits. The stationarity verdict compares a unit-root test (ADF) with a level-stationarity test (KPSS) at the 5% threshold. Treat mixed evidence as a cue to review trends, breaks, and holdout results.

### Univariate Analysis

| Model | Method |
| --- | --- |
| Last value | Repeats the most recent training observation |
| ARIMA | Models short autoregressive and moving-average effects |
| SARIMA | Adds seasonal autoregressive or moving-average effects for cycles of 2–24 periods, with at least 24 training observations and three cycles |
| ETS | Additive error with candidate combinations of level, additive trend, damping, and seasonality |
| Random Forest | Uses lags 1, 2, and 4 and the trailing four-period mean |

ARIMA and SARIMA use first differencing when the training ADF and KPSS both support it. A small grid of converged specifications is compared using training AICc within each family. ETS considers seasonality with at least three cycles. The app forecasts all withheld periods from a common origin and refits the selected specification on the available history for future projections. The holdout and forecast horizon controls apply to this stage. The vertical line in the forecast chart marks the training cutoff.

MAE and RMSE use the target’s units. MAPE measures relative absolute error on nonzero observations. Use the scored observation counts to interpret coverage when the target has gaps or zero values.

### Macroeconomic Regression

Review the Federal Reserve paths, select the economic drivers, and turn on **Run model comparison**. The chart variable controls the economic path shown on screen. The driver selection governs the features used by the models. The 13-quarter scenario horizon follows the published release. The reference Ridge and Random Forest comparison supports shorter histories that meet the requirements for one chronological holdout.

#### Data assessment

- The default sources are the FFIEC bank-level Zions UBPR and the Federal Reserve’s 2026 domestic historical and scenario files. The panel joins by quarter end from the earliest shared observation through the quarter before the Baseline starts. The default panel contains 93 quarters, 2002 Q4 through 2025 Q4.
- The audit reports observation counts, missing quarters, zero values, and ranges for the target and each selected driver. The model assessment uses a consecutive observed panel through the scenario cutoff and requires 60 quarters for the minimum training, development, and holdout windows. Uploaded duplicate dates within a quarter are averaged during app preparation. Reconcile those observations to original reporting records before institutional use.
- Treat the macro inputs as revised historical observations from a single published vintage. Historical simulations assume the economic path is supplied for each window. A real-time forecasting assessment would require point-in-time vintages and release dates. Changes in reporting scope, accounting, and portfolio composition can alter the estimated relationship.

#### Methodology and benchmarking

| Family | Specification and rationale |
| --- | --- |
| Ridge | Standardized linear response with shrinkage. Candidates use the first bank lag or the first and fourth bank lags and vary the strength of shrinkage. |
| Huber | Standardized linear response with robust loss to reduce the influence of large residuals. Candidates use the first bank lag or the first and fourth bank lags. |
| Random Forest | Shallow trees with minimum leaf sizes to limit complexity in a small quarterly sample. Candidates compare two depths. |
| Gradient Boosting | Small trees fitted with absolute-error loss. Candidates compare two depths and a percentage-weighted fit. Weights are proportional to the inverse absolute target, with a denominator floor of 25% of the training median absolute target to cap the influence of small values. |

Every macro model uses selected current-quarter macro observations and lagged bank outcomes. GDP growth represents economic activity and loan demand, unemployment represents labor-market stress and borrower capacity, and the three-month Treasury rate represents short-term rate conditions relevant to funding and asset repricing. Their estimated effects depend on the selected bank metric and the joint economic path. Benchmarks use last value, the same quarter from the latest observed year repeated forward, and standardized ridge with two bank lags and bank data alone. The common evaluation windows measure whether macro methods improve on a persistence, seasonal, or autoregressive baseline.

The latest eight aligned quarters form the reserved test window. Development uses expanding training samples of at least 36 quarters and consecutive, nonoverlapping eight-quarter forecast windows anchored to the test boundary. Each forecast uses only the bank outcomes available at its origin, recursively inserts predictions into later lags, and conditions on the observed macro path for the evaluation quarters. The lowest development MAPE selects each family finalist. MAE breaks ties and provides a fallback when MAPE is undefined. Choices about drivers, targets, or model specifications made after reviewing the reserved window require a fresh evaluation period to preserve its role as an independent test set.

#### Output analysis and use

- Use the development table to compare all candidates and the reserved holdout table to assess the selected family variants against the benchmarks. RMSE and MAE use target units. MAPE reports relative absolute errors for nonzero observations. WAPE divides the sum of absolute errors by the sum of absolute actuals. The sensitivity MAPE uses observations at or above 10% of the development median absolute target. Report results and scored-period counts alongside each other. Positive bias indicates overforecasting.
- Each finalist refits once through the scenario cutoff and forecasts recursively under both published paths, 2026 Q1 through 2029 Q1. The 13-quarter scenario horizon extends beyond the eight-quarter historical validation horizon. Scenario charts compare adverse minus baseline, in percentage points for the bundled ratios. The coverage report counts values outside each driver’s historical range. Individual-driver sensitivity adds one percentage point to one Baseline macro series across the path while holding other drivers fixed. It describes model behavior under the specified shock.
- Tree predictions can flatten near historical boundaries. Linear predictions extend fitted slopes. Review differences by model, macro driver, and quarter alongside data coverage and bank-specific context. Conditional forecasts describe model sensitivity. Historical accuracy varies across economic regimes.
- Export the development forecasts, reserved holdout forecasts, and scenario paths for review. Development records contain the model specification, forecast origin, target quarter, horizon, observed value, and forecast. All three exports identify the target, data source, drivers, and scenario cutoff. The app reports benchmark results even when a benchmark outperforms a macro model.

#### Supervisory references and intended use

The workflow implements public-data development testing, comparisons to alternative models, and outcomes analysis for a single bank ratio at a time. These practices reflect the conceptual soundness, benchmarking and outcomes-analysis principles in **SR 26-2, Revised Guidance on Model Risk Management**. For a covered national bank, **12 CFR 46.6** addresses broader quarterly stress-test outputs, capital impacts, and controls. Institutional use calls for an applicability determination, independent validation, approved input data, review of projections and capital aggregation, and ongoing monitoring under the institution’s governance. [Federal Reserve SR 26-2](https://www.federalreserve.gov/supervisionreg/srletters/SR2602.htm) · [12 CFR 46.6](https://www.ecfr.gov/current/title-12/chapter-I/part-46/section-46.6)

## Project layout

- `streamlit_app.py` contains the UI, charts and export controls.
- `forecasting.py` handles time alignment, reference forecasts and scoring.
- `diagnostics.py` computes decomposition, lag correlations, and stationarity tests.
- `univariate.py` selects and fits the ARIMA, SARIMA, and ETS specifications and compares them with the reference models.
- `model_validation.py` compares macro methods and benchmarks across development, holdout, and scenario windows.
- `datasets.py` loads snapshots and maps UBPR concept IDs to labels.
- `scripts/refresh_ubpr.py` rebuilds the bundled snapshot from the public FFIEC report service with Python and curl.


