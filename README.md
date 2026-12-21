# Netflix Intelligence: End-to-End Data Science & Business Insights

An end-to-end Data Science internship project using a Netflix titles dataset. It combines data preparation, exploratory data analysis, recommendation, time-series forecasting, machine-learning classification, and an interactive Streamlit dashboard.

**Internship:** Auspify Technologies – Data Science Internship  
**Project domain:** Entertainment and Streaming Analytics  
**Primary dataset:** Netflix titles dataset  
**Dashboard:** Streamlit  
**Language:** Python

## Table of Contents

1. [Overview](#1-overview)
2. [Objectives](#2-objectives)
3. [Project Tasks](#3-project-tasks)
4. [Technology Stack](#4-technology-stack)
5. [Project Structure](#5-project-structure)
6. [Dataset](#6-dataset)
7. [Forecasting and Classification](#7-forecasting-and-classification)
8. [Dashboard Features](#8-dashboard-features)
9. [Installation](#9-installation)
10. [Run the Project](#10-run-the-project)
11. [Notebook Execution Order](#11-notebook-execution-order)
12. [Outputs and Model Files](#12-outputs-and-model-files)
13. [Using the Dashboard](#13-using-the-dashboard)
14. [Troubleshooting](#14-troubleshooting)
15. [Limitations](#15-limitations)
16. [Future Improvements](#16-future-improvements)
17. [Author](#17-author)

---

## 1. Overview

Netflix Intelligence explores Netflix catalogue data to identify content patterns and develop machine-learning solutions that support data-informed business analysis.

The project workflow includes:

- Loading, inspecting, cleaning, and preparing the dataset.
- Performing exploratory data analysis.
- Analysing content types, release years, countries, ratings, genres, and dates added.
- Developing a recommendation component using the project's recommendation module.
- Forecasting monthly catalogue additions.
- Training and evaluating classifiers to predict whether a title is a Movie or TV Show.
- Integrating analysis, forecasts, and model results into an interactive Streamlit dashboard.
- Communicating findings through business insights and recommendations.

This is an educational internship project based on the supplied historical dataset. It is not an official Netflix product and does not provide live Netflix catalogue information.

## 2. Objectives

1. Understand the dataset's structure, quality, and characteristics.
2. Identify catalogue patterns by content type, release year, country, rating, genre, and date added.
3. Prepare clean data for analytics and machine learning.
4. Explore content similarities and generate recommendations.
5. Forecast monthly catalogue additions from historical `date_added` records.
6. Compare forecasting and classification algorithms.
7. Evaluate models using appropriate validation strategies and metrics.
8. Build an interactive dashboard for exploring results.
9. Convert analytical findings into practical business recommendations.

## 3. Project Tasks

### Task 1 – Data Collection and Preprocessing

Prepares the raw Netflix dataset for analysis and modelling. Activities include loading the data, inspecting data types, identifying missing and duplicate records, cleaning inconsistent values, converting columns to suitable data types, and saving a processed dataset.

Expected cleaned dataset:

```text
Dataset/processed/netflix_cleaned.csv
```

### Task 2 – Exploratory Data Analysis

Explores the cleaned dataset through descriptive statistics and visualizations, including:

- Movie and TV Show distribution.
- Release-year distribution.
- Content ratings.
- Production countries.
- Genres and categories.
- Content duration.
- Catalogue patterns over time.
- Data-quality and missing-value observations.

### Task 3 – Recommendation System

Uses the project's recommendation implementation and associated model/data artifacts to support content discovery from available Netflix title metadata.

Relevant project locations include:

```text
src/recommendation/
models/
```

The exact recommendation method and inputs are defined in the source implementation.

### Task 4 – Trend Prediction and Forecasting

Forecasts monthly Netflix catalogue additions using `date_added`, rather than treating the original release year as the date a title entered the catalogue.

Models evaluated:

1. Linear Regression
2. Polynomial Regression (Degree 2)
3. Exponential Smoothing
4. XGBoost Regressor

Workflow:

- Parse and validate dates.
- Aggregate title additions by month.
- Build a continuous monthly time series.
- Visualize historical trends.
- Split data chronologically into training and holdout sets.
- Perform expanding-window walk-forward cross-validation.
- Compare models using Mean Absolute Error (MAE) and Root Mean Squared Error (RMSE).
- Select the model using the notebook's cross-validation RMSE criterion.
- Generate monthly and yearly forecasts.
- Inspect XGBoost feature importance.
- Save model and forecast outputs.

XGBoost features include historical lags, rolling statistics, and calendar/time features. Its multi-step forecast is recursive.

**Interpretation:** Forecasts are statistical extrapolations from the supplied historical data, not confirmed Netflix release plans.

### Task 5 – Machine Learning Classification

Builds a supervised classifier to predict whether a title is a **Movie** or a **TV Show**.

The notebook includes:

- Target and feature selection.
- Numerical and categorical preprocessing.
- Training/test separation.
- Scikit-learn preprocessing and model pipelines.
- Model training and comparison.
- Training-only cross-validation.
- Final holdout evaluation.
- Classification report and confusion matrix.
- Saving the trained classifier for dashboard predictions.

Classifiers evaluated include:

- Logistic Regression
- Decision Tree
- Random Forest
- Support Vector Machine (SVM)

**Model-selection principle:** Select the model using cross-validation on training data. Keep the holdout test set separate for final performance evaluation.

### Task 6 – Business Insights Dashboard

Integrates the project's analysis and saved model outputs into an interactive Streamlit application. It provides catalogue analytics, forecasting results, classification evaluation, live prediction, business recommendations, and downloadable outputs.

## 4. Technology Stack

| Area | Technologies | Purpose |
|---|---|---|
| Language | Python | Main development language |
| IDE | Visual Studio Code | Project development |
| Notebooks | Jupyter, IPykernel | Analysis and model development |
| Data processing | Pandas, NumPy, SciPy | Data preparation and numerical operations |
| Excel support | OpenPyXL | Spreadsheet file handling |
| Visualization | Matplotlib, Seaborn, Plotly | Static and interactive charts |
| Machine learning | Scikit-learn | Preprocessing, pipelines, classification, metrics |
| Gradient boosting | XGBoost | Forecasting regression |
| Time series | Statsmodels | Exponential Smoothing |
| Model persistence | Joblib | Saving and loading trained models |
| NLP support | NLTK | Natural language processing where used |
| Dashboard | Streamlit | Interactive web application |
| Utilities | Requests, TQDM | HTTP requests and progress display where used |

## 5. Project Structure

The following is the intended high-level structure. Some output files are generated only after the relevant notebook runs, and exact filenames may vary with notebook save paths.

```text
Auspify_Data_Science_Internship/
│
├── Dataset/
│   ├── raw/
│   └── processed/
│       └── netflix_cleaned.csv
│
├── models/
│   ├── recommendation model artifacts
│   ├── task4_best_forecasting_model.pkl
│   └── task5_best_model.joblib
│
├── notebooks/
│   ├── 02_Exploratory_Data_Analysis.ipynb
│   ├── 04_Trend_Prediction.ipynb
│   └── 05_Machine_Learning_Classification.ipynb
│
├── src/
│   ├── data_processing/
│   │   └── preprocessing.py
│   └── recommendation/
│       ├── __init__.py
│       └── recommender.py
│
├── outputs/
│   ├── figures/
│   ├── model_evaluation/
│   │   ├── task4/
│   │   └── task5/
│   └── reports/
│
├── Task6_Netflix_Business_Insights_Dashboard/
│   ├── app.py
│   ├── requirements.txt
│   └── README.md
│
├── requirements.txt
├── .gitignore
└── README.md
```

## 6. Dataset

The Netflix titles dataset contains metadata about movies and TV shows.

| Column | Description |
|---|---|
| `show_id` | Title identifier |
| `type` | Movie or TV Show |
| `title` | Title name |
| `director` | Director information |
| `cast` | Cast information, when available |
| `country` | Production country or countries |
| `date_added` | Date added to the catalogue |
| `release_year` | Original release year |
| `rating` | Content rating |
| `duration` | Movie duration or TV Show season information |
| `listed_in` | Genres or content categories |
| `description` | Short title description |

Expected processed file:

```text
Dataset/processed/netflix_cleaned.csv
```

`date_added` supports Task 4 catalogue-addition forecasting. `release_year` supports release-year analysis. `type` is the Task 5 target. Other metadata fields support analytics and recommendation.

## 7. Forecasting and Classification

### Task 4 metrics

- **MAE:** Average absolute difference between actual and predicted monthly counts.
- **RMSE:** Square root of the mean squared prediction error; it penalizes larger errors more strongly.

Lower values generally indicate better performance on the evaluated data. The notebook selects the model using mean walk-forward cross-validation RMSE and reports holdout metrics separately.

### Task 5 metrics

- **Accuracy:** Overall proportion of correct predictions.
- **Precision:** Proportion of predicted members of a class that are correct.
- **Recall:** Proportion of actual members of a class correctly identified.
- **F1-score:** Harmonic mean of precision and recall.
- **Macro F1:** Average F1-score across classes, weighting each class equally.
- **Confusion matrix:** Shows correct and incorrect predictions for each class.

Cross-validation supports model selection. The separate test set is reserved for final evaluation.

## 8. Dashboard Features

The Streamlit application contains six main sections.

### Overview

- Filtered title count.
- Movie and TV Show counts and shares.
- Distinct country count.
- Data completeness indicator.
- Content-type distribution.
- Titles by release year.
- Recently added titles.

### Catalogue Analytics

- Content-rating distribution.
- Top production countries.
- Genre distribution.
- Content duration distribution.
- Monthly catalogue additions.
- Downloadable catalogue data.

### Forecasting

- Task 4 model comparison.
- Forecasting metrics.
- Monthly forecast chart and table.
- Yearly forecast summary.
- Downloadable monthly forecast.

### Model Evaluation

- Task 5 classifier comparison.
- Accuracy, precision, recall, and F1-score when available.
- Cross-validation results.
- Confusion matrix.
- Feature-importance visualization when available.
- Saved-model availability status.

### Live Prediction

- Enter title metadata in an interactive form.
- Predict Movie or TV Show using the saved Task 5 classifier.
- View class probabilities if supported by the model.
- Download the prediction input and result.

The model artifact and its feature metadata must match the prediction form expected by `app.py`.

### Business Actions

- Catalogue strategy observations.
- Content-planning recommendations.
- Model-governance recommendations.
- Operational next steps.
- Downloadable business-insights report.

## 9. Installation

### Prerequisites

- Python installed.
- Visual Studio Code.
- VS Code Python extension.
- VS Code Jupyter extension for notebook work.
- Git, if cloning or pushing the project to GitHub.

The development environment may use Python 3.14. Package availability can vary by Python version. Use the project's selected interpreter and resolve any compatibility error reported by pip rather than assuming every package release supports every Python version.

### Step 1 – Get the project

Clone the repository:

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd Auspify_Data_Science_Internship
```

Or download and extract the repository ZIP, then open the extracted project folder in VS Code.

### Step 2 – Create a virtual environment

Windows:

```powershell
py -3.14 -m venv .venv
```

Replace `3.14` with the Python version installed on your computer if needed.

### Step 3 – Activate the environment

PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Command Prompt:

```cmd
.venv\Scripts\activate.bat
```

### Step 4 – Upgrade pip

```bash
python -m pip install --upgrade pip
```

### Step 5 – Install dependencies

From the project root:

```bash
python -m pip install -r requirements.txt
```

To install only the dashboard dependencies:

```bash
python -m pip install -r Task6_Netflix_Business_Insights_Dashboard/requirements.txt
```

Keep the root and dashboard requirements files consistent if both are used.

### Step 6 – Verify installation

```bash
python -c "import pandas, numpy, scipy, matplotlib, seaborn, sklearn, xgboost, statsmodels, nltk, openpyxl, plotly, streamlit, joblib; print('Required packages imported successfully')"
```

Check Streamlit:

```bash
python -m streamlit --version
```

List installed packages:

```bash
python -m pip list
```

## 10. Run the Project

### Launch the dashboard from the project root

Activate `.venv`, then run:

```bash
python -m streamlit run Task6_Netflix_Business_Insights_Dashboard/app.py
```

Or:

```bash
cd Task6_Netflix_Business_Insights_Dashboard
python -m streamlit run app.py
```

Streamlit prints a local URL in the terminal, usually:

```text
http://localhost:8501
```

Open that address in your browser.

Stop the server using `Ctrl + C` in the terminal.

If port 8501 is busy:

```bash
python -m streamlit run Task6_Netflix_Business_Insights_Dashboard/app.py --server.port 8502
```

## 11. Notebook Execution Order

For the complete workflow:

1. Run the preprocessing workflow to create `netflix_cleaned.csv`.
2. Run the EDA notebook.
3. Run the recommendation implementation or its associated notebook.
4. Run the Task 4 forecasting notebook.
5. Run the Task 5 classification notebook.
6. Launch the Task 6 dashboard.

For each notebook:

1. Open it in VS Code.
2. Select the project's `.venv` as the Python kernel.
3. Restart the kernel if stale variables or outputs are present.
4. Run cells from top to bottom.
5. Confirm that expected reports and model artifacts are saved.

**Run Task 4 and Task 5 before launching Task 6.** The dashboard reads their saved outputs. If the files are absent, the relevant dashboard section may display a warning or information message.

## 12. Outputs and Model Files

### Task 4 report examples

```text
outputs/reports/
├── task4_model_comparison.csv
├── task4_future_monthly_forecast.csv
├── task4_future_yearly_forecast.csv
└── task4_monthly_content_counts.csv
```

### Task 4 visualization examples

```text
outputs/model_evaluation/task4/
├── model_comparison_and_cv.png
├── walk_forward_cv_performance.png
├── actual_vs_predicted_comparison.png
├── future_monthly_content_forecast.png
└── xgboost_feature_importance.png
```

### Task 5 report examples

```text
outputs/reports/
├── task5_model_comparison.csv
├── task5_cross_validation_results.csv
├── task5_classification_report.csv
├── task5_feature_importance.csv
└── task5_prediction_results.csv
```

### Task 5 visualization example

```text
outputs/model_evaluation/task5/
└── confusion_matrix.png
```

### Model artifacts

```text
models/
├── task4_best_forecasting_model.pkl
└── task5_best_model.joblib
```

The exact filenames must match the save paths in the notebooks. The current dashboard expects:

```text
Dataset/processed/netflix_cleaned.csv
models/task5_best_model.joblib
```

and Task 4/5 reports under:

```text
outputs/reports/
```

## 13. Using the Dashboard

1. Start the Streamlit app.
2. Use the sidebar to filter content type, release-year range, and rating.
3. Search by title or director.
4. Review KPI cards and charts in Overview.
5. Explore ratings, countries, genres, duration, and monthly additions in Catalogue Analytics.
6. Review Task 4 forecasts in Forecasting.
7. Review Task 5 model and validation results in Model Evaluation.
8. Open Live Prediction, enter title metadata, and submit the form.
9. Review recommendations in Business Actions.
10. Use the download controls to export available data and reports.

### Key dashboard actions

- **Refresh data and reports:** Clears Streamlit caches and reloads source files.
- **Reset filters:** Restores the default filter state.
- **Export filtered CSV:** Downloads the current filtered catalogue.
- **Export Task 4 forecast:** Downloads the available monthly forecast report.
- **Download trained model:** Downloads the saved Task 5 model.
- **Predict content type:** Runs the saved classifier on the submitted metadata.
- **Download prediction result:** Exports prediction input and output.
- **Download business report:** Exports a Markdown summary of available findings and recommendations.

## 14. Troubleshooting

### Dataset not found

Confirm that this file exists:

```text
Dataset/processed/netflix_cleaned.csv
```

Place the dashboard folder within the project directory or update the project-root detection in `app.py`.

### Task 4 or Task 5 reports are missing

Run the relevant notebook, check its output path, and use the dashboard's Refresh action.

### Saved model not found

Run Task 5 and confirm that the artifact is saved at:

```text
models/task5_best_model.joblib
```

### `ModuleNotFoundError`

Activate the correct virtual environment and install the missing package:

```bash
python -m pip install <package-name>
```

Or install the project dependencies again:

```bash
python -m pip install -r requirements.txt
```

### Wrong Python interpreter in VS Code

1. Press `Ctrl + Shift + P`.
2. Select **Python: Select Interpreter**.
3. Choose the interpreter inside `.venv`.
4. Select the matching `.venv` kernel in the notebook.

### Streamlit command not recognised

Use:

```bash
python -m streamlit run Task6_Netflix_Business_Insights_Dashboard/app.py
```

### Prediction feature mismatch

The saved Task 5 model must contain the feature columns and preprocessing pipeline expected by the dashboard. Rerun the corrected Task 5 notebook and verify the model artifact's feature metadata.

## 15. Limitations

- Results depend on the supplied historical Netflix dataset and its coverage.
- Missing or incomplete metadata can affect analysis and predictions.
- Forecasts are projections, not confirmed future releases.
- Classification predictions are estimates and can be incorrect.
- Model performance can change as data patterns change.
- Country and genre fields may contain multiple comma-separated values, so category counts may represent mentions rather than unique titles.
- Business recommendations should be validated against current audience, licensing, financial, and market evidence before operational decisions.
- This project is not affiliated with or endorsed by Netflix.

## 16. Future Improvements

- Add automated dataset validation and schema checks.
- Add scheduled data refresh and model retraining.
- Monitor monthly forecasting errors as new observations arrive.
- Add classification drift and error monitoring.
- Improve recommendations with richer metadata or user-interaction data.
- Add segment-level and geographic analysis.
- Add downloadable PDF reports.
- Add authentication and access control for multi-user deployment.
- Deploy the dashboard to a hosting platform.
- Add automated tests for preprocessing, model loading, prediction, and dashboard data handling.

## 17. Author

**Sreeram Ganesh S**  
B.Tech – Information Technology  
Saranathan College of Engineering, Tiruchirappalli, Tamil Nadu, India

**Project:** Netflix Intelligence – Data Science and Business Insights  
**Internship:** Auspify Technologies – Data Science Internship

### Acknowledgement

Developed as part of the Data Science Internship at Auspify Technologies. The project demonstrates an end-to-end workflow covering data preprocessing, exploratory analysis, recommendation, forecasting, classification, interactive dashboard development, and business insights.
