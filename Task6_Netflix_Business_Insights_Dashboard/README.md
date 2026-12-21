## Task 6 – Netflix Data Science Business Insights Dashboard

This Streamlit dashboard combines:

- Dataset overview and interactive filters
- Content analytics (type, release year, ratings, genres, countries)
- Task 4 monthly and yearly forecasting outputs
- Task 5 classifier comparison and cross-validation reports
- Interactive Movie / TV Show prediction using the saved Task 5 pipeline
- Business insights and recommendations

## Expected project structure

Place this folder inside `Auspify_Data_Science_Internship/` or run it from a location where the project root is an ancestor.

The dashboard expects:

- `Dataset/processed/netflix_cleaned.csv`
- `outputs/reports/task4_future_monthly_forecast.csv`
- `outputs/reports/task4_future_yearly_forecast.csv`
- `outputs/reports/task4_model_comparison.csv`
- `outputs/reports/task5_model_comparison.csv`
- `outputs/reports/task5_cross_validation_results.csv`
- `outputs/reports/task5_classification_report.csv`
- `outputs/model_evaluation/task5/confusion_matrix.png`
- `models/task5_best_model.joblib`

Run the corrected Task 4 and Task 5 notebooks first so the reports and model artifact are current.

## Run

From the active project `.venv` terminal:

```bash
python -m pip install -r Task6_Netflix_Business_Insights_Dashboard/requirements.txt
streamlit run Task6_Netflix_Business_Insights_Dashboard/app.py
```

The dashboard opens in your browser. The app reads project data and saved artifacts; it does not modify the source dataset.
