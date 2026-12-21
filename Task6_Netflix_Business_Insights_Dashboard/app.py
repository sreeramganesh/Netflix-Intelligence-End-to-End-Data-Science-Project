from __future__ import annotations

from pathlib import Path
from datetime import datetime
import io
import json
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ============================================================
# PAGE CONFIGURATION AND THEME
# ============================================================
st.set_page_config(
    page_title="Netflix Intelligence | Business Insights",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp { background: linear-gradient(135deg, #080d18 0%, #101827 55%, #111827 100%); }
    [data-testid="stSidebar"] { background: #0b1220; border-right: 1px solid #263449; }
    .block-container { padding-top: 1.5rem; padding-bottom: 2.5rem; max-width: 1500px; }
    h1, h2, h3 { letter-spacing: -0.025em; }
    .hero {
        padding: 1.5rem 1.7rem; border-radius: 20px; margin-bottom: 1.1rem;
        background: linear-gradient(115deg, rgba(225,29,72,.23), rgba(30,64,175,.24));
        border: 1px solid rgba(148,163,184,.22);
    }
    .hero-kicker { color: #fda4af; font-size: .78rem; font-weight: 800; letter-spacing: .16em; text-transform: uppercase; }
    .hero-title { font-size: 2.15rem; font-weight: 850; margin: .25rem 0 .35rem; color: #f8fafc; }
    .hero-sub { color: #cbd5e1; font-size: 1rem; }
    .metric-card {
        padding: 1rem 1.1rem; border-radius: 16px; min-height: 112px;
        background: linear-gradient(145deg, #172338, #111b2c);
        border: 1px solid #2b3b53; box-shadow: 0 8px 22px rgba(0,0,0,.16);
    }
    .metric-label { color: #9fb0c7; font-size: .82rem; font-weight: 650; }
    .metric-value { color: #f8fafc; font-size: 1.75rem; font-weight: 850; margin-top: .25rem; }
    .metric-note { color: #93a4bb; font-size: .75rem; margin-top: .1rem; }
    .section-note { color: #a8b6ca; font-size: .92rem; }
    .status-pill {
        display:inline-block; padding:.25rem .65rem; border-radius:999px;
        background:rgba(16,185,129,.13); color:#6ee7b7; border:1px solid rgba(16,185,129,.3);
        font-size:.75rem; font-weight:700;
    }
    div[data-testid="stTabs"] button { font-weight: 700; }
    div[data-testid="stDownloadButton"] button { border-radius: 10px; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ============================================================
# PROJECT PATHS AND DATA LOADING
# ============================================================
HERE = Path(__file__).resolve().parent
ROOT_CANDIDATES = [HERE, *HERE.parents, Path.cwd(), *Path.cwd().parents]
PROJECT_ROOT = next(
    (p for p in ROOT_CANDIDATES if (p / "Dataset" / "processed" / "netflix_cleaned.csv").exists()),
    None,
)

if PROJECT_ROOT is None:
    st.error(
        "Project dataset not found. Expected "
        "`Dataset/processed/netflix_cleaned.csv` in the internship project root."
    )
    st.stop()

DATA_PATH = PROJECT_ROOT / "Dataset" / "processed" / "netflix_cleaned.csv"
REPORT_DIR = PROJECT_ROOT / "outputs" / "reports"
TASK4_FIGURES = PROJECT_ROOT / "outputs" / "model_evaluation" / "task4"
TASK5_FIGURES = PROJECT_ROOT / "outputs" / "model_evaluation" / "task5"
MODEL_PATH = PROJECT_ROOT / "models" / "task5_best_model.joblib"

@st.cache_data(show_spinner="Loading Netflix catalogue...")
def load_dataset(path: str, modified: float) -> pd.DataFrame:
    data = pd.read_csv(path)
    if "date_added" in data.columns:
        data["date_added"] = pd.to_datetime(data["date_added"], errors="coerce")
    if "release_year" in data.columns:
        data["release_year"] = pd.to_numeric(data["release_year"], errors="coerce")
    return data

@st.cache_data(show_spinner=False)
def load_csv(path: str, modified: float = 0) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        return pd.DataFrame()
    return pd.read_csv(p)

@st.cache_resource(show_spinner=False)
def load_model(path: str, modified: float):
    return joblib.load(path) if Path(path).exists() else None

def safe_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")

def split_values(series: pd.Series) -> pd.Series:
    return (
        series.dropna().astype(str).str.split(",").explode().str.strip()
        .replace("", np.nan).dropna()
    )

def metric_card(label: str, value: str, note: str = ""):
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>',
        unsafe_allow_html=True,
    )

def plotly_style(fig, height: int = 360):
    fig.update_layout(
        template="plotly_dark",
        height=height,
        margin=dict(l=20, r=20, t=65, b=25),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend_title_text="",
        font=dict(family="Arial", color="#dbe5f2"),
        title_font=dict(size=17, color="#f8fafc"),
    )
    return fig

def first_existing(columns, candidates):
    for name in candidates:
        if name in columns:
            return name
    return None

# Load core dataset and available Task 4/5 artifacts.
data_mtime = DATA_PATH.stat().st_mtime
df = load_dataset(str(DATA_PATH), data_mtime)

def report(name: str) -> pd.DataFrame:
    p = REPORT_DIR / name
    return load_csv(str(p), p.stat().st_mtime if p.exists() else 0)

monthly_forecast = report("task4_future_monthly_forecast.csv")
yearly_forecast = report("task4_future_yearly_forecast.csv")
task4_comparison = report("task4_model_comparison.csv")
task5_comparison = report("task5_model_comparison.csv")
task5_cv = report("task5_cross_validation_results.csv")
task5_classification = report("task5_classification_report.csv")
task5_importance = report("task5_feature_importance.csv")

model_artifact = load_model(str(MODEL_PATH), MODEL_PATH.stat().st_mtime) if MODEL_PATH.exists() else None

# ============================================================
# HEADER
# ============================================================
st.markdown(
    """
    <div class="hero">
      <div class="hero-title">🎬 Netflix Intelligence Dashboard</div>
      <div class="hero-sub">Explore catalogue patterns, review predictive models, inspect forecasts and turn data into business actions.</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ============================================================
# SIDEBAR FILTERS AND KEY ACTIONS
# ============================================================
with st.sidebar:
    st.markdown("## 🎛️ Dashboard controls")
    st.caption("Filters apply to catalogue analytics and overview metrics.")

    if st.button("↻ Refresh data and reports", use_container_width=True):
        st.cache_data.clear()
        st.cache_resource.clear()
        st.rerun()

    if st.button("✕ Reset all filters", use_container_width=True):
        for key in ["content_filter", "year_filter", "rating_filter", "search_filter"]:
            st.session_state.pop(key, None)
        st.rerun()

    st.divider()
    content_options = ["All content"]
    if "type" in df.columns:
        content_options += sorted(df["type"].dropna().astype(str).unique().tolist())
    content_filter = st.selectbox("Content type", content_options, key="content_filter")

    years = sorted(safe_numeric(df["release_year"]).dropna().astype(int).unique().tolist()) if "release_year" in df else []
    year_filter = st.slider(
        "Release year range",
        min_value=int(min(years)) if years else 1900,
        max_value=int(max(years)) if years else 2026,
        value=(int(min(years)), int(max(years))) if years else (1900, 2026),
        key="year_filter",
        disabled=not bool(years),
    )

    ratings = sorted(df["rating"].dropna().astype(str).unique().tolist()) if "rating" in df else []
    rating_filter = st.multiselect("Content rating", ratings, default=[], key="rating_filter")

    search_filter = st.text_input("Search title / director", key="search_filter", placeholder="Type a keyword...")

    st.divider()
    st.markdown("### ⚡ Key actions")
    st.caption("Export the current filtered view or download the model and report artifacts.")
    if MODEL_PATH.exists():
        st.download_button(
            "⬇ Download trained model",
            data=MODEL_PATH.read_bytes(),
            file_name="task5_best_model.joblib",
            mime="application/octet-stream",
            use_container_width=True,
        )
    else:
        st.info("Run Task 5 to create the trained model artifact.")

# Apply filters.
filtered = df.copy()
if content_filter != "All content" and "type" in filtered:
    filtered = filtered[filtered["type"].astype(str) == content_filter]
if years and "release_year" in filtered:
    rel_year = safe_numeric(filtered["release_year"])
    filtered = filtered[rel_year.between(year_filter[0], year_filter[1])]
if rating_filter and "rating" in filtered:
    filtered = filtered[filtered["rating"].astype(str).isin(rating_filter)]
if search_filter.strip():
    query = search_filter.strip().lower()
    search_cols = [c for c in ["title", "director"] if c in filtered]
    if search_cols:
        mask = pd.Series(False, index=filtered.index)
        for col in search_cols:
            mask |= filtered[col].fillna("").astype(str).str.lower().str.contains(query, regex=False)
        filtered = filtered[mask]

# ============================================================
# TOP KPIS
# ============================================================
total_titles = len(filtered)
movie_count = int((filtered["type"] == "Movie").sum()) if "type" in filtered else 0
show_count = int((filtered["type"] == "TV Show").sum()) if "type" in filtered else 0
country_count = int(len(split_values(filtered["country"]).unique())) if "country" in filtered else 0
movie_share = movie_count / total_titles * 100 if total_titles else 0
tv_share = show_count / total_titles * 100 if total_titles else 0

kpis = st.columns(5)
with kpis[0]: metric_card("FILTERED TITLES", f"{total_titles:,}", "Catalogue records")
with kpis[1]: metric_card("MOVIES", f"{movie_count:,}", f"{movie_share:.1f}% of view")
with kpis[2]: metric_card("TV SHOWS", f"{show_count:,}", f"{tv_share:.1f}% of view")
with kpis[3]: metric_card("COUNTRIES", f"{country_count:,}", "Distinct country names")
with kpis[4]: metric_card("DATA COMPLETENESS", f"{(1-filtered.isna().mean().mean())*100:.1f}%", "Non-missing cells")

st.markdown("<br>", unsafe_allow_html=True)

# Download current filtered data action.
csv_bytes = filtered.to_csv(index=False).encode("utf-8")
action_left, action_mid, action_right = st.columns([1.3, 1.3, 2.4])
with action_left:
    st.download_button(
        "⬇ Export filtered CSV",
        data=csv_bytes,
        file_name="netflix_filtered_catalogue.csv",
        mime="text/csv",
        use_container_width=True,
    )
with action_mid:
    st.download_button(
        "⬇ Export Task 4 forecast",
        data=monthly_forecast.to_csv(index=False).encode("utf-8") if not monthly_forecast.empty else b"",
        file_name="task4_monthly_forecast.csv",
        mime="text/csv",
        disabled=monthly_forecast.empty,
        use_container_width=True,
    )
with action_right:
    st.markdown(
        f'<span class="status-pill">● Dashboard ready</span> '
        f'<span class="section-note"> Dataset: {DATA_PATH.name} · Updated: '
        f'{datetime.fromtimestamp(data_mtime).strftime("%d %b %Y, %I:%M %p")}</span>',
        unsafe_allow_html=True,
    )

# ============================================================
# MAIN TABS
# ============================================================
tabs = st.tabs([
    "🏠 Overview",
    "📊 Catalogue analytics",
    "📈 Forecasting",
    "🧠 Model evaluation",
    "🤖 Live prediction",
    "💡 Business actions",
])

# -------------------- OVERVIEW --------------------
with tabs[0]:
    st.subheader("Catalogue at a glance")
    st.markdown('<p class="section-note">A high-level view of the filtered Netflix catalogue.</p>', unsafe_allow_html=True)
    left, right = st.columns([1, 1.35])
    with left:
        if "type" in filtered and not filtered.empty:
            type_df = filtered["type"].value_counts().rename_axis("Content type").reset_index(name="Titles")
            fig = px.pie(type_df, names="Content type", values="Titles", hole=.62, title="Content mix")
            fig.update_traces(textposition="inside", textinfo="percent+label")
            st.plotly_chart(plotly_style(fig, 350), use_container_width=True)
        else:
            st.info("No content-type data available for the selected filters.")
    with right:
        if "release_year" in filtered and not filtered.empty:
            release_df = (
                safe_numeric(filtered["release_year"]).dropna().astype(int)
                .value_counts().sort_index().rename_axis("Release year").reset_index(name="Titles")
            )
            fig = px.area(release_df, x="Release year", y="Titles", title="Titles by release year")
            st.plotly_chart(plotly_style(fig, 350), use_container_width=True)
        else:
            st.info("Release-year information is unavailable.")
    st.markdown("#### Recently added titles")
    if "date_added" in filtered:
        recent = filtered.sort_values("date_added", ascending=False, na_position="last")
    else:
        recent = filtered
    visible_cols = [c for c in ["title", "type", "date_added", "release_year", "rating", "country", "listed_in"] if c in recent]
    st.dataframe(recent[visible_cols].head(15), use_container_width=True, hide_index=True)
    st.caption(f"Showing up to 15 records from {len(filtered):,} filtered titles.")

# -------------------- CATALOGUE ANALYTICS --------------------
with tabs[1]:
    st.subheader("Explore catalogue composition")
    c1, c2 = st.columns(2)
    with c1:
        if "rating" in filtered:
            rating_df = filtered["rating"].fillna("Not specified").value_counts().head(12).rename_axis("Rating").reset_index(name="Titles")
            fig = px.bar(rating_df, x="Titles", y="Rating", orientation="h", title="Content ratings")
            st.plotly_chart(plotly_style(fig, 400), use_container_width=True)
        if "country" in filtered:
            country_df = split_values(filtered["country"]).value_counts().head(12).rename_axis("Country").reset_index(name="Titles")
            fig = px.bar(country_df, x="Titles", y="Country", orientation="h", title="Top production countries")
            st.plotly_chart(plotly_style(fig, 430), use_container_width=True)
    with c2:
        if "listed_in" in filtered:
            genre_df = split_values(filtered["listed_in"]).value_counts().head(15).rename_axis("Genre").reset_index(name="Titles")
            fig = px.treemap(genre_df, path=["Genre"], values="Titles", title="Genre distribution")
            st.plotly_chart(plotly_style(fig, 400), use_container_width=True)
        if "duration" in filtered:
            duration_df = filtered["duration"].dropna().astype(str).value_counts().head(12).rename_axis("Duration").reset_index(name="Titles")
            fig = px.bar(duration_df, x="Duration", y="Titles", title="Most common durations")
            st.plotly_chart(plotly_style(fig, 350), use_container_width=True)
    st.markdown("#### Content added over time")
    if "date_added" in filtered:
        timeline = filtered.dropna(subset=["date_added"]).assign(Month=lambda x: x["date_added"].dt.to_period("M").dt.to_timestamp())
        timeline = timeline.groupby("Month").size().reset_index(name="Titles added")
        if not timeline.empty:
            fig = px.line(timeline, x="Month", y="Titles added", markers=True, title="Monthly catalogue additions")
            st.plotly_chart(plotly_style(fig, 390), use_container_width=True)
    st.download_button(
        "⬇ Download catalogue analytics data",
        filtered.to_csv(index=False).encode("utf-8"),
        "netflix_catalogue_analytics_data.csv",
        "text/csv",
    )

# -------------------- FORECASTING --------------------
with tabs[2]:
    st.subheader("Task 4 · Forecasting and trend intelligence")
    st.markdown('<p class="section-note">Historical model outputs from the Task 4 forecasting notebook.</p>', unsafe_allow_html=True)
    if not task4_comparison.empty:
        st.markdown("#### Forecast model comparison")
        st.dataframe(task4_comparison, use_container_width=True, hide_index=True)
        rmse_col = first_existing(task4_comparison.columns, ["CV_Mean_RMSE", "CV RMSE", "Holdout_RMSE"])
        if "Model" in task4_comparison and rmse_col:
            fig = px.bar(task4_comparison, x="Model", y=rmse_col, title=f"Model comparison · {rmse_col}", text_auto=".2f")
            st.plotly_chart(plotly_style(fig, 350), use_container_width=True)
    else:
        st.warning("Task 4 model comparison report is not available. Run the Task 4 notebook and save its reports.")

    if not monthly_forecast.empty:
        month_col = first_existing(monthly_forecast.columns, ["Month", "Date", "Forecast_Month"])
        value_col = first_existing(monthly_forecast.columns, ["Forecasted_Titles", "Forecast", "Predicted_Titles", "Predicted_Count"])
        if month_col and value_col:
            forecast_df = monthly_forecast.copy()
            forecast_df[month_col] = pd.to_datetime(forecast_df[month_col], errors="coerce")
            forecast_df[value_col] = safe_numeric(forecast_df[value_col])
            fig = px.line(forecast_df, x=month_col, y=value_col, markers=True, title="Monthly content-addition forecast")
            st.plotly_chart(plotly_style(fig, 420), use_container_width=True)
        st.dataframe(monthly_forecast, use_container_width=True, hide_index=True)
    else:
        st.info("Monthly forecast file not found yet. Run Task 4 to populate this section.")

    if not yearly_forecast.empty:
        st.markdown("#### Yearly forecast summary")
        st.dataframe(yearly_forecast, use_container_width=True, hide_index=True)
        year_col = first_existing(yearly_forecast.columns, ["Year", "year"])
        count_col = first_existing(yearly_forecast.columns, ["Total_Titles", "Forecasted_Titles", "Titles", "Count"])
        if year_col and count_col:
            fig = px.bar(yearly_forecast, x=year_col, y=count_col, title="Yearly catalogue trend")
            st.plotly_chart(plotly_style(fig, 350), use_container_width=True)

    st.info("Forecasts are projections based on the historical dataset, not confirmed future Netflix release schedules.")

# -------------------- MODEL EVALUATION --------------------
with tabs[3]:
    st.subheader("Task 5 · Classification model laboratory")
    if not task5_comparison.empty:
        score_cols = [c for c in ["Accuracy", "Precision_Macro", "Recall_Macro", "F1_Macro"] if c in task5_comparison]
        if score_cols and "Model" in task5_comparison:
            score_df = task5_comparison.melt(id_vars="Model", value_vars=score_cols, var_name="Metric", value_name="Score")
            fig = px.bar(score_df, x="Model", y="Score", color="Metric", barmode="group", title="Classifier performance comparison", text_auto=".3f")
            fig.update_yaxes(range=[0, 1])
            st.plotly_chart(plotly_style(fig, 430), use_container_width=True)
        st.dataframe(task5_comparison, use_container_width=True, hide_index=True)
    else:
        st.warning("Task 5 model comparison report is missing. Run the Task 5 notebook first.")

    if not task5_cv.empty:
        st.markdown("#### Cross-validation stability")
        cv_metric = first_existing(task5_cv.columns, ["CV_F1_Macro_Mean", "CV_Accuracy_Mean"])
        if cv_metric and "Model" in task5_cv:
            fig = px.bar(task5_cv, x="Model", y=cv_metric, error_y="CV_F1_Macro_Std" if "CV_F1_Macro_Std" in task5_cv else None, title=f"5-fold cross-validation · {cv_metric}", text_auto=".3f")
            fig.update_yaxes(range=[0, 1])
            st.plotly_chart(plotly_style(fig, 350), use_container_width=True)
        st.dataframe(task5_cv, use_container_width=True, hide_index=True)

    col_a, col_b = st.columns(2)
    with col_a:
        cm_file = next((p for p in [TASK5_FIGURES / "confusion_matrix.png", TASK5_FIGURES / "task5_confusion_matrix.png"] if p.exists()), None)
        if cm_file:
            st.image(str(cm_file), caption="Best classifier confusion matrix", use_container_width=True)
        else:
            st.caption("Confusion matrix image will appear after the Task 5 notebook saves it.")
    with col_b:
        if not task5_importance.empty:
            st.markdown("#### Feature importance")
            feature_col = first_existing(task5_importance.columns, ["Feature", "feature"])
            importance_col = first_existing(task5_importance.columns, ["Importance", "importance", "Mean_Importance"])
            if feature_col and importance_col:
                imp = task5_importance.sort_values(importance_col, ascending=True).tail(12)
                fig = px.bar(imp, x=importance_col, y=feature_col, orientation="h", title="Most influential features")
                st.plotly_chart(plotly_style(fig, 350), use_container_width=True)
            else:
                st.dataframe(task5_importance, use_container_width=True)
        elif not task5_classification.empty:
            st.dataframe(task5_classification, use_container_width=True)
        else:
            st.caption("Feature importance report will appear after Task 5 completes.")

    if model_artifact:
        st.success(f"Saved prediction model available: {model_artifact.get('model_name', 'Classifier')}")
    else:
        st.info("No saved Task 5 classifier found yet. Run the Task 5 notebook to enable live prediction.")

# -------------------- LIVE PREDICTION --------------------
with tabs[4]:
    st.subheader("🤖 Predict a title's content type")
    st.markdown('<p class="section-note">Enter title metadata and use the trained Task 5 classifier to estimate Movie or TV Show.</p>', unsafe_allow_html=True)
    if not model_artifact:
        st.warning("Prediction is unavailable because `models/task5_best_model.joblib` was not found. Run Task 5 first.")
    else:
        model = model_artifact.get("model")
        feature_columns = model_artifact.get("feature_columns", [])
        st.caption(f"Model loaded: {model_artifact.get('model_name', 'Saved classifier')} · Target: {model_artifact.get('target_column', 'type')}")
        with st.form("title_prediction_form", border=True):
            form_cols = st.columns(2)
            user_values = {}
            for idx, col in enumerate(feature_columns):
                container = form_cols[idx % 2]
                if col == "release_year":
                    user_values[col] = container.number_input("Release year", min_value=1900, max_value=2035, value=2020, step=1)
                elif col == "date_added_year":
                    user_values[col] = container.number_input("Date added year", min_value=1900, max_value=2035, value=2026, step=1)
                elif col == "date_added_month":
                    user_values[col] = container.selectbox("Date added month", list(range(1, 13)), index=0, format_func=lambda m: datetime(2000, m, 1).strftime("%B"))
                elif col in ["country", "rating", "listed_in"]:
                    choices = sorted(df[col].dropna().astype(str).unique().tolist()) if col in df else []
                    if not choices:
                        choices = ["Unknown"]
                    user_values[col] = container.selectbox(col.replace("_", " ").title(), choices[:300] + (["Other"] if "Other" not in choices else []))
                    if user_values[col] == "Other":
                        user_values[col] = container.text_input(f"Enter {col.replace('_', ' ')}", "Unknown")
                else:
                    user_values[col] = container.text_input(col.replace("_", " ").title(), "Unknown")
            submitted = st.form_submit_button("✨ Predict content type", type="primary", use_container_width=True)

        if submitted:
            try:
                input_frame = pd.DataFrame([user_values], columns=feature_columns)
                prediction = model.predict(input_frame)[0]
                st.success(f"Predicted content type: **{prediction}**")
                if hasattr(model, "predict_proba"):
                    probabilities = model.predict_proba(input_frame)[0]
                    probability_df = pd.DataFrame({"Content type": model.classes_, "Probability": probabilities})
                    fig = px.bar(probability_df, x="Content type", y="Probability", text_auto=".1%", title="Prediction confidence")
                    fig.update_yaxes(range=[0, 1], tickformat=".0%")
                    st.plotly_chart(plotly_style(fig, 300), use_container_width=True)
                st.download_button(
                    "⬇ Download prediction result",
                    input_frame.assign(predicted_type=prediction).to_csv(index=False).encode("utf-8"),
                    "netflix_content_type_prediction.csv",
                    "text/csv",
                )
            except Exception as exc:
                st.error(f"Prediction could not be completed: {exc}")
                st.caption("Check that the Task 5 model artifact and feature columns match the current notebook.")

# -------------------- BUSINESS ACTIONS / REPORT --------------------
with tabs[5]:
    st.subheader("💡 Business insights and recommended actions")
    st.markdown(
        """
        <div class="hero">
          <div class="hero-kicker">Decision support</div>
          <div class="hero-title" style="font-size:1.45rem">From catalogue signals to practical next steps</div>
          <div class="hero-sub">Use these findings as hypotheses to investigate, not as standalone investment or licensing decisions.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    action1, action2 = st.columns(2)
    with action1:
        st.markdown("### 🎯 Catalogue strategy")
        st.markdown(
            "- Track the Movie / TV Show balance by release year and content rating.\n"
            "- Compare genre and country representation to identify underrepresented catalogue segments.\n"
            "- Review the newest additions separately from historical release-year patterns."
        )
        st.markdown("### 📅 Content planning")
        st.markdown(
            "- Treat Task 4 monthly forecasts as directional baselines.\n"
            "- Compare actual additions with forecasts when new observations become available.\n"
            "- Investigate large forecast errors before adjusting acquisition plans."
        )
    with action2:
        st.markdown("### 🧪 Model governance")
        st.markdown(
            "- Choose classifiers using training-only cross-validation.\n"
            "- Preserve the held-out test set for final unbiased evaluation.\n"
            "- Monitor class-level errors and retrain when the catalogue changes."
        )
        st.markdown("### 🚀 Key actions")
        st.markdown(
            "1. Refresh the dataset and rerun Tasks 4 and 5.\n"
            "2. Review model errors and forecast deviations.\n"
            "3. Validate genre and country opportunities with current market data.\n"
            "4. Share the dashboard and documented recommendations with stakeholders."
        )

    # Build a downloadable professional summary from the currently available artifacts.
    report_lines = [
        "# Netflix Data Science Business Insights",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        "",
        "## Filtered catalogue snapshot",
        f"- Titles: {total_titles:,}",
        f"- Movies: {movie_count:,} ({movie_share:.1f}%)",
        f"- TV Shows: {show_count:,} ({tv_share:.1f}%)",
        f"- Distinct country names: {country_count:,}",
        "",
        "## Task 4 forecasting",
    ]
    if not task4_comparison.empty:
        best_forecast = task4_comparison.iloc[0]
        report_lines += [
            f"- Top model in saved comparison: {best_forecast.get('Model', 'Not available')}",
            f"- CV mean RMSE: {best_forecast.get('CV_Mean_RMSE', 'Not available')}",
            f"- Holdout RMSE: {best_forecast.get('Holdout_RMSE', 'Not available')}",
        ]
    else:
        report_lines.append("- Task 4 comparison report not available.")
    report_lines += ["", "## Task 5 classification"]
    if not task5_cv.empty:
        best_classifier = task5_cv.sort_values("CV_F1_Macro_Mean", ascending=False).iloc[0]
        report_lines += [
            f"- Best classifier by training CV macro-F1: {best_classifier.get('Model', 'Not available')}",
            f"- CV macro-F1: {best_classifier.get('CV_F1_Macro_Mean', 'Not available')}",
            f"- CV accuracy: {best_classifier.get('CV_Accuracy_Mean', 'Not available')}",
        ]
    else:
        report_lines.append("- Task 5 cross-validation report not available.")
    report_lines += [
        "",
        "## Recommended actions",
        "- Use forecasts as directional planning inputs and review errors over time.",
        "- Review genre, country, rating and content-type representation for catalogue gaps.",
        "- Select models with training-only cross-validation and retain a separate test set.",
        "- Validate operational recommendations using current audience, licensing and market evidence.",
        "",
        "## Limitations",
        "- Findings depend on the supplied historical Netflix dataset.",
        "- Forecasts are projections, not confirmed future release schedules.",
        "- Classification outputs are estimates and may not generalize to new catalogue conditions.",
    ]
    st.download_button(
        "⬇ Download professional business insights report",
        data="\n".join(report_lines).encode("utf-8"),
        file_name="task6_netflix_business_insights_report.md",
        mime="text/markdown",
        type="primary",
    )

# ============================================================
# FOOTER
# ============================================================
st.divider()
st.caption(
    "Netflix Intelligence Dashboard · Auspify Technologies Data Science Internship · "
    "Analytical outputs reflect the supplied dataset and saved notebook artifacts."
)
