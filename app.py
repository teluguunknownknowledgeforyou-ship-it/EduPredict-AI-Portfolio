from pathlib import Path

import joblib
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import LinearRegression

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="EduPredict AI",
    page_icon="🎓",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent

DATA_PATHS = [
    BASE_DIR / "data" / "student-mat.csv",
    BASE_DIR / "student-mat.csv"
]

MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)

MODEL_PATH = MODEL_DIR / "student_model.pkl"


# ==========================================
# 2. PROFESSIONAL DESIGN
# ==========================================

st.markdown("""
<style>
.main-title {
    font-size: 40px;
    font-weight: 800;
    text-align: center;
    color: #3B82F6;
}
.sub-title {
    text-align: center;
    color: gray;
    font-size: 17px;
    margin-bottom: 25px;
}
div[data-testid="stMetric"] {
    background-color: rgba(128,128,128,0.08);
    padding: 18px;
    border-radius: 12px;
    border: 1px solid rgba(128,128,128,0.2);
}
</style>
""", unsafe_allow_html=True)

st.markdown(
    '<div class="main-title">🎓 EduPredict AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="sub-title">'
    'Student Performance Prediction System | Machine Learning Dashboard'
    '</div>',
    unsafe_allow_html=True
)


# ==========================================
# 3. DATASET LOADING
# ==========================================

@st.cache_data
def load_data():

    for path in DATA_PATHS:

        if path.exists():

            return pd.read_csv(
                path,
                sep=";",
                encoding="utf-8"
            )

    return None


df = load_data()

if df is None:
    st.error(
        "Dataset not found! Put student-mat.csv "
        "inside the data folder."
    )
    st.stop()

if "G3" not in df.columns:
    st.error("Dataset must contain the G3 final grade column.")
    st.stop()

df = df.copy()

df["G3"] = pd.to_numeric(
    df["G3"],
    errors="coerce"
)

df = df.dropna(subset=["G3"])

if len(df) < 5:
    st.error("Not enough valid student records.")
    st.stop()

st.success("Dataset loaded successfully!")


# ==========================================
# 4. MACHINE LEARNING MODEL TRAINING
# ==========================================

@st.cache_resource
def train_models(data):

    X = data.drop(columns=["G3"])
    y = data["G3"]

    numeric_features = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_features = X.select_dtypes(
        exclude=["number"]
    ).columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    def create_preprocessor():

        numeric_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median"))
        ])

        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ])

        return ColumnTransformer([
            ("numeric", numeric_pipeline, numeric_features),
            ("categorical", categorical_pipeline, categorical_features)
        ])

    algorithms = {
        "Random Forest": RandomForestRegressor(
            n_estimators=150,
            max_depth=10,
            random_state=42
        ),

        "Decision Tree": DecisionTreeRegressor(
            max_depth=10,
            random_state=42
        ),

        "Linear Regression": LinearRegression()
    }

    trained_models = {}
    predictions_by_model = {}
    results = []

    for name, algorithm in algorithms.items():

        model_pipeline = Pipeline([
            ("preprocessor", create_preprocessor()),
            ("regressor", algorithm)
        ])

        model_pipeline.fit(X_train, y_train)

        predictions = model_pipeline.predict(X_test)

        mae = mean_absolute_error(y_test, predictions)
        r2 = r2_score(y_test, predictions)

        trained_models[name] = model_pipeline
        predictions_by_model[name] = predictions

        results.append({
            "Model": name,
            "MAE": mae,
            "R2 Score": r2
        })

    results_df = pd.DataFrame(results)

    best_name = results_df.sort_values(
        "MAE"
    ).iloc[0]["Model"]

    best_model = trained_models[best_name]

    return (
        X,
        X_test,
        y_test,
        trained_models,
        predictions_by_model,
        results_df,
        best_name,
        best_model
    )


# ==========================================
# 5. MODEL SELECTION
# ==========================================

(
    X,
    X_test,
    y_test,
    trained_models,
    predictions_by_model,
    results_df,
    best_name,
    best_model
) = train_models(df)

# Keep Random Forest references for the dashboard
rf_model = trained_models["Random Forest"]
rf_predictions = predictions_by_model["Random Forest"]

rf_mae = results_df.loc[
    results_df["Model"] == "Random Forest",
    "MAE"
].iloc[0]

rf_r2 = results_df.loc[
    results_df["Model"] == "Random Forest",
    "R2 Score"
].iloc[0]

st.success(f"Best Model by MAE: {best_name}")

st.write(
    "Best Model MAE:",
    round(
        results_df.loc[
            results_df["Model"] == best_name,
            "MAE"
        ].iloc[0],
        3
    )
)

# ==========================================
# 6. SIDEBAR NAVIGATION
# ==========================================

st.sidebar.title("🎓 EduPredict AI")
st.sidebar.caption("Machine Learning Dashboard")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Model Performance",
        "Feature Importance",
        "Student Prediction",
        "Dataset Statistics"
    ]
)

st.sidebar.divider()

st.sidebar.success("Models trained successfully")

st.sidebar.write(f"Total students: {len(df)}")
st.sidebar.write(f"Selected model: {best_name}")


# ==========================================
# 7. DASHBOARD
# ==========================================

if page == "Dashboard":

    st.header("📊 Dashboard Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Students", len(df))
    col2.metric("Average Grade", round(df["G3"].mean(), 2))
    col3.metric("Random Forest MAE", round(rf_mae, 2))
    col4.metric("Random Forest R²", round(rf_r2, 3))

    st.divider()

    st.subheader("📈 Student Grade Distribution")

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(df["G3"], bins=15, edgecolor="black")
    ax.set_xlabel("Final Grade")
    ax.set_ylabel("Number of Students")
    ax.set_title("Student Grade Distribution")

    st.pyplot(fig)
    plt.close(fig)

    st.divider()

    st.subheader("🎯 Actual vs Predicted Grades")

    comparison = pd.DataFrame({
        "Actual Grade": y_test.values,
        "Predicted Grade": rf_predictions
    })

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.scatter(
        comparison["Actual Grade"],
        comparison["Predicted Grade"],
        alpha=0.7
    )

    ax.plot([0, 20], [0, 20], linestyle="--")

    ax.set_xlabel("Actual Grade")
    ax.set_ylabel("Predicted Grade")
    ax.set_xlim(0, 20)
    ax.set_ylim(0, 20)

    st.pyplot(fig)
    plt.close(fig)


# ==========================================
# 8. MODEL PERFORMANCE
# ==========================================

elif page == "Model Performance":

    st.header("🤖 Model Performance Analysis")

    st.write("Machine learning model evaluation results.")

    st.subheader("Model Comparison Table")

    st.dataframe(
        results_df.round(3),
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    st.subheader("Mean Absolute Error Comparison")

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.bar(
        results_df["Model"],
        results_df["MAE"]
    )

    ax.set_ylabel("Mean Absolute Error")
    ax.set_title("MAE Comparison - Lower is Better")

    plt.xticks(rotation=15)
    plt.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    st.divider()

    st.subheader("R² Score Comparison")

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.bar(
        results_df["Model"],
        results_df["R2 Score"]
    )

    ax.set_ylabel("R² Score")
    ax.set_title("R² Score Comparison")

    plt.xticks(rotation=15)
    plt.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    st.info(
        "MAE measures average prediction error. "
        "R² measures how well the model explains "
        "variation in student grades."
    )


# ==========================================
# 9. FEATURE IMPORTANCE
# ==========================================

elif page == "Feature Importance":

    st.header("📊 Feature Importance Analysis")

    forest = rf_model.named_steps["regressor"]

    feature_names = (
        rf_model.named_steps["preprocessor"]
        .get_feature_names_out()
    )

    importance_values = forest.feature_importances_

    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importance_values
    })

    importance_df = importance_df.sort_values(
        "Importance",
        ascending=False
    )

    st.subheader("Top 15 Important Features")

    top_features = importance_df.head(15).sort_values(
        "Importance",
        ascending=True
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.barh(
        top_features["Feature"],
        top_features["Importance"]
    )

    ax.set_xlabel("Importance")
    ax.set_title("Random Forest Feature Importance")

    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    with st.expander("View all feature importance values"):
        st.dataframe(
            importance_df,
            use_container_width=True,
            hide_index=True
        )

    st.caption(
        "Feature importance shows how the model uses "
        "features. It does not prove causation."
    )


# ==========================================
# 10. STUDENT PREDICTION
# ==========================================

elif page == "Student Prediction":

    st.header("🎯 Student Performance Prediction")

    st.write(
        "Enter student information to estimate "
        "the final academic grade."
    )

    input_data = {}

    with st.form("prediction_form"):

        st.subheader("Student Information")

        columns = st.columns(2)

        for index, column in enumerate(X.columns):

            series = df[column]

            with columns[index % 2]:

                if pd.api.types.is_numeric_dtype(series):

                    minimum = float(series.min())
                    maximum = float(series.max())
                    default = float(series.median())

                    if minimum == maximum:
                        input_data[column] = minimum

                    elif pd.api.types.is_integer_dtype(series):

                        input_data[column] = st.slider(
                            column,
                            min_value=int(minimum),
                            max_value=int(maximum),
                            value=int(default)
                        )

                    else:

                        input_data[column] = st.slider(
                            column,
                            min_value=minimum,
                            max_value=maximum,
                            value=default
                        )

                else:

                    options = sorted(
                        series.dropna().astype(str).unique()
                    )

                    input_data[column] = st.selectbox(
                        column,
                        options
                    )

        submitted = st.form_submit_button(
            "Predict Student Performance",
            use_container_width=True
        )

    if submitted:

        input_df = pd.DataFrame(
            [input_data],
            columns=X.columns
        )

        active_model = st.session_state.get(
            "loaded_model",
            best_model
        )

        predicted_grade = active_model.predict(input_df)[0]

        st.divider()
        st.subheader("🎓 Prediction Result")

        st.metric(
            "Estimated Final Grade",
            f"{predicted_grade:.2f} / 20"
        )

        # 0 Performance Feedback

        st.subheader("📋 Performance Feedback")

        if predicted_grade >= 15:

            st.success(
                "Strong predicted performance! "
                "Continue your learning habits and "
                "maintain consistent academic progress."
            )

            feedback_level = "Strong Performance"

        elif predicted_grade >= 10:

            st.info(
                "The prediction indicates a passing grade. "
                "Continue practising and strengthen "
                "the topics you find challenging."
            )

            feedback_level = "Satisfactory Performance"

        else:

            st.warning(
                "The prediction indicates that additional "
                "academic support may be helpful. "
                "Review challenging topics and seek guidance "
                "from your teachers."
            )

            feedback_level = "Needs Additional Support"

        st.write(
            "**Feedback category:**",
            feedback_level
        )

        st.caption(
            "Feedback is based on a machine-learning estimate, "
            "not an actual examination result."
        )


# ==========================================
# 11. DATASET STATISTICS
# ==========================================

elif page == "Dataset Statistics":

    st.header("📚 Dataset Statistics")

    col1, col2, col3 = st.columns(3)

    col1.metric("Rows", df.shape[0])
    col2.metric("Columns", df.shape[1])
    col3.metric(
        "Missing Values",
        int(df.isnull().sum().sum())
    )

    st.divider()

    st.subheader("Dataset Preview")

    st.dataframe(
        df.head(30),
        use_container_width=True
    )

    st.subheader("Statistical Summary")

    st.dataframe(
        df.describe(),
        use_container_width=True
    )

    st.subheader("Missing Value Analysis")

    missing = df.isnull().sum()

    missing_df = pd.DataFrame({
        "Column": missing.index,
        "Missing Values": missing.values
    })

    st.dataframe(
        missing_df,
        use_container_width=True,
        hide_index=True
    )

# ==========================================
# 13. FOOTER
# ==========================================

st.divider()

st.caption(
    "EduPredict AI | Student Performance Prediction System "
    "| Python | Streamlit | Scikit-learn"
)