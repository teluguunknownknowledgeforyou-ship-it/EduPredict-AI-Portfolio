from pathlib import Path
import warnings
import csv
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import io
import zipfile
from urllib.request import urlopen

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="EduPredict AI",
    page_icon="🎓",
    layout="wide"
)

st.markdown("""
<style>
.main {
    background-color: #0e1117;
}
h1, h2, h3 {
    color: #38bdf8;
}
[data-testid="stMetric"] {
    background-color: #1e293b;
    padding: 15px;
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# 2. HEADER
# --------------------------------------------------

st.title("🎓 EduPredict AI")
st.markdown(
    "### Student Performance Prediction System"
    " | Machine Learning Dashboard"
)
st.divider()


# --------------------------------------------------
# 3. DATASET LOADING
# --------------------------------------------------


@st.cache_data(show_spinner="Loading student dataset...")
def load_data():

    base_dir = Path(__file__).resolve().parent

    possible_paths = [
        base_dir / "data" / "student-mat.csv",
        base_dir / "student-mat.csv"
    ]

    dataset_path = next(
        (p for p in possible_paths if p.is_file()),
        None
    )

    if dataset_path is None:
        raise FileNotFoundError(
            "student-mat.csv not found. Check your data folder."
        )

    required_columns = {
        "G1", "G2", "G3",
        "studytime", "failures", "absences",
        "schoolsup", "famsup", "higher",
        "internet", "activities"
    }

    df = None

    # Read the original UCI CSV safely
    for encoding in ["utf-8-sig", "latin1"]:

        try:
            temp = pd.read_csv(
                dataset_path,
                sep=";",
                encoding=encoding,
                engine="python",
                on_bad_lines="skip"
            )

            temp.columns = (
                temp.columns.astype(str).str.strip()
            )

            if required_columns.issubset(temp.columns):
                df = temp
                break

        except (ValueError, UnicodeError, pd.errors.ParserError):
            continue

    if df is None:
        raise ValueError(
            "Invalid student-mat.csv. "
            "Upload the original UCI Mathematics dataset."
        )

    for column in required_columns:
        if column in ["G1", "G2", "G3", "studytime",
                      "failures", "absences"]:
            df[column] = pd.to_numeric(
                df[column], errors="coerce"
            )

    df = df.dropna(subset=["G1", "G2", "G3"])

    if len(df) < 300:
        raise ValueError(
            f"Only {len(df)} valid records found. "
            "Please check your original CSV file."
        )

    return df
try:
    df = load_data()

except Exception as error:
    st.error("Dataset loading failed.")
    st.exception(error)
    st.stop()

# --------------------------------------------------
# 4. FEATURES AND TARGET
# --------------------------------------------------

NUMERIC_FEATURES = [
    "studytime",
    "failures",
    "absences",
    "G1",
    "G2"
]

CATEGORICAL_FEATURES = [
    "schoolsup",
    "famsup",
    "higher",
    "internet",
    "activities"
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "G3"
# Load dataset
df = load_data()

# Check dataset
if df is None or df.empty:
    st.error("Dataset is empty or could not be loaded.")
    st.stop()
X = df[FEATURES].copy()
y = df[TARGET].copy()


# --------------------------------------------------
# 5. MACHINE LEARNING MODEL
# --------------------------------------------------

@st.cache_resource
def train_model(data):

    X_data = data[FEATURES].copy()
    y_data = data[TARGET].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X_data,
        y_data,
        test_size=0.20,
        random_state=42
    )

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, NUMERIC_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES)
    ])

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", RandomForestRegressor(
            n_estimators=150,
            max_depth=10,
            random_state=42,
            n_jobs=-1
        ))
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    mse = mean_squared_error(y_test, predictions)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, predictions)

    return (
        model,
        X_test,
        y_test,
        predictions,
        mae,
        mse,
        rmse,
        r2
    )


(
    model,
    X_test,
    y_test,
    predictions,
    mae,
    mse,
    rmse,
    r2
) = train_model(df)


# --------------------------------------------------
# 6. SIDEBAR NAVIGATION
# --------------------------------------------------

st.sidebar.title("🎓 EduPredict AI")
st.sidebar.caption("Student Performance Analytics")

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
st.sidebar.success("Machine Learning Model Ready")
st.sidebar.write("Dataset: Student Mathematics")
st.sidebar.write(f"Students: {len(df)}")


# --------------------------------------------------
# 7. DASHBOARD
# --------------------------------------------------

if page == "Dashboard":

    st.header("📊 Dashboard Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Students", len(df))
    col2.metric("Total Features", len(FEATURES))
    col3.metric("Mean Final Grade", round(df["G3"].mean(), 2))
    col4.metric("Model Accuracy (R²)", f"{r2:.2%}")

    st.divider()

    left, right = st.columns(2)

    with left:
        st.subheader("Final Grade Distribution")

        fig, ax = plt.subplots(figsize=(8, 4))

        ax.hist(
            df["G3"],
            bins=11,
            edgecolor="black"
        )

        ax.set_xlabel("Final Grade")
        ax.set_ylabel("Number of Students")
        ax.set_title("Student Grade Distribution")

        st.pyplot(fig)
        plt.close(fig)

    with right:
        st.subheader("Average Grade Analysis")

        grade_data = pd.DataFrame({
            "Exam": ["G1", "G2", "G3"],
            "Average Grade": [
                df["G1"].mean(),
                df["G2"].mean(),
                df["G3"].mean()
            ]
        })

        st.bar_chart(
            grade_data.set_index("Exam")
        )

    st.divider()

    st.subheader("Dataset Preview")
    st.dataframe(df.head(10), use_container_width=True)


# --------------------------------------------------
# 8. MODEL PERFORMANCE
# --------------------------------------------------

elif page == "Model Performance":

    st.header("📈 Model Performance")

    st.write(
        "Performance evaluation of the Random Forest "
        "Regression model."
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("MAE", round(mae, 3))
    col2.metric("MSE", round(mse, 3))
    col3.metric("RMSE", round(rmse, 3))
    col4.metric("R² Score", f"{r2:.2%}")

    st.divider()

    st.subheader("Actual vs Predicted Grades")

    comparison = pd.DataFrame({
        "Actual Grade": np.asarray(y_test),
        "Predicted Grade": predictions
    })

    st.dataframe(
        comparison.reset_index(drop=True),
        use_container_width=True
    )

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.scatter(
        y_test,
        predictions,
        alpha=0.7
    )

    ax.plot([0, 20], [0, 20], linestyle="--")

    ax.set_xlabel("Actual Grades")
    ax.set_ylabel("Predicted Grades")
    ax.set_title("Actual vs Predicted Performance")

    st.pyplot(fig)
    plt.close(fig)


# --------------------------------------------------
# 9. FEATURE IMPORTANCE
# --------------------------------------------------

elif page == "Feature Importance":

    st.header("🎯 Feature Importance")

    st.write(
        "This chart displays how much each encoded "
        "input feature contributes to the Random Forest model."
    )

    regressor = model.named_steps["regressor"]

    feature_names = (
        model.named_steps["preprocessor"]
        .get_feature_names_out()
    )

    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": regressor.feature_importances_
    })

    importance_df["Feature"] = (
        importance_df["Feature"]
        .str.replace("numeric__", "", regex=False)
        .str.replace("categorical__", "", regex=False)
    )

    importance_df = importance_df.sort_values(
        "Importance",
        ascending=False
    )

    st.dataframe(
        importance_df,
        use_container_width=True
    )

    fig, ax = plt.subplots(figsize=(9, 6))

    top_features = importance_df.head(15).sort_values(
        "Importance"
    )

    ax.barh(
        top_features["Feature"],
        top_features["Importance"]
    )

    ax.set_xlabel("Importance Score")
    ax.set_title("Top 15 Important Features")

    st.pyplot(fig)
    plt.close(fig)


# --------------------------------------------------
# 10. STUDENT PREDICTION
# --------------------------------------------------

elif page == "Student Prediction":

    st.header("🔮 Student Performance Prediction")

    st.write(
        "Enter student academic and support details "
        "to estimate the final mathematics grade."
    )

    with st.form("prediction_form"):

        col1, col2 = st.columns(2)

        with col1:

            studytime = st.selectbox(
                "Weekly Study Time",
                [1, 2, 3, 4],
                format_func=lambda x: {
                    1: "Less than 2 hours",
                    2: "2 to 5 hours",
                    3: "5 to 10 hours",
                    4: "More than 10 hours"
                }[x]
            )

            failures = st.number_input(
                "Past Class Failures",
                min_value=0,
                max_value=4,
                value=0
            )

            absences = st.number_input(
                "School Absences",
                min_value=0,
                max_value=100,
                value=0
            )

            G1 = st.slider(
                "First Period Grade (G1)",
                0, 20, 10
            )

        with col2:

            G2 = st.slider(
                "Second Period Grade (G2)",
                0, 20, 10
            )

            schoolsup = st.selectbox(
                "Extra Educational Support",
                ["yes", "no"]
            )

            famsup = st.selectbox(
                "Family Educational Support",
                ["yes", "no"]
            )

            higher = st.selectbox(
                "Wants Higher Education",
                ["yes", "no"]
            )

            internet = st.selectbox(
                "Internet Access",
                ["yes", "no"]
            )

            activities = st.selectbox(
                "Extra-curricular Activities",
                ["yes", "no"]
            )

        submitted = st.form_submit_button(
            "Predict Student Performance",
            use_container_width=True
        )

    if submitted:

        input_data = pd.DataFrame([{
            "studytime": studytime,
            "failures": failures,
            "absences": absences,
            "G1": G1,
            "G2": G2,
            "schoolsup": schoolsup,
            "famsup": famsup,
            "higher": higher,
            "internet": internet,
            "activities": activities
        }])

        predicted_grade = float(
            model.predict(input_data)[0]
        )

        predicted_grade = float(
            np.clip(predicted_grade, 0, 20)
        )

        st.divider()

        st.subheader("Prediction Result")

        st.metric(
            "Estimated Final Grade",
            f"{predicted_grade:.2f} / 20"
        )

        st.progress(
            min(max(predicted_grade / 20, 0.0), 1.0)
        )

        st.info(
            "This is a machine-learning estimate, not "
            "a guaranteed examination result."
        )


# --------------------------------------------------
# 11. DATASET STATISTICS
# --------------------------------------------------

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

    st.subheader("Statistical Summary")

    st.dataframe(
        df.describe(include="all").transpose(),
        use_container_width=True
    )

    st.divider()

    st.subheader("Missing Values by Column")

    missing = df.isnull().sum()

    missing_df = pd.DataFrame({
        "Column": missing.index,
        "Missing Values": missing.values
    })

    st.dataframe(
        missing_df,
        use_container_width=True
    )

    st.divider()

    st.subheader("Complete Dataset")

    st.dataframe(
        df,
        use_container_width=True
    )

    csv_data = df.to_csv(index=False).encode("utf-8")

    st.download_button(
        "Download Dataset CSV",
        data=csv_data,
        file_name="edupredict_student_data.csv",
        mime="text/csv"
    )


# --------------------------------------------------
# 12. FOOTER
# --------------------------------------------------

st.divider()

st.markdown(
    """
    <div style="text-align:center;">
        <h4>🎓 EduPredict AI</h4>
        <p>Student Performance Prediction System</p>
        <p>Powered by Python, Streamlit and Machine Learning</p>
    </div>
    """,
    unsafe_allow_html=True
)