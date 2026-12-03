🎓 EduPredict AI – Student Performance Prediction System

EduPredict AI is a machine learning web application that estimates student final academic performance using student-related information.

The application is built using Python, Streamlit and Scikit-learn.

🚀 Features

- Interactive student performance dashboard
- Student dataset analysis and statistics
- Random Forest regression
- Decision Tree regression
- Linear Regression
- Model comparison using MAE and R²
- Automatic best-model selection based on MAE
- Feature importance visualization
- Student grade prediction
- Prediction feedback
- Save and load trained machine learning models

🛠️ Technologies Used

Technology| Purpose
Python| Programming language
Streamlit| Web application
Pandas| Data processing
NumPy| Numerical operations
Matplotlib| Data visualization
Scikit-learn| Machine learning
Joblib| Model saving and loading

📁 Project Structure

EduPredict-AI/
│
├── app.py
├── requirements.txt
├── README.md
│
├── data/
│   └── student-mat.csv
│
└── models/
    └── student_model.pkl

The model file is generated when you save a trained model.

⚙️ Installation and Setup

1. Clone the repository

git clone YOUR_GITHUB_REPOSITORY_URL

2. Open the project folder

cd EduPredict-AI

3. Install dependencies

pip install -r requirements.txt

4. Add the dataset

Place the "student-mat.csv" dataset inside the "data" folder.

5. Run the application

python -m streamlit run app.py

The application will open in your browser.

📊 Machine Learning Algorithms

EduPredict AI compares three regression algorithms:

1. Random Forest Regressor
2. Decision Tree Regressor
3. Linear Regression

The models are evaluated using:

- Mean Absolute Error (MAE)
- R² Score

The model with the lowest test-set MAE is selected automatically.

🎯 Project Objective

The objective is to demonstrate how machine learning can be used to explore student performance data, evaluate predictive models and generate estimated academic outcomes.

⚠️ Disclaimer

Predictions are estimates based on the available dataset. They are not guaranteed examination results and should not be used as the sole basis for academic decisions.

👨‍💻 Developer

Project: EduPredict AI

Domain: Artificial Intelligence and Machine Learning

Language: Python

Application: Streamlit

---

Developed as an educational AI/ML portfolio project.