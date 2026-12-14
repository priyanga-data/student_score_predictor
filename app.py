
import streamlit as st
import pandas as pd
import joblib

# -----------------------------------
# 1. PAGE CONFIGURATION
# -----------------------------------

st.set_page_config(
    page_title="Student Score Predictor",
    page_icon="🎓",
    layout="wide"
)

# -----------------------------------
# 2. LOAD MODEL AND DATASET
# -----------------------------------

model_data = joblib.load("student_score_model.pkl")

model = model_data["model"]
features = model_data["features"]

df = pd.read_csv("student-mat.csv", sep=";")

# -----------------------------------
# 3. CUSTOM CSS DESIGN
# -----------------------------------

st.markdown("""
<style>

.stApp {
    background-color: #f4f7fb;
}

.main-title {
    color: #17365d;
    font-size: 38px;
    font-weight: 750;
    text-align: center;
    margin-bottom: 5px;
}

.subtitle {
    color: #64748b;
    font-size: 16px;
    text-align: center;
    margin-bottom: 30px;
}

.section-title {
    color: #17365d;
    font-size: 23px;
    font-weight: 700;
    border-bottom: 2px solid #dbe4f0;
    padding-bottom: 10px;
    margin-top: 25px;
    margin-bottom: 20px;
}

.field-label {
    color: #243b53;
    font-size: 15px;
    font-weight: 650;
    margin-bottom: 5px;
}

div[data-testid="stSelectbox"] label,
div[data-testid="stNumberInput"] label {
    color: #243b53 !important;
}

div[data-testid="stSelectbox"] label p,
div[data-testid="stNumberInput"] label p {
    color: #243b53 !important;
    font-weight: 650 !important;
}

div.stButton > button {
    background-color: #173f70;
    color: white;
    border-radius: 8px;
    border: none;
    padding: 12px 25px;
    font-size: 17px;
    font-weight: 650;
    width: 100%;
}

div.stButton > button:hover {
    background-color: #245b91;
    color: white;
}

.result-card {
    background: linear-gradient(120deg, #173f70, #2675ad);
    padding: 30px;
    border-radius: 15px;
    text-align: center;
    color: white;
    margin-top: 20px;
}

.result-label {
    font-size: 18px;
    margin-bottom: 10px;
}

.result-value {
    font-size: 42px;
    font-weight: 750;
}

.footer {
    text-align: center;
    color: #8492a6;
    font-size: 13px;
    margin-top: 45px;
}

</style>
""", unsafe_allow_html=True)

# -----------------------------------
# 4. SIDEBAR
# -----------------------------------

with st.sidebar:

    st.markdown("## 🎓 Student Predictor")

    st.divider()

    st.markdown("### About the Project")

    st.write(
        "A machine learning application that predicts "
        "students' final Mathematics grades using "
        "academic and personal information."
    )

    st.divider()

    st.markdown("### Model Information")

    st.write("**Algorithm**")
    st.write("Random Forest Regressor")

    st.write("**Dataset**")
    st.write("Student Performance Dataset")

    st.write("**Target Variable**")
    st.write("Final Grade (G3)")

    st.divider()

    st.caption("Built using Python, Scikit-learn and Streamlit")

# -----------------------------------
# 5. APPLICATION HEADING
# -----------------------------------

st.markdown(
    '<div class="main-title">🎓 Student Score Predictor</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Predict a student’s final Mathematics grade using academic '
    'and personal information.'
    '</div>',
    unsafe_allow_html=True
)

st.info(
    "Please enter the student's details below. "
    "The model will estimate the final Mathematics grade "
    "on a scale of 0 to 20."
)

# -----------------------------------
# 6. INPUT DATA
# -----------------------------------

input_data = {}

input_columns = df.drop(
    columns=["G1", "G2", "G3"]
).columns

# Friendly field names
field_names = {
    "school": "School",
    "sex": "Gender",
    "age": "Age",
    "address": "Home Address Type",
    "famsize": "Family Size",
    "Pstatus": "Parents' Cohabitation Status",
    "Medu": "Mother's Education Level",
    "Fedu": "Father's Education Level",
    "Mjob": "Mother's Occupation",
    "Fjob": "Father's Occupation",
    "reason": "Reason for Choosing School",
    "guardian": "Student's Guardian",
    "traveltime": "Travel Time to School",
    "studytime": "Weekly Study Time",
    "failures": "Number of Past Class Failures",
    "schoolsup": "Extra Educational Support",
    "famsup": "Family Educational Support",
    "paid": "Extra Paid Classes",
    "activities": "Extracurricular Activities",
    "nursery": "Attended Nursery School",
    "higher": "Wants Higher Education",
    "internet": "Internet Access at Home",
    "romantic": "In a Romantic Relationship",
    "famrel": "Family Relationship Quality",
    "freetime": "Free Time After School",
    "goout": "Going Out with Friends",
    "Dalc": "Workday Alcohol Consumption",
    "Walc": "Weekend Alcohol Consumption",
    "health": "Current Health Status",
    "absences": "Number of School Absences"
}

field_help = {
    "Medu": "0 = None, 1 = Primary, 2 = 5th–9th grade, 3 = Secondary, 4 = Higher education.",
    "Fedu": "0 = None, 1 = Primary, 2 = 5th–9th grade, 3 = Secondary, 4 = Higher education.",
    "traveltime": "1 = Less than 15 min, 2 = 15–30 min, 3 = 30 min–1 hour, 4 = More than 1 hour.",
    "studytime": "1 = Less than 2 hours, 2 = 2–5 hours, 3 = 5–10 hours, 4 = More than 10 hours per week.",
    "failures": "Number of past class failures. 4 represents four or more.",
    "famrel": "Family relationship quality: 1 = Very bad, 5 = Excellent.",
    "freetime": "Free time after school: 1 = Very low, 5 = Very high.",
    "goout": "Going out with friends: 1 = Very low, 5 = Very high.",
    "Dalc": "Workday alcohol consumption: 1 = Very low, 5 = Very high.",
    "Walc": "Weekend alcohol consumption: 1 = Very low, 5 = Very high.",
    "health": "Current health status: 1 = Very bad, 5 = Very good.",
    "absences": "Number of school absences."
}

# -----------------------------------
# 7. PERSONAL INFORMATION
# -----------------------------------

st.markdown(
    '<div class="section-title">👤 Personal Information</div>',
    unsafe_allow_html=True
)

personal_fields = [
    "school", "sex", "age", "address", "famsize", "Pstatus"
]

col1, col2 = st.columns(2)

for i, column in enumerate(personal_fields):

    current_col = col1 if i % 2 == 0 else col2

    with current_col:

        label = field_names[column]

        if not pd.api.types.is_numeric_dtype(df[column]):

            input_data[column] = st.selectbox(
                label,
                sorted(df[column].dropna().unique()),
                key=column
            )

        else:

            input_data[column] = st.number_input(
                label,
                min_value=int(df[column].min()),
                max_value=int(df[column].max()),
                value=int(df[column].median()),
                step=1,
                help=field_help.get(column),
                key=column
            )

# -----------------------------------
# 8. FAMILY AND EDUCATION
# -----------------------------------

st.markdown(
    '<div class="section-title">👨‍👩‍👧 Family & Education</div>',
    unsafe_allow_html=True
)

family_fields = [
    "Medu", "Fedu", "Mjob", "Fjob",
    "reason", "guardian", "schoolsup",
    "famsup", "paid", "higher"
]

col1, col2 = st.columns(2)

for i, column in enumerate(family_fields):

    current_col = col1 if i % 2 == 0 else col2

    with current_col:

        label = field_names[column]

        if not pd.api.types.is_numeric_dtype(df[column]):

            input_data[column] = st.selectbox(
                label,
                sorted(df[column].dropna().unique()),
                key=column
            )

        else:

            input_data[column] = st.number_input(
                label,
                min_value=int(df[column].min()),
                max_value=int(df[column].max()),
                value=int(df[column].median()),
                step=1,
                help=field_help.get(column),
                key=column
            )

# -----------------------------------
# 9. STUDY AND LIFESTYLE INFORMATION
# -----------------------------------

st.markdown(
    '<div class="section-title">📚 Study & Lifestyle</div>',
    unsafe_allow_html=True
)

lifestyle_fields = [
    "traveltime", "studytime", "failures",
    "activities", "nursery", "internet",
    "romantic", "famrel", "freetime",
    "goout", "Dalc", "Walc", "health", "absences"
]

col1, col2 = st.columns(2)

for i, column in enumerate(lifestyle_fields):

    current_col = col1 if i % 2 == 0 else col2

    with current_col:

        label = field_names[column]

        if not pd.api.types.is_numeric_dtype(df[column]):

            input_data[column] = st.selectbox(
                label,
                sorted(df[column].dropna().unique()),
                key=column
            )

        else:

            input_data[column] = st.number_input(
                label,
                min_value=int(df[column].min()),
                max_value=int(df[column].max()),
                value=int(df[column].median()),
                step=1,
                help=field_help.get(column),
                key=column
            )

# -----------------------------------
# 10. PREDICTION
# -----------------------------------

st.divider()

st.markdown(
    '<div class="section-title">📊 Predict Student Performance</div>',
    unsafe_allow_html=True
)

if st.button("🎯 Predict Final Grade"):

    # Convert input into DataFrame
    input_df = pd.DataFrame([input_data])

    # Preserve categorical options
    categorical_columns = df.drop(
        columns=["G1", "G2", "G3"]
    ).select_dtypes(include="object").columns

    for column in categorical_columns:

        input_df[column] = pd.Categorical(
            input_df[column],
            categories=sorted(df[column].dropna().unique())
        )

    # One-Hot Encoding
    input_encoded = pd.get_dummies(
        input_df,
        drop_first=True,
        dtype=int
    )

    # Match training features
    input_encoded = input_encoded.reindex(
        columns=features,
        fill_value=0
    )

    # Predict
    prediction = model.predict(input_encoded)

    predicted_grade = max(
        0,
        min(20, float(prediction[0]))
    )

    predicted_grade = round(predicted_grade, 2)

    st.success("Prediction completed successfully!")

    st.markdown(
        f"""
        <div class="result-card">
            <div class="result-label">
                Predicted Final Mathematics Grade
            </div>
            <div class="result-value">
                {predicted_grade} / 20
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.write("Grade Progress")

    st.progress(predicted_grade / 20)


# Student Guidance Section
st.markdown("---")

st.subheader("📘 Understanding Your Prediction")

col1, col2 = st.columns(2)

with col1:
    st.info(
        "**Grade Scale**\n\n"
        "The Mathematics grade ranges from 0 to 20."
    )

with col2:
    st.info(
        "**Prediction Model**\n\n"
        "This application uses a Random Forest Regressor."
    )

st.warning(
    "Note: The predicted grade is an estimate based on the "
    "information provided. It is not a guaranteed examination result."
)

# -----------------------------------
# 11. FOOTER
# -----------------------------------

st.markdown(
    '<div class="footer">'
    'Student Score Predictor | Python | Scikit-learn | Streamlit'
    '</div>',
    unsafe_allow_html=True
)
