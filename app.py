import streamlit as st
import pickle
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder

# Page configuration
st.set_page_config(
    page_title="Salary Prediction System",
    page_icon="💼",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main {
        padding-top: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 5px solid #1f77b4;
    }
    </style>
    """, unsafe_allow_html=True)

# Load model and encoders
@st.cache_resource
def load_model_and_encoders():
    try:
        with open('salary_model.pkl', 'rb') as f:
            model = pickle.load(f)
        with open('encoders.pkl', 'rb') as f:
            encoders = pickle.load(f)
        return model, encoders
    except FileNotFoundError:
        st.error("⚠️ Model not found! Please run train_model.py first.")
        st.stop()

# Load data for statistics
@st.cache_data
def load_data():
    return pd.read_csv('Salary Data.csv')

model, encoders = load_model_and_encoders()
df = load_data()

# Header
st.title("💼 Employee Salary Prediction System")
st.markdown("Predict employee salaries based on their profile")
st.divider()

# Sidebar navigation
page = st.sidebar.radio("Navigation", ["🔮 Make Prediction", "📊 Dataset Analysis"])

if page == "🔮 Make Prediction":
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Employee Profile")
        
        # Input fields
        age = st.number_input(
            "Age",
            min_value=18,
            max_value=70,
            value=30,
            step=1
        )
        
        years_exp = st.number_input(
            "Years of Experience",
            min_value=0,
            max_value=50,
            value=5,
            step=1
        )
        
        gender = st.selectbox(
            "Gender",
            options=encoders['gender'].classes_,
            index=0
        )
        
        education = st.selectbox(
            "Education Level",
            options=encoders['education'].classes_,
            index=0
        )
        
        job_title = st.selectbox(
            "Job Title",
            options=sorted(encoders['job'].classes_),
            index=0
        )
    
    with col2:
        st.subheader("Prediction Result")
        
        # Make prediction
        if st.button("🚀 Predict Salary", use_container_width=True):
            try:
                # Encode inputs
                gender_enc = encoders['gender'].transform([gender])[0]
                edu_enc = encoders['education'].transform([education])[0]
                job_enc = encoders['job'].transform([job_title])[0]
                
                # Create input array
                X_input = np.array([[age, gender_enc, edu_enc, years_exp, job_enc]])
                
                # Make prediction
                predicted_salary = model.predict(X_input)[0]
                
                # Display result
                st.markdown(f"""
                    <div style='background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                                border-radius: 10px; padding: 2rem; color: white; text-align: center;
                                margin-top: 2rem;'>
                        <h2 style='margin: 0; color: white;'>💰 Predicted Salary</h2>
                        <p style='font-size: 2.5rem; margin: 1rem 0; font-weight: bold;'>${predicted_salary:,.0f}</p>
                    </div>
                """, unsafe_allow_html=True)
                
                # Additional insights
                st.info(
                    f"📌 Based on {age} years old, {years_exp} years experience, {education} education, {job_title} position"
                )
                
            except Exception as e:
                st.error(f"Error making prediction: {str(e)}")

elif page == "📊 Dataset Analysis":
    st.subheader("Dataset Overview")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("📊 Total Records", len(df))
    with col2:
        st.metric("💵 Avg Salary", f"${df['Salary'].mean():,.0f}")
    with col3:
        st.metric("📈 Max Salary", f"${df['Salary'].max():,.0f}")
    with col4:
        st.metric("📉 Min Salary", f"${df['Salary'].min():,.0f}")
    
    st.divider()
    
    # Charts
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("### Salary by Experience")
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.scatter(df['Years of Experience'], df['Salary'], alpha=0.6, s=100, color='#667eea')
        ax.set_xlabel("Years of Experience")
        ax.set_ylabel("Salary ($)")
        ax.grid(True, alpha=0.3)
        st.pyplot(fig)
    
    with col2:
        st.write("### Salary by Education Level")
        fig, ax = plt.subplots(figsize=(8, 5))
        edu_salary = df.groupby('Education Level')['Salary'].mean().sort_values()
        colors = ['#667eea', '#764ba2', '#f093fb']
        edu_salary.plot(kind='barh', ax=ax, color=colors)
        ax.set_xlabel("Average Salary ($)")
        ax.grid(True, alpha=0.3, axis='x')
        st.pyplot(fig)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("### Salary Distribution")
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.hist(df['Salary'], bins=15, color='#667eea', edgecolor='black', alpha=0.7)
        ax.set_xlabel("Salary ($)")
        ax.set_ylabel("Frequency")
        ax.grid(True, alpha=0.3, axis='y')
        st.pyplot(fig)
    
    with col2:
        st.write("### Average Salary by Gender")
        fig, ax = plt.subplots(figsize=(8, 5))
        gender_salary = df.groupby('Gender')['Salary'].mean()
        colors_gender = ['#667eea', '#764ba2']
        ax.bar(gender_salary.index, gender_salary.values, color=colors_gender, edgecolor='black', width=0.6)
        ax.set_ylabel("Average Salary ($)")
        ax.grid(True, alpha=0.3, axis='y')
        st.pyplot(fig)
    
    st.divider()
    st.write("### Full Dataset")
    st.dataframe(df, use_container_width=True)

# Footer
st.divider()
st.markdown("""
    <div style='text-align: center; color: #888; padding: 2rem;'>
        <p>Employee Salary Prediction System v1.0</p>
        <p style='font-size: 0.9rem;'>Built with Streamlit, Pandas, Scikit-learn & Matplotlib</p>
    </div>
""", unsafe_allow_html=True)
