import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
import pickle
import os

# Load dataset
df = pd.read_csv('Salary Data.csv')

# Remove missing values
df = df.dropna()
print(f"Dataset loaded: {len(df)} records")

# Create encoders for categorical columns
le_gender = LabelEncoder()
le_education = LabelEncoder()
le_job = LabelEncoder()

# Encode categorical features
df['Gender_encoded'] = le_gender.fit_transform(df['Gender'])
df['Education_encoded'] = le_education.fit_transform(df['Education Level'])
df['JobTitle_encoded'] = le_job.fit_transform(df['Job Title'])

# Prepare features and target
X = df[['Age', 'Gender_encoded', 'Education_encoded', 'Years of Experience', 'JobTitle_encoded']]
y = df['Salary']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train Random Forest model
model = RandomForestRegressor(n_estimators=100, random_state=42, max_depth=10)
model.fit(X_train, y_train)

# Calculate R² score
train_score = model.score(X_train, y_train)
test_score = model.score(X_test, y_test)

print(f"Model Training Completed!")
print(f"Train R² Score: {train_score:.4f}")
print(f"Test R² Score: {test_score:.4f}")

# Save model and encoders
with open('salary_model.pkl', 'wb') as f:
    pickle.dump(model, f)

with open('encoders.pkl', 'wb') as f:
    pickle.dump({'gender': le_gender, 'education': le_education, 'job': le_job}, f)

print("Model and encoders saved successfully!")
