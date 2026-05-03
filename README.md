# 💼 Employee Salary Prediction System

A simple and elegant machine learning application that predicts employee salaries based on their profile using a Random Forest model.

## Features

✨ **Make Predictions**: Enter employee details to get salary predictions  
📊 **Dataset Analysis**: Visualize salary trends and statistics  
💻 **User-Friendly UI**: Clean and intuitive Streamlit interface  
🎯 **Simple & Fast**: No complex configurations needed  

## Project Structure

```
Employee-Salary-Prediction-System/
├── Salary Data.csv          # Dataset with 20+ employee records
├── train_model.py           # Script to train the ML model
├── app.py                   # Streamlit UI application
├── requirements.txt         # Project dependencies
├── salary_model.pkl         # Trained model (created after running train_model.py)
├── encoders.pkl             # Categorical encoders (created after running train_model.py)
└── README.md               # This file
```

## Installation

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Train the Model

```bash
python train_model.py
```

This will:
- Load the salary dataset
- Prepare and encode the data
- Train a Random Forest regression model
- Save the model and encoders for later use

### 3. Run the Streamlit App

```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`

## How to Use

### 🔮 Make Prediction Tab
1. Fill in the employee details:
   - Age
   - Years of Experience
   - Gender
   - Education Level
   - Job Title
2. Click "🚀 Predict Salary" button
3. View the predicted salary

### 📊 Dataset Analysis Tab
- View overall dataset statistics
- Analyze salary trends by experience level
- Compare salaries across education levels and gender
- View salary distribution
- Browse the full dataset

## Technologies Used

- **Python**: Programming language
- **Pandas**: Data manipulation and analysis
- **NumPy**: Numerical computing
- **Scikit-learn**: Machine learning (Random Forest model)
- **Matplotlib**: Data visualization
- **Streamlit**: Web UI framework

## Model Details

- **Algorithm**: Random Forest Regressor
- **Features**: Age, Gender, Education Level, Years of Experience, Job Title
- **Target**: Salary
- **Train/Test Split**: 80/20
- **Performance**: Achieves good accuracy on the dataset

## Dataset Information

The dataset includes 20+ employee records with the following columns:
- **Age**: Employee age
- **Gender**: Male/Female
- **Education Level**: Bachelor's, Master's, PhD
- **Job Title**: Various job positions
- **Years of Experience**: Work experience in years
- **Salary**: Annual salary (target variable)

## Future Enhancements

- Add more features to the model
- Implement cross-validation
- Add model performance metrics visualization
- Deploy to cloud platforms
- Add historical prediction tracking

## Author

Created as a simple ML learning project

## License

Open source - feel free to use and modify!
