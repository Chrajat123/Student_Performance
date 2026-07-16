## 🎓 AI-Driven Student Performance Prediction System

A comprehensive machine learning pipeline and interactive web dashboard for predicting academic outcomes.

## 🏆 Machine Learning for Academic Analytics
Developed as a comprehensive data science project demonstrating both backend model training and frontend data visualization.

## 📖 Overview

This project utilizes Machine Learning to predict a student's final exam score based on their historical academic data. The system evaluates three core input features to generate accurate predictions:

### ⏰ Study Time Level (Scale of 1-4)

### 🏫 Total Absences (In days)

### ❌ Past Class Failures (Count)

This repository features two ways to interact with the project: a clean, robust Python Terminal Application showcasing the data cleaning and training pipeline, and a highly interactive Web Dashboard for visualizing the data and running live prediction simulations.

## 🔄 System Workflow & Flowchart

### 1. Data Cleaning & Processing

The system loads student_data.csv, removes duplicate and missing records, and converts the 20-point target grade (G3) into a standard 100-point percentage (Final_Score). It then isolates the three key features: Study Time, Absences, and Failures.

<img width="534" height="638" alt="Data Clean Output" src="https://github.com/user-attachments/assets/29e1f8f7-ce62-4eb8-8882-beb10974ca2e" />


### 2. AI Model Training

The cleaned data is split into a Training set (80%) and a Testing set (20%). The system uses the training data to teach a Linear Regression algorithm the mathematical patterns between a student's habits and their grades.

<img width="371" height="409" alt="Module Evaluation Output" src="https://github.com/user-attachments/assets/a5bd661e-4548-4cbe-91a6-eb1e156caec4" />



### 3. Evaluation & Live Prediction

The model tests its accuracy on the 20% holdout data by calculating the Mean Absolute Error (MAE). Finally, it runs a live demonstration by predicting the final score of a hypothetical student based on custom inputs.

<img width="329" height="177" alt="Live Prediction Result" src="https://github.com/user-attachments/assets/4efdff2e-d521-4e7f-853e-ddb87df10f10" />


## 📊 Pipeline Visualized
```
graph TD
    A[Raw Data: student_data.csv] --> B[Data Cleaning & Processing]
    B -->|Remove Duplicates & Nulls| C[Feature Selection]
    C -->|Study Time, Absences, Failures| D{Split Dataset}
    D -->|80% Data| E[Training Set]
    D -->|20% Data| F[Testing Set]
    E --> G[Train AI Model<br>Linear Regression]
    G --> H[Model Evaluation<br>Mean Absolute Error]
    F --> H
    H --> I((Live Prediction Engine))
```
## 🗂️ Project Structure
```
📦 Student_Performance_Project
 ┣ 📜 student_performance.py   # Python terminal app (Data pipeline & ML training)
 ┣ 📜 student_data.csv         # The raw dataset used for training the models
 ┣ 📜 requirements.txt         # Required Python dependencies
```

## 🚀 How to Run

Running the Python ML Pipeline

### 1. Prerequisites: Ensure Python 3.x is installed on your system.

### 2. Install Required Libraries: Open your command prompt or terminal and run:

pip install pandas scikit-learn matplotlib


(Or use pip install -r requirements.txt if available)

### 3. Execute the Application:

student_performance.py


** This will output the data cleaning steps, model training results, and a live prediction directly to your terminal. **
