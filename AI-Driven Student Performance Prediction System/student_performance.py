import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

print("--- AI Student Performance Predictor ---")

# --- Step 1: Load the Data ---
print("Step 1: Loading the dataset...")
df = pd.read_csv('student_data.csv')
print("Dataset loaded successfully!")

# --- Step 2: Clean the Data ---
print("Step 2: Cleaning the data...")

# Remove duplicate rows
df = df.drop_duplicates()

# Remove empty/null values
df = df.dropna()
print("After removing duplicates and null values, the dataset has", len(df), "rows.")
print(df)
# The original grades are out of 20 (G3). Let's multiply by 5 to make it out of 100.
df['Final_Score'] = df['G3'] * 5

# Change column names so they are easier for us to understand
df['Study_Time'] = df['studytime']
df['Absences'] = df['absences']
df['Failures'] = df['failures']

# Keep only the columns we actually need for the AI
df = df[['Study_Time', 'Absences', 'Failures', 'Final_Score']]
print("Data cleaning is done.")
print(df)

# --- Step 3: Train the AI Model ---
print("\nStep 3: Training the AI model...")

# Separate inputs (X) and output (y)
x = df[['Study_Time', 'Absences', 'Failures']]
y = df['Final_Score']

# Split the data: 80% for training, 20% for testing
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

# Create the Linear Regression model
model = LinearRegression()

# Train it using the training data
model.fit(x_train, y_train)
print("Model training complete.")

# Check the error on the test data
predictions = model.predict(x_test)
error = mean_absolute_error(y_test, predictions)
print("Model Error (Mean Absolute Error):", round(error, 2))

# --- Step 4: Visualize the Model ---
print("\nStep 4: Opening the graph...")
print("-> (Close the pop-up graph window to continue the program!) <-")

plt.figure(figsize=(8, 6))
# Plot the actual scores vs the AI's predictions
plt.scatter(y_test, predictions, color='blue', alpha=0.7, label='Student Predictions')

# Draw a red line that shows where "Perfect" predictions would land
plt.plot([0, 100], [0, 100], color='red', linestyle='--', linewidth=2, label='Perfect Accuracy Line')

# Add labels and a title to make it look professional
plt.title('AI Model Evaluation: Actual vs. Predicted Scores')
plt.xlabel('Actual Final Score')
plt.ylabel('AI Predicted Final Score')
plt.legend()
plt.grid(True)

# This command actually pops up the window
plt.show()

# --- Step 4: Make a Prediction ---
print("\n--- Let's predict a student's score! ---")

# We will create a fake student to test the model
test_study = 3      # High study time
test_absences = 2   # Only 2 absences
test_failures = 0   # 0 past failures

# Put the fake student data into a format the model understands
new_student = pd.DataFrame({
    'Study_Time': [test_study],
    'Absences': [test_absences],
    'Failures': [test_failures]
})

# Predict the score
predicted_score = model.predict(new_student)[0]

# Make sure the score doesn't go above 100 or below 0 (simple if statements)
if predicted_score > 100:
    predicted_score = 100
if predicted_score < 0:
    predicted_score = 0

# Round to 1 decimal place to look neat
predicted_score = round(predicted_score, 1)
print("\n")
print("========================================")
print("        🎓 PREDICTION RESULT 🎓        ")
print("========================================")
print("  Student Profile:")
print("  - Study Time Level :", test_study, "/ 4")
print("  - Total Absences   :", test_absences, "days")
print("  - Past Failures    :", test_failures)
print("----------------------------------------")
print("  PREDICTED EXAM SCORE :", predicted_score, "/ 100")
print("========================================")