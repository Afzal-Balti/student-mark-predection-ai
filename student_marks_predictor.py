# ============================================================
# Student Marks Predictor
# Predict student marks based on study hours (Linear Regression)
# ============================================================

# --- Section 1: Import libraries ---
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

# --- Section 2: Load the dataset from CSV ---
# Build path to CSV file (works no matter where you run the script from)
script_folder = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(script_folder, "data", "student_data.csv")

df = pd.read_csv(csv_path)
print("Dataset loaded successfully!\n")
print("First few rows of the data:")
print(df.head())
print()

# --- Section 3: Prepare features (X) and target (y) ---
# X = input (study hours), y = output (marks we want to predict)
X = df[["study_hours"]]  # Must be 2D for scikit-learn
y = df["marks"]

# --- Section 4: Split data into training and testing sets ---
# We train on most data and test on a small part to check accuracy
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"Training samples: {len(X_train)}, Testing samples: {len(X_test)}\n")

# --- Section 5: Train the Linear Regression model ---
model = LinearRegression()
model.fit(X_train, y_train)
print("Model trained successfully!\n")

# --- Section 6: Check model accuracy (R² score) ---
# R² is between 0 and 1 — closer to 1.0 means the model fits the data better
y_pred = model.predict(X_test)
accuracy = r2_score(y_test, y_pred)
print(f"Model Accuracy (R² Score): {accuracy:.4f}")
print("(Closer to 1.0 = better fit)\n")

# --- Section 7: Predict marks for new study hours ---
new_hours = pd.DataFrame({"study_hours": [6.5]})
predicted_marks = model.predict(new_hours)[0]
print(f"If a student studies 6.5 hours, predicted marks: {predicted_marks:.2f}")

new_hours_2 = pd.DataFrame({"study_hours": [4.0]})
predicted_marks_2 = model.predict(new_hours_2)[0]
print(f"If a student studies 4.0 hours, predicted marks: {predicted_marks_2:.2f}\n")

# --- Section 8: Plot graph — actual data vs regression line ---
plt.figure(figsize=(8, 5))
plt.scatter(df["study_hours"], df["marks"], color="blue", label="Actual data")

# Draw the regression line across a range of hours
hours_range = np.linspace(df["study_hours"].min(), df["study_hours"].max(), 100)
marks_line = model.predict(hours_range.reshape(-1, 1))
plt.plot(hours_range, marks_line, color="red", label="Regression line")

plt.xlabel("Study Hours")
plt.ylabel("Marks")
plt.title("Student Marks Predictor — Study Hours vs Marks")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
