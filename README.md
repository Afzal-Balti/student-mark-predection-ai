# Student Marks Predictor

A simple beginner-friendly Machine Learning project in Python. It predicts student marks based on study hours using **Linear Regression**.

---

## 1. Folder Structure

```
Student-Mark-Predection-ai/
├── student_marks_predictor.py   # Main Python script (run this)
├── requirements.txt             # Required libraries
├── data/
│   └── student_data.csv         # Sample dataset
└── README.md                    # This file
```

---

## 2. Dataset CSV

**File:** `data/student_data.csv`

| Column       | Description                          |
|--------------|--------------------------------------|
| study_hours  | How many hours the student studied   |
| marks        | Marks the student scored             |

The dataset has 11 rows. More study hours generally lead to higher marks.

---

## 3. Python Code

All logic is in one file: **`student_marks_predictor.py`**

It will:
1. Load the CSV with Pandas
2. Split data into training and testing sets
3. Train a Linear Regression model
4. Show model accuracy (R² score)
5. Predict marks for new study hours
6. Show a graph with data points and the regression line

---

## 4. Installation Commands (Step-by-Step)

### Step 1: Open terminal in the project folder

```bash
cd m:\Student-Mark-Predection-ai
```

### Step 2: Create a virtual environment (recommended)

```bash
python -m venv venv
```

### Step 3: Activate the virtual environment

**Windows:**
```bash
venv\Scripts\activate
```

**macOS / Linux:**
```bash
source venv/bin/activate
```

### Step 4: Install required packages

```bash
pip install -r requirements.txt
```

---

## 5. Run Command

Make sure the virtual environment is activated, then run:

```bash
python student_marks_predictor.py
```

---

## 6. Expected Output

You should see something like this in the terminal:

```
Dataset loaded successfully!

First few rows of the data:
   study_hours  marks
0          1.0     10
1          2.0     20
2          2.5     22
3          3.0     28
4          4.0     38

Training samples: 8, Testing samples: 3

Model trained successfully!

Model Accuracy (R² Score): 0.9xxx
(Closer to 1.0 = better fit)

If a student studies 6.5 hours, predicted marks: 64.xx
If a student studies 4.0 hours, predicted marks: 38.xx
```

A **matplotlib window** will open showing:
- Blue dots = actual student data
- Red line = the model’s prediction line

---

## 7. Simple Explanation

| Term | Meaning |
|------|---------|
| **Study hours** | Input — how long the student studied |
| **Marks** | Output — score we want to predict |
| **Linear Regression** | Finds a straight line: `marks ≈ m × study_hours + b` |
| **Training** | The model learns from existing data |
| **R² score** | How well the line fits (0 to 1; higher is better) |
| **Prediction** | Guess marks for hours the model has not seen yet |
| **Plot** | Visual check — points should sit near the red line |

---

## Libraries Used

- **Pandas** — load and view CSV data
- **NumPy** — numbers and arrays for predictions
- **Matplotlib** — draw the graph
- **Scikit-learn** — Linear Regression and accuracy metrics

---

## Troubleshooting

- **`python` not found** — Try `py student_marks_predictor.py` on Windows.
- **Module not found** — Run `pip install -r requirements.txt` again with venv activated.
- **Graph does not show** — Install matplotlib: `pip install matplotlib`

---

Happy learning!
