# Decision-Tree

# Student Dropout Prediction with a Decision Tree

## Overview
This project predicts whether a student is likely to **stay** in or **leave** their studies. A Decision Tree classifier learns from academic, behavioral and background data, and a Flask web app with a React interface shows the prediction live.

The aim is to help spot students who may need support.

## Dataset
The data comes from the Kaggle dataset `vedauv/student-dropout-and-academic-success-12k`. It has 12,000 student records and 23 columns. The target column is `dropout` (`1` = left, `0` = stayed).

## Inputs
The model uses 14 features:

| Group | Features |
|---|---|
| Grades | `high_school_gpa`, `admission_score`, `sem1_gpa`, `sem1_credits_passed_pct`, `sem2_gpa`, `final_gpa` |
| Habits | `attendance_pct`, `study_hours_week`, `part_time_job_hours`, `lms_logins_week`, `stress_index` |
| Background | `first_generation`, `scholarship`, `tuition_debt` |

## Workflow
1. Load the data and check for missing values and duplicates.
2. Encode text columns and study correlation with the target.
3. Drop columns that are not used by the model.
4. Split the data: 80% for training, 20% for testing.
5. Train a `DecisionTreeClassifier`.
6. Evaluate it and save it as `DecisionTree.pkl`.

## Results
Performance on 2,400 test records, with an overall accuracy of 91%:

| Class | Precision | Recall | F1-score | Records |
|---|---|---|---|---|
| Stay (0) | 0.94 | 0.94 | 0.94 | 1,870 |
| Leave (1) | 0.79 | 0.78 | 0.79 | 530 |

The model finds about 78% of the students who left, so it misses roughly 1 in 5.

`final_gpa` is by far the most influential feature, with about 66% of the model's feature importance.

## Web App
- Sliders and switches for all 14 inputs, plus three sample students
- A live STAY or LEAVE result with an animation and a 3D risk orb
- The decision rules behind each prediction
- A chart of feature importance

## Project Structure
| File | Purpose |
|---|---|
| `Decision.ipynb` | Data preparation, training and evaluation |
| `DecisionTree.pkl` | Saved model |
| `app.py` | Web app (backend and interface) |
| `requirements.txt` | Python dependencies |
| `README.md` | Repository readme |

## Run Locally
```bash
git clone https://github.com/ATHARVA9777/Decision-Tree.git
cd Decision-Tree
pip install -r requirements.txt
python app.py
```
Then open `http://localhost:5000`.

The model was saved with scikit-learn 1.10.0, so use that version to load it.

## Deploy on Render
- Build command: `pip install -r requirements.txt`
- Start command: `gunicorn app:app`

## Limitations
- `final_gpa` may only be known late in a course, which limits early warning.
- A single decision tree can overfit and often gives probabilities of 0% or 100%.
- Predictions should support human judgment, not replace it.
