# Diabetes Prediction System

This project builds a machine learning system and website to predict the likelihood of diabetes using patient health data.

It includes:
- Data preprocessing (missing value handling, scaling, encoding)
- Feature selection with `SelectKBest`
- Three classification algorithms:
  - Logistic Regression
  - Decision Tree
  - Random Forest
- Web interface to input patient parameters and get prediction
- Evaluation metrics:
  - Accuracy
  - Precision
  - Recall

## Setup

```bash
pip install -r requirements.txt
```

## Run

### 1) Generate dataset file
```bash
python create_dataset.py
```

This creates `data/diabetes_dataset.csv` with these parameters:
- Pregnancies
- Glucose (sugar)
- BloodPressure
- SkinThickness
- Insulin
- BMI
- DiabetesPedigreeFunction
- Age
- Cholesterol
- HbA1c
- Outcome

### 2) Train model and save best pipeline
```bash
python train.py
```

This saves model at `models/diabetes_model.joblib`.

### 3) Run website
```bash
python app.py
```

Then open: [http://127.0.0.1:5000](http://127.0.0.1:5000)

## Use your own CSV

If you already have your dataset, run:
```bash
python train.py --data path/to/your/diabetes.csv
```
