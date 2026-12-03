# Titanic Survival Prediction — Modular Machine Learning Pipeline

A reusable Python workflow that predicts Titanic passenger survival. The project separates dataset loading, preprocessing, model tuning, training, and evaluation into independent modules.

## Features
- Downloads the public Titanic CSV at runtime
- Handles missing numerical and categorical values
- One-hot encodes categorical columns and scales numerical columns
- Uses scikit-learn Pipelines to prevent preprocessing leakage into the test set
- Tunes Logistic Regression, Decision Tree, and Random Forest with GridSearchCV
- Reports accuracy, precision, recall, F1-score, and classification reports
- Saves trained models and confusion-matrix plots locally

## Structure
```
data_preprocessing.py
train.py
evaluate.py
modular_machine_learning_pipeline.py
requirements.txt
```

## Run locally
Python 3.9+ recommended.

```bash
git clone https://github.com/umershahid8901-sup/modular-machine-learning-pipeline.git
cd modular-machine-learning-pipeline
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python modular_machine_learning_pipeline.py
```

The public dataset is downloaded from the Data Science Dojo GitHub dataset mirror, so an internet connection is needed. The target is `Survived`.

Models are saved in `models/` and confusion-matrix images in `reports/`; these generated artifacts are excluded from Git. No performance score is claimed in advance—results are calculated when you run the project.

This is an educational binary-classification project, not a production or safety-critical prediction system.

## License
MIT — see [LICENSE](LICENSE).
