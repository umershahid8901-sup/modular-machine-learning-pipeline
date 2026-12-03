"""Train, tune, evaluate, and save multiple Titanic classifiers."""
from pathlib import Path
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from data_preprocessing import prepare_data
from evaluate import evaluate_model

MODEL_DIR = Path("models")


def model_searches(preprocessor):
    specs = {
        "logistic_regression": (
            LogisticRegression(max_iter=1000),
            {"classifier__C": [0.1, 1.0, 10.0]},
        ),
        "decision_tree": (
            DecisionTreeClassifier(random_state=42),
            {"classifier__max_depth": [3, 5, 10, None]},
        ),
        "random_forest": (
            RandomForestClassifier(random_state=42),
            {"classifier__n_estimators": [100, 200],
             "classifier__max_depth": [5, 10, None]},
        ),
    }
    return {
        name: (Pipeline([("preprocessor", preprocessor), ("classifier", estimator)]), grid)
        for name, (estimator, grid) in specs.items()
    }


def train_and_evaluate(source=None):
    X_train, X_test, y_train, y_test, preprocessor = prepare_data(source=source or
        "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv")
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    results = {}
    for name, (pipeline, grid_params) in model_searches(preprocessor).items():
        print(f"\nTuning {name.replace('_', ' ').title()}...")
        search = GridSearchCV(pipeline, grid_params, cv=5, scoring="accuracy",
                              n_jobs=-1, refit=True)
        search.fit(X_train, y_train)
        print("Best parameters:", search.best_params_)
        print(f"Best cross-validation accuracy: {search.best_score_:.4f}")
        results[name] = evaluate_model(search.best_estimator_, X_test, y_test, name)
        joblib.dump(search.best_estimator_, MODEL_DIR / f"{name}.joblib")
    return results


if __name__ == "__main__":
    train_and_evaluate()
