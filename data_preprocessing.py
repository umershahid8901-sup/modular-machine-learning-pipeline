"""Dataset loading and leakage-safe preprocessing for Titanic survival prediction."""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_URL = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
DROP_COLUMNS = ["Name", "Ticket", "Cabin"]


def load_dataset(source=DATA_URL):
    frame = pd.read_csv(source)
    if "Survived" not in frame.columns:
        raise ValueError("Dataset must contain a 'Survived' target column.")
    return frame


def split_features_target(frame):
    frame = frame.drop(columns=[c for c in DROP_COLUMNS if c in frame.columns])
    if frame["Survived"].isna().any():
        raise ValueError("Target column contains missing values.")
    return frame.drop(columns=["Survived"]), frame["Survived"]


def build_preprocessor(X):
    numeric = X.select_dtypes(include=["number"]).columns.tolist()
    categorical = X.select_dtypes(exclude=["number"]).columns.tolist()
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("numeric", numeric_pipeline, numeric),
        ("categorical", categorical_pipeline, categorical),
    ])


def prepare_data(source=DATA_URL, test_size=0.2, random_state=42):
    X, y = split_features_target(load_dataset(source))
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    return X_train, X_test, y_train, y_test, build_preprocessor(X_train)
