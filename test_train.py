from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from train import load_data, train_model


def test_data_shape():
    X, y = load_data()
    assert X.shape == (10000, 5)
    assert len(y) == 10000


def test_no_missing_values():
    X, y = load_data()
    assert X.isnull().sum().sum() == 0
    assert y.isnull().sum() == 0


def test_prediction_length_and_values():
    X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model = train_model(X_train, y_train)
    preds = model.predict(X_test)
    assert len(preds) == len(y_test)
    assert set(preds).issubset({0, 1})


def test_f1_score():
    X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model = train_model(X_train, y_train)
    preds = model.predict(X_test)
    f1 = f1_score(y_test, preds)
    assert f1 >= 0.70, f"F1 score too low: {f1:.4f}"
