from typing import List, Dict, Any, Tuple
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.preprocessing import FunctionTransformer

def to_dense():
    return FunctionTransformer(lambda X: X.toarray() if hasattr(X, "toarray") else X)

def model_spaces(preprocessor) -> List[Tuple[str, Pipeline, Dict[str, List[Any]]]]:
    spaces = []

    logit = Pipeline([("preprocess", preprocessor),
                      ("to_dense", to_dense()),
                      ("model", LogisticRegression(max_iter=200))])
    logit_grid = {
        "model__C": [0.1, 1.0, 10.0],
        "model__penalty": ["l2"],
        "model__solver": ["lbfgs", "liblinear"],
    }
    spaces.append(("logreg", logit, logit_grid))

    dt = Pipeline([("preprocess", preprocessor),
                   ("model", DecisionTreeClassifier(random_state=0))])
    dt_grid = {
        "model__max_depth": [None, 5, 10, 20],
        "model__min_samples_split": [2, 10, 50],
    }
    spaces.append(("dtree", dt, dt_grid))

    rf = Pipeline([("preprocess", preprocessor),
                   ("model", RandomForestClassifier(random_state=0, n_jobs=-1))])
    rf_grid = {
        "model__n_estimators": [100, 300],
        "model__max_depth": [None, 10, 20],
        "model__min_samples_split": [2, 10],
    }
    spaces.append(("rf", rf, rf_grid))

    knn = Pipeline([("preprocess", preprocessor),
                    ("to_dense", to_dense()),
                    ("model", KNeighborsClassifier())])
    knn_grid = {
        "model__n_neighbors": [5, 15, 25],
        "model__weights": ["uniform", "distance"],
    }
    spaces.append(("knn", knn, knn_grid))

    svm = Pipeline([("preprocess", preprocessor),
                    ("to_dense", to_dense()),
                    ("model", SVC(probability=True))])
    svm_grid = [
        {"model__kernel": ["linear"], "model__C": [0.5, 1.0, 2.0]},
        {"model__kernel": ["rbf"], "model__C": [0.5, 1.0, 2.0], "model__gamma": ["scale", "auto"]},
    ]
    spaces.append(("svm", svm, svm_grid))

    nb = Pipeline([("preprocess", preprocessor),
                   ("to_dense", to_dense()),
                   ("model", GaussianNB())])
    nb_grid = {}
    spaces.append(("gnb", nb, nb_grid))

    return spaces
