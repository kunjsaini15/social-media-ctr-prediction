import argparse, json, os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from joblib import dump

from preprocess import build_preprocessor
from models import model_spaces

TARGET = "clicked"

def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    if TARGET not in df.columns:
        raise ValueError(f"Target column '{TARGET}' not found in {path}")
    return df

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, required=True)
    ap.add_argument("--outdir", type=str, default="outputs")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cv", type=int, default=5)
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    df = load_data(args.data)
    drop_cols = [c for c in ["user_id"] if c in df.columns]
    X = df.drop(columns=[TARGET] + drop_cols, errors="ignore")
    y = df[TARGET].astype(int).values

    numeric_features = X.select_dtypes(include=["int64", "float64", "int32", "float32"]).columns.tolist()
    categorical_features = X.select_dtypes(include=["object", "category"]).columns.tolist()

    pre = build_preprocessor(numeric_features, categorical_features)
    spaces = model_spaces(pre)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=args.seed, stratify=y
    )

    cv = StratifiedKFold(n_splits=args.cv, shuffle=True, random_state=args.seed)

    all_cv_rows = []
    best_score = -np.inf
    best_name = None
    best_estimator = None
    best_params = None

    for name, pipe, grid in spaces:
        print(f"=== Searching {name} ===")
        search = GridSearchCV(
            estimator=pipe,
            param_grid=grid if isinstance(grid, list) else [grid],
            scoring="accuracy",
            cv=cv,
            n_jobs=-1,
            refit=True,
            return_train_score=False,
        )
        search.fit(X_train, y_train)
        res = pd.DataFrame(search.cv_results_)
        res["model"] = name
        all_cv_rows.append(res)

        if search.best_score_ > best_score:
            best_score = float(search.best_score_)
            best_name = name
            best_estimator = search.best_estimator_
            best_params = search.best_params_

        print(f"{name}: best CV accuracy = {search.best_score_:.4f} with params {search.best_params_}")

    cv_df = pd.concat(all_cv_rows, ignore_index=True)
    cv_df.to_csv(os.path.join(args.outdir, "cv_results.csv"), index=False)

    y_pred = best_estimator.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    metrics = {
        "best_model_name": best_name,
        "cv_best_accuracy": round(best_score, 4),
        "test_accuracy": round(float(acc), 4),
        "test_f1": round(float(f1), 4),
    }
    with open(os.path.join(args.outdir, "test_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    with open(os.path.join(args.outdir, "best_params.json"), "w") as f:
        json.dump({"model": best_name, "params": best_params}, f, indent=2)

    dump(best_estimator, os.path.join(args.outdir, "best_model.joblib"))
    print(f"Saved best model: {best_name}")

    cm = confusion_matrix(y_test, y_pred)
    fig = plt.figure()
    sns.heatmap(cm, annot=True, fmt="d", cbar=False)
    plt.title(f"Confusion Matrix — {best_name}")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, "confusion_matrix.png"), dpi=180)
    plt.close(fig)

    with open(os.path.join(args.outdir, "classification_report.txt"), "w") as f:
        f.write(classification_report(y_test, y_pred))

    print("Done. See outputs/.")

if __name__ == "__main__":
    main()
