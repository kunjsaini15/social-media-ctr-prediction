import argparse, os, json
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt
from joblib import load
from sklearn.model_selection import train_test_split

TARGET = "clicked"

def get_feature_names(preprocess, X):
    try:
        names = preprocess.get_feature_names_out()
        return list(names)
    except Exception:
        return [f"f{i}" for i in range( (preprocess.fit(X).transform(X)).shape[1] )]

def to_dense(X):
    return X.toarray() if hasattr(X, "toarray") else X

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, required=True)
    ap.add_argument("--model", type=str, required=True)
    ap.add_argument("--outdir", type=str, default="outputs")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max_display", type=int, default=20)
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    pipe = load(args.model)

    df = pd.read_csv(args.data)
    X = df.drop(columns=[TARGET, "user_id"], errors="ignore")
    y = df[TARGET].astype(int).values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=args.seed, stratify=y
    )

    preprocess = pipe.named_steps.get("preprocess") or pipe.steps[0][1]
    feature_names = get_feature_names(preprocess, X)

    X_train_t = to_dense(preprocess.fit_transform(X_train))
    X_test_t = to_dense(preprocess.transform(X_test))

    model = pipe.named_steps.get("model") or pipe.steps[-1][1]

    explainer = None
    shap_values = None
    is_linear = hasattr(model, "kernel") and getattr(model, "kernel", None) == "linear"
    if is_linear:
        explainer = shap.LinearExplainer(model, X_train_t, feature_perturbation="interventional")
        shap_values = explainer(X_test_t)
    else:
        background = shap.sample(X_train_t, 200, random_state=args.seed)
        explainer = shap.KernelExplainer(model.predict_proba, background)
        shap_values = explainer.shap_values(X_test_t)[1]

    plt.figure()
    try:
        shap.summary_plot(shap_values, X_test_t, feature_names=feature_names, show=False, max_display=args.max_display)
    except Exception:
        shap.summary_plot(shap_values.values, X_test_t, feature_names=feature_names, show=False, max_display=args.max_display)
    plt.tight_layout()
    plt.savefig(os.path.join(args.outdir, "shap_summary.png"), dpi=180)
    plt.close()

    plt.figure()
    try:
        shap.summary_plot(shap_values, X_test_t, feature_names=feature_names, plot_type="bar", show=False, max_display=args.max_display)
    except Exception:
        shap.summary_plot(shap_values.values, X_test_t, feature_names=feature_names, plot_type="bar", show=False, max_display=args.max_display)
    plt.tight_layout()
    plt.savefig(os.path.join(args.outdir, "shap_bar.png"), dpi=180)
    plt.close()

    try:
        vals = np.abs(shap_values.values) if hasattr(shap_values, "values") else np.abs(shap_values)
    except Exception:
        vals = np.abs(shap_values)
    mean_abs = vals.mean(axis=0)
    order = np.argsort(-mean_abs)[:10]
    top = [(feature_names[i] if i < len(feature_names) else f"f{i}", float(mean_abs[i])) for i in order]

    def rec_from_feature(name: str) -> str:
        lname = name.lower()
        if "video" in lname or "story" in lname:
            return "Invest in short-form video/story creatives; test hooks in first 2 seconds."
        if "mobile" in lname:
            return "Optimize for mobile-first layouts; tighten copy and CTA above the fold."
        if "hour" in lname:
            return "Schedule ads around peak hours reflected by this feature’s importance."
        if "age" in lname:
            return "Tailor creatives to the dominant age cohort; adjust imagery and tone."
        if "platform" in lname:
            return "Adapt creative specs/platform-native formats (e.g., IG Reels, YT Shorts)."
        if "salary" in lname or "income" in lname:
            return "Segment by affordability signals; test value propositions and price anchors."
        return "A/B test messaging variations aligned to this feature’s audience segment."

    lines = ["Top drivers of clicks (by mean |SHAP|):"]
    for feat, val in top:
        lines.append(f"- {feat}: {val:.5f} — {rec_from_feature(feat)}")

    with open(os.path.join(args.outdir, "shap_top_drivers.txt"), "w") as f:
        f.write("\n".join(lines))

    print("Saved SHAP explanations.")

if __name__ == "__main__":
    main()
