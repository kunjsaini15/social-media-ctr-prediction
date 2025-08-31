import argparse, numpy as np, pandas as pd, random

PLATFORMS = ["Instagram", "Facebook", "Twitter", "LinkedIn", "YouTube"]
AD_TYPES = ["Image", "Video", "Carousel", "Story"]
DEVICES = ["Mobile", "Desktop", "Tablet"]
COUNTRIES = ["IN", "US", "UK", "SG", "DE"]
GENDERS = ["Male", "Female", "Other"]

def make_sample(n=1500, seed=42):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        user_id = i + 1
        age = int(rng.normal(30, 8))
        age = max(13, min(70, age))
        salary = float(abs(rng.normal(7.0, 2.0)) * 1e4)
        hour = int(rng.integers(0, 24))
        gender = random.choices(GENDERS, weights=[0.47, 0.47, 0.06], k=1)[0]
        platform = random.choice(PLATFORMS)
        ad_type = random.choice(AD_TYPES)
        device = random.choices(DEVICES, weights=[0.7, 0.25, 0.05], k=1)[0]
        country = random.choice(COUNTRIES)

        z = (
            0.08 * (age - 30) +
            0.000006 * (salary - 70000) +
            (0.25 if device == "Mobile" else -0.05) +
            (0.15 if ad_type in ["Video", "Story"] else -0.05) +
            (0.10 if 19 <= hour <= 23 else -0.05) +
            (0.12 if platform in ["Instagram", "YouTube"] else -0.03)
        )
        z += {"Male": 0.02, "Female": 0.05, "Other": -0.03}[gender]
        z += {"IN": 0.05, "US": 0.03, "UK": 0.0, "SG": 0.02, "DE": -0.02}[country]

        p = 1 / (1 + np.exp(-z))
        clicked = int(rng.random() < p)

        rows.append({
            "user_id": user_id,
            "age": age,
            "estimated_salary": round(salary, 2),
            "hour": hour,
            "gender": gender,
            "platform": platform,
            "ad_type": ad_type,
            "device": device,
            "country": country,
            "clicked": clicked,
        })
    return pd.DataFrame(rows)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=str, default="data/sample_ads.csv")
    args = ap.parse_args()
    df = make_sample(args.n, args.seed)
    df.to_csv(args.out, index=False)
    print(f"Saved {len(df)} rows to {args.out}")

if __name__ == "__main__":
    main()
