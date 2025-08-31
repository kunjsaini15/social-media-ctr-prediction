#!/usr/bin/env bash
set -e
python data/generate_sample_data.py --n 1500 --seed 42
python src/train.py --data data/sample_ads.csv --outdir outputs --cv 5 --seed 42
python src/explain_shap.py --data data/sample_ads.csv --model outputs/best_model.joblib --outdir outputs --seed 42
