"""
Precision, recall and F1 of the final model on the test set, measured as
src/train_baseline.py measures the baselines: at the threshold with the best F1
on the test set. The application does not use this threshold; its cutoffs come
from the validation set (src/decision.py).

Run: python3 src/final_model_metrics.py
Writes reports/final_model_metrics.json.
"""
import json

import joblib
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_auc_score


def main():
    card = json.load(open("models/final_model_card.json"))
    model = joblib.load("models/final_lgbm.pkl")
    X = pd.read_csv("data/processed/X_test_fe_v2.csv", usecols=card["features_used"])[card["features_used"]]
    y = pd.read_csv("data/processed/y_test.csv").squeeze()

    probs = model.predict(X, num_iteration=card["best_iteration"])
    auc = float(roc_auc_score(y, probs))
    if abs(auc - card["test_roc_auc"]) > 1e-6:
        raise SystemExit(f"test ROC-AUC {auc:.6f} differs from the model card ({card['test_roc_auc']:.6f})")

    precision, recall, thresholds = precision_recall_curve(y, probs)
    f1 = 2 * precision * recall / (precision + recall + 1e-9)
    i = int(f1[:-1].argmax())            # the last point has no threshold
    result = {"roc_auc": auc, "best_threshold": float(thresholds[i]), "thresh_precision": float(precision[i]),
              "thresh_recall": float(recall[i]), "thresh_f1": float(f1[i])}
    with open("reports/final_model_metrics.json", "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
