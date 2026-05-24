# ChurnZero Hackathon — Banking Churn Prediction
**Team:** nigamgauri24

## Problem
Predict which banking customers will churn. Missing a churner costs Rs 40,000; a false alarm costs Rs 500. The model is tuned to minimise total business cost, not just accuracy.

## Approach
- **Model:** LightGBM with `scale_pos_weight` to handle 16% churn rate imbalance
- **Validation:** Stratified 5-Fold CV, all scores are out-of-fold (OOF)
- **Threshold:** Cost-minimising (not default 0.5) — chosen by sweeping thresholds on OOF predictions
- **Feature Engineering:** 6 new features — `inactivity_risk`, `credit_stress`, `complaint_rate`, `campaign_response_rate`, `has_rated_app`, `product_count`

## How to Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Place your data files in this directory
#    train.csv and test.csv (update paths in Cell 2 if different)

# 3. Run the notebook top to bottom
jupyter lab churnzero_pipeline.ipynb

# Output: ChurnZero_nigamgauri24_Predictions.csv
```

## Repository Structure
```
├── churnzero_pipeline.ipynb        # Full pipeline — EDA → FE → Model → Predictions
├── requirements.txt
├── ChurnZero_nigamgauri24_Predictions.csv   # Final submission (2,026 rows)
└── README.md
```

## Key Results
| Metric | OOF Value |
|--------|-----------|
| PR-AUC | Run notebook |
| ROC-AUC | Run notebook |
| F1 (churn) | Run notebook |
| Optimal threshold | Run notebook |
| Est. business cost | Run notebook |

## Reproducibility
`random_state=42` is set throughout. All feature engineering is applied inside each CV fold to prevent data leakage. Test set is never seen during fitting.
