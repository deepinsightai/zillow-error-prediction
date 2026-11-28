# Zillow Prize: Data Integration and Zestimate Error Prediction

Predicts the log-error of Zillow's Zestimate from the Zillow Prize (Kaggle) data.

- Integrates about 2.65M property records with sales and assessments (matching years to avoid leakage)
- Builds a pairwise house-distance embedding and clusters all homes with mini-batch k-means (k=50)
- Gradient boosting model on a time-based split: MAE 0.06884 vs 0.06938 for ridge and 0.07047 for predicting zero, with a bootstrap 95% CI on the gain
- SHAP feature analysis, and a post-mortem of a silent join bug (float32 parcel IDs) now guarded by an assertion

Data is not included. Download the Zillow Prize data from Kaggle into `data/`, then run `zillow_error_prediction.ipynb`.

```
pip install -r requirements.txt
```
