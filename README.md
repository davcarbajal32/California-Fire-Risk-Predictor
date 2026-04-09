# California Fire Risk Predictor

A machine learning model that predicts daily wildfire risk in California using historical weather and fire data from NOAA and CAL FIRE. Designed with cost-sensitive learning to minimize missed fire predictions.

## Results

- **71.2% accuracy** on held-out test set
- **63.6% recall** on fire-risk days, prioritizing detection of actual fire events
- Random Forest classifier with 300 trees trained on approximately 15,000 records
- Reduced false negatives through class weighting, making missed fires highly costly during training

## Tech Stack

Python, Pandas, NumPy, scikit-learn, Matplotlib

## Dataset

California Weather and Fire Prediction Dataset (1984–2025) with engineered features. Data filtered to the most recent 10 years (2015–2025) to address concept drift in fire dynamics, land use, and climate patterns. Train/test split done chronologically to prevent data leakage.

## Methodology

The core challenge is class imbalance — far more "No Fire" days than "Fire" days. Rather than synthetic oversampling (SMOTE), the model uses cost-sensitive learning through class weighting to preserve the time-series integrity of engineered features like lagged precipitation and rolling weather averages.

The model outputs a probability score converted into a binary signal: HIGH_RISK_FIRE_DAY or NORMAL_DAY based on a safety-optimized threshold.

For the full methodology and analysis, see [Presentation.pdf](Presentation.pdf).

## How to Run

1. Clone the repository
2. Install dependencies: `pip install pandas numpy scikit-learn matplotlib`
3. Run data cleaning: `python dataset_cleaning_additions_removals.py`
4. Run the model: `python random_forest_model.py`
