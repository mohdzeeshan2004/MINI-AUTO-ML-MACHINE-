# 🤖 ML Algorithm Recommender & AutoML Studio

A production-ready Streamlit application that acts as a mini AutoML platform: upload a
dataset, get automatic profiling and cleaning, automatic ML problem-type detection,
training of all applicable algorithms, a ranked performance leaderboard, and an
**intelligent recommendation** of the best algorithm — complete with the reasoning
behind the choice, strengths/weaknesses, recommended hyperparameters, and business
use cases.

## Supported Algorithms

| Category | Algorithms |
|---|---|
| Regression | Linear Regression, Multiple Linear Regression |
| Classification | Logistic Regression, Support Vector Machine, K-Nearest Neighbors, Naive Bayes |
| Clustering | K-Means (auto-K via Elbow + Silhouette) |
| Association Rules | Apriori |

## Quick Start

```bash
# 1. Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the app
streamlit run app.py
```

The app opens in your browser. Use the **sidebar** to upload a CSV / Excel file, then
navigate through the pages in order:

1. **Home** — upload & overview
2. **Data Analysis** — full profiling, correlation, health report
3. **Data Cleaning** — automatic cleaning, encoding, scaling, target/problem detection
4. **Regression / Classification / Clustering / Association** — train & evaluate
5. **Comparison** — unified leaderboard
6. **Recommendation** — the "best algorithm" report
7. **Reports** — download models, cleaned data, and full reports (TXT / CSV / Excel)

## Project Structure

```
ML_Auto_Studio/
├── app.py                     # Entry point / Home dashboard
├── requirements.txt
├── README.md
├── assets/  models/  reports/  uploads/  outputs/
├── pages/
│   ├── 1_Data_Analysis.py
│   ├── 2_Data_Cleaning.py
│   ├── 3_Regression.py
│   ├── 4_Classification.py
│   ├── 5_Clustering.py
│   ├── 6_Association.py
│   ├── 7_Comparison.py
│   ├── 8_Recommendation.py
│   └── 9_Reports.py
└── utils/
    ├── preprocessing.py        # DataLoader, DataInspector, DataCleaner
    ├── feature_engineering.py  # Variance/correlation filters, PCA, polynomial features
    ├── model_training.py       # ModelTrainer for all 8 algorithms
    ├── evaluator.py            # Metrics + leaderboard construction
    ├── hyperparameter.py       # GridSearchCV / RandomizedSearchCV tuning
    ├── recommendation_engine.py# Intelligent algorithm recommendation logic
    ├── visualization.py        # All Plotly chart builders
    ├── report_generator.py     # TXT / Excel report builders
    └── helpers.py               # Logging, session state, formatting utilities
```

## Notes & Design Decisions

- **State management**: Streamlit's native multipage navigation (the `pages/`
  folder) is used, with `st.session_state` carrying the dataset, trained models,
  and results between pages.
- **Problem-type detection**: numeric target with >15 unique values → regression;
  otherwise → classification. With no target column, the ratio of numeric to
  categorical columns decides between K-Means and Apriori. Users can always
  override manually on the Data Cleaning page.
- **Apriori input**: any selected categorical columns are automatically one-hot
  encoded into a transaction/basket matrix before mining.
- **Extensibility**: every algorithm, metric, and chart lives in its own utility
  module, so adding a 9th algorithm means adding one entry to `model_training.py`,
  `evaluator.py`, and `recommendation_engine.py`'s knowledge base.
- **PDF export** was intentionally scoped out of this version in favor of a
  polished TXT + multi-sheet Excel report (both cover the same content); a PDF
  exporter can be added in `report_generator.py` using `reportlab` if needed.

## Deployment

The app is ready for **Streamlit Community Cloud**: push this folder to a GitHub
repo, set `app.py` as the entry point, and point Streamlit Cloud's requirements
file to `requirements.txt`.
