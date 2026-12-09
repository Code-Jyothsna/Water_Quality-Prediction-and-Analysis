# AI/ML-Based Water Quality Prediction and Analysis

An interactive **Flask + Scikit-learn** web application and **Jupyter Notebook** analysis built around the **VOIS AICTE Batch 2 (2026–2027)** *Water Quality Prediction and Analysis* project brief.

## Features

- **Leak-Free ML Pipelines:** Median imputation (`SimpleImputer`) and feature scaling (`StandardScaler` for Logistic Regression) are placed inside Scikit-learn `Pipeline`s after a stratified 80/20 train-test split (`2,620` train / `656` test rows).
- **Model Comparison:** Trains and evaluates **Logistic Regression**, **Decision Tree**, and **Random Forest** using Accuracy, Precision, Recall, F1-Score, Confusion Matrices, and Feature Importance.
- **Interactive Web App:** Enter 9 physicochemical water measurements (or load sample presets), view potability prediction (`Potable = 1` / `Non-Potable = 0`) with confidence bars, and explore model metrics and charts in the browser.
- **Jupyter Notebook Deliverable:** Complete EDA, visualizations, model comparison, sample test, and honest limitations in `notebooks/water_quality_analysis.ipynb`.

## Project Structure

```text
Water-Quality-Prediction/
├── data/
│   └── water_potability.csv                # Dataset (3,276 samples, 9 features + Potability)
├── models/
│   ├── best_water_quality_model.joblib     # Saved Random Forest pipeline
│   └── model_metrics.json                  # Saved metrics, confusion matrices & stats
├── notebooks/
│   └── water_quality_analysis.ipynb        # Full EDA, charts & brief deliverable
├── src/
│   ├── __init__.py
│   ├── train_model.py                      # Reproducible training & evaluation script
│   └── predict.py                          # Input validation & prediction helper
├── static/
│   ├── css/style.css                       # Responsive UI styles
│   └── js/app.js                           # Form validation, Fetch API & Chart.js charts
├── templates/
│   └── index.html                          # Main web dashboard
├── app.py                                  # Flask web server & API routes
├── requirements.txt                        # Python dependencies
└── README.md
```

## Setup & Run (Windows PowerShell)

1. **Activate the virtual environment:**
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
2. **Install dependencies (first time only):**
   ```powershell
   pip install -r requirements.txt
   ```
3. **(Optional) Re-train and save the best model:**
   ```powershell
   python src\train_model.py
   ```
4. **Start the Flask web application:**
   ```powershell
   python app.py
   ```
5. **Open in your browser:**
   Visit `http://127.0.0.1:5000`

## Model Evaluation Summary (656 Test Samples)

| Model | Accuracy | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| **Random Forest** *(Selected)* | **64.63%** | 55.66% | 46.09% | **50.43%** |
| **Logistic Regression** | 52.44% | 41.46% | **53.12%** | 46.58% |
| **Decision Tree** | 64.33% | **58.33%** | 30.08% | 39.69% |

## Important Limitations

- **Moderate Screening Accuracy:** The dataset has missing values (`Sulfate`: 781, `ph`: 491, `Trihalomethanes`: 162), moderate class imbalance (`60.99%` non-potable vs `39.01%` potable), and overlapping chemical distributions.
- **Not Laboratory Proof:** The dataset does not include microbial or heavy-metal measurements (e.g., *E. coli*, bacteria, viruses, lead, arsenic). Predictions are an **educational/early screening aid only** and cannot replace certified laboratory water testing.
