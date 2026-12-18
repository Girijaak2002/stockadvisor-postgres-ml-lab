# StockAdvisor – Stock Market Analytics & Machine Learning

An end-to-end data analytics and machine learning project that processes historical stock data, generates predictive research estimates, categorises stock risk, and visualises results through an interactive Tableau dashboard.

**Tableau Dashboard:** [View StockAdvisor Analytics Dashboard](https://public.tableau.com/app/profile/girija.ak/viz/Stockadvisoryproject/StockAdvisorAnalyticsDashboard?publish=yes)

> **Disclaimer:** This is an educational project built using synthetic stock market data. Predictions are research examples, not real investment recommendations.

---

## Project Overview

StockAdvisor demonstrates an end-to-end data science workflow using Python, PostgreSQL, Machine Learning, SQL and Tableau.

The project processes historical stock market data, performs data quality checks, engineers financial features, trains Ridge Regression models and generates predictions across three investment research horizons.

The results are stored in PostgreSQL and exported to Tableau for interactive analysis.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Data processing and ML pipeline |
| Pandas & NumPy | Data manipulation and numerical analysis |
| PostgreSQL | Data storage and SQL analysis |
| SQL | Data validation and analytical queries |
| Scikit-learn | Ridge Regression modelling |
| Tableau Public | Interactive dashboard and visualisation |
| Git & GitHub | Version control and project documentation |

## Project Workflow

1. **Data Collection:** Load historical training and scoring datasets.
2. **Data Validation:** Inspect missing values, duplicates and data quality.
3. **Data Cleaning:** Separate valid records from rejected records.
4. **Feature Engineering:** Calculate returns, volatility, moving averages and volume indicators.
5. **Exploratory Analysis:** Analyse feature distributions and correlations.
6. **Model Training:** Train Ridge Regression models using chronological validation.
7. **Model Evaluation:** Evaluate performance on a separate locked test dataset.
8. **Prediction:** Generate predictions for short-, medium- and long-term horizons.
9. **Risk Categorisation:** Assign risk categories and rank stocks.
10. **Visualisation:** Build an interactive Tableau dashboard.

## Machine Learning Approach

The project uses Ridge Regression to estimate future excess returns relative to a benchmark.

### Prediction Horizons

| Horizon | Trading Sessions |
|---|---:|
| Short-term | 20 |
| Medium-term | 126 |
| Long-term | 252 |

### Engineered Features

- 5-day returns
- 20-day returns
- Relative returns
- 20-day volatility
- Closing price compared with 60-day moving average
- 20-day volume ratio

### Model Evaluation

The model was evaluated using a chronological locked-test dataset.

| Metric | Short | Mid | Long |
|---|---:|---:|---:|
| RMSE | 0.0440 | 0.1347 | 0.2483 |
| Mean Daily Rank IC | 0.0973 | 0.1915 | 0.3087 |
| Mean Daily Precision@10 | 0.2260 | 0.1956 | 0.3811 |

The project also compares RMSE against a zero-excess-return baseline.

## Dataset

The project uses fictional, synthetic stock market data.

- 100 fictional stock symbols.
- 100,000 training records.
- 100,000 scoring records.
- Five sectors.
- Daily simulated market observations.

The scoring dataset is used to generate predictions across the three horizons.

## Tableau Dashboard

The interactive dashboard presents:

- Top 10 stock rankings.
- Risk distribution.
- Sector-wise stock distribution.
- Prediction horizon selection.
- Prediction date selection.

**Explore the dashboard:** [StockAdvisor Analytics Dashboard](https://public.tableau.com/app/profile/girija.ak/viz/Stockadvisoryproject/StockAdvisorAnalyticsDashboard?publish=yes)

## Project Structure

```text
stockadvisor-postgres-ml-lab/
│
├── sql/
│   ├── 01_schema.sql
│   ├── 02_raw_analysis.sql
│   └── 03_verify.sql
│
├── data/
│   ├── train.csv
│   ├── score.jsonl
│   └── manifest.json
│
├── artifacts/
│   └── model.json
│
├── pipeline.py
├── model.py
├── generate.py
├── collect_from_exports.py
├── requirements.txt
└── README.md
```

Generated data and fitted model artifacts are kept outside Git where appropriate.

## Installation & Setup

### Prerequisites

- Python 3.11 or 3.12
- PostgreSQL 14 or newer
- Git
- Tableau Public (optional, for dashboard viewing and development)

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd stockadvisor-postgres-ml-lab
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

For Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Configure PostgreSQL

Set the database environment variables in PowerShell:

```powershell
$env:PGHOST = "localhost"
$env:PGPORT = "5432"
$env:PGDATABASE = "stockadvisor_lab"
$env:PGUSER = "your_local_role"
```

Keep database passwords outside the project and never commit credentials.

### 5. Create the database schema

```bash
psql -X -v ON_ERROR_STOP=1 -f sql/01_schema.sql
```

### 6. Verify the database connection

```bash
python pipeline.py check-db
```

### 7. Load and process the data

If using the included sample data, extract it into the workspace and skip `python generate.py`.

```bash
python pipeline.py load train data/train.csv
python pipeline.py inspect-raw train
python pipeline.py prepare train
```

### 8. Analyse features and train the model

```bash
python pipeline.py analyze train --horizon short
python pipeline.py train
```

### 9. Generate predictions

```bash
python pipeline.py load score data/score.jsonl
python pipeline.py prepare score
python pipeline.py score
python pipeline.py profile
```

### 10. Verify database outputs

```bash
psql -X -v ON_ERROR_STOP=1 -f sql/03_verify.sql
```

## Key Learnings

Through this project, I gained practical experience in:

- End-to-end data analytics workflows.
- SQL-based data management using PostgreSQL.
- Data cleaning and validation.
- Financial feature engineering.
- Exploratory data analysis.
- Machine learning model development and evaluation.
- Prediction ranking and risk categorisation.
- Building interactive Tableau dashboards.
- Connecting Python, SQL and business visualisation workflows.

## Future Improvements

- Integrate authorised real-world market datasets.
- Experiment with additional machine learning algorithms.
- Improve model performance and feature selection.
- Add automated data refresh workflows.
- Develop a web-based StockAdvisor interface.

---

**Project:** StockAdvisor – Stock Market Analytics & Machine Learning  
**Focus:** Data Analytics | SQL | Python | Machine Learning | Tableau