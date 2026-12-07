# FraudLens — online fraud detection

A local full-stack project for inspecting transaction CSVs, training a supervised fraud classifier, evaluating it on a held-out split, and scoring additional transaction files.

## Features

- React dashboard with Overview, Analyses, Reports, and Settings screens.
- CSV inspection before training, including row/column counts and target-column suggestions. Supports `.csv`, `.csv.gz`, and ZIP archives containing exactly one CSV.
- In-browser GZIP compression for large CSVs, with a 100 MB upload limit.
- Scikit-learn pipeline for numeric and categorical fields, missing-value imputation, one-hot encoding, scaling, and class-weighted logistic regression.
- Stratified 80/20 holdout evaluation with precision, recall, false positive rate, average precision, and ROC AUC.
- Adjustable fraud threshold, risk distribution, high-score transaction review, and CSV export of the displayed rows.
- A second upload workflow to score unlabeled transactions with the model trained in the current Flask process.
- SQLite-backed analysis history stores file names and summary metrics, not uploaded transaction rows.

## Run locally

Use two terminals from the project folder. Vite 6 runs on Node.js 18+ or 20+; this workspace has Node.js 20.13.1.

### Flask API

```powershell
cd backend
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python app.py
```

The API runs at `http://127.0.0.1:5000`.

### React app

```powershell
cd frontend
npm install
npm run dev
```

Open `http://127.0.0.1:5173`.

## CSV format

To train, upload historical transactions with one binary fraud label column. The app suggests common names such as `Class`, `is_fraud`, `fraud`, and `label`; you can select a different column before training. Numeric `1` (or a fraud-like string) is treated as the fraud class. For other binary labels, the less common class is treated as fraud.

The labeled CSV needs at least 20 rows and at least 4 rows in its less common class. For a realistic evaluation, use more examples. The standard Kaggle `mlg-ulb/creditcardfraud` file can be used as training data: select `Class` as the target. Its PCA-transformed feature fields limit how interpretable individual risk scores are.

For files over 100 MB, choose **Compress CSV to GZIP** in the upload panel. Compression runs in your browser; the resulting `.csv.gz` is sent to Flask and decompressed in memory for inspection/training. You can also upload a `.csv.gz` or a `.zip` containing exactly one CSV. Compressed uploads are limited to 100 MB; a CSV inside ZIP is limited to 1 GB uncompressed. After training, choose **Score new transactions** to upload an unlabeled CSV with feature columns from the same schema. The API aligns known feature columns and ignores extras. The current model and the latest holdout data are kept in Flask process memory; restarting Flask clears them.

## API routes

| Method | Route | Purpose |
| --- | --- | --- |
| `GET` | `/api/health` | API status and whether a model is loaded |
| `GET` | `/api/history` | Recent analysis summaries stored in SQLite |
| `POST` | `/api/inspect` | Read a CSV and suggest a fraud target column |
| `POST` | `/api/analyze` | Train, evaluate, and load a model from a labeled CSV |
| `POST` | `/api/threshold` | Recalculate holdout metrics at a new threshold |
| `POST` | `/api/score` | Score an unlabeled CSV with the loaded model |

Upload routes accept multipart form data with a `file` field. `/api/analyze` also accepts `target_column`; `/api/score` accepts `threshold`.

## Prototype limits

This is a local learning project, not a production fraud service. It has no user accounts, durable model storage, authentication, or concurrent-user isolation. SQLite keeps the analysis history on disk, but uploaded CSV contents are processed in memory and not saved. The trained model also stays in memory and clears when Flask restarts. The training endpoint evaluates on a stratified holdout and then fits the scoring model on all labeled rows. For unlabeled scoring, use a separate CSV with matching transaction features. A risk flag is a model estimate for review, not a confirmed fraud finding.

