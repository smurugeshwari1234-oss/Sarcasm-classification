# Cyber Terrorism Detection using Sentiment Analysis

A Flask and MySQL application with Bootstrap 5 registration/login pages, a KNN dashboard, and an authenticated sarcasm-classification page.

## What the model does

The supplied Global Terrorism Database CSV contains a `summary` narrative and a `success` field, but it does not contain sentiment labels. The app therefore:

1. Scores the sentiment of each `summary` with VADER.
2. Uses `success` as the supervised classification target.
3. Adds available GTD fields (`iyear`, `imonth`, `region`, `attacktype1`, `targtype1`, and `suicide`) as features.
4. Splits the labeled data into training and testing sets, fits preprocessing on training data only, and trains KNN.
5. Reports accuracy, weighted precision, weighted recall, and weighted F1 for both sets; generates metric and confusion-matrix graphs.
6. Saves the fitted KNN pipeline as `knn_model.joblib` and provides separate downloadable `training.csv` and `testing.csv` files containing the model features and target.

These metrics evaluate prediction of the database's recorded success outcome; they are not a measure of real-world threat detection. For this KNN model, summary sentiment is a numeric input feature. The separate message classifier is described below.

## Requirements

- Python 3.10 or newer
- MySQL Server (manage it with MySQL Workbench if desired)

## Setup

1. Create and activate a virtual environment, then install dependencies:

   ```powershell
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

2. In MySQL Workbench, open and execute `schema.sql`. Alternatively create the database `cyber_terrorism_detection` and table using the script. If Workbench reports that the database or `users` table already exists when you run it again, those are harmless warnings from `IF NOT EXISTS`; the schema is already in place.

3. Configure the database credentials and Flask secret in PowerShell:

   ```powershell
   $env:MYSQL_HOST = "localhost"
   $env:MYSQL_PORT = "3306"
   $env:MYSQL_USER = "root"
   $env:MYSQL_PASSWORD = "root"
   $env:MYSQL_DATABASE = "cyber_terrorism_detection"
   $env:SECRET_KEY = "replace-with-a-long-random-secret"
   ```

4. Initialize the user table and run the app:

   ```powershell
   flask --app app init-db
   flask --app app run
   ```

5. Open `http://127.0.0.1:5000`, register, log in, then upload the CSV. The default test split is 20% and default `k` is 5. Choose a testing percentage from 10–50% and `k` from 1–25.

For responsiveness with exact KNN, datasets over 12,000 labeled rows are reduced to a reproducible, stratified 12,000-row sample before the train/test split. The dashboard reports when this is done.

Uploaded files and generated results are written under the Flask `instance` folder and are excluded from version control. Set a strong `SECRET_KEY` and disable debug mode for deployment.

## Sarcasm classification page

The prediction page trains a KNN text classifier from the included `Sarcasm_Headlines_Dataset.json` newline-delimited JSON file. Each row contains a `headline` and an `is_sarcastic` label (`0` for not sarcastic, `1` for sarcastic). The model is trained on the first visit to the prediction page and saved under `instance/results/default_models/sarcasm/`. It reports predictions as **Not sarcastic** or **Sarcastic**, with model confidence. The dataset contains 26,709 labeled headlines; on a deterministic 20% held-out split, the classifier reached 76.62% accuracy and 70.52% F1 for the sarcastic class. Results may be unreliable for other types of text or context-dependent sarcasm.

You can train a replacement model by uploading a labeled CSV through the KNN dashboard or prediction page. Sarcasm data can use `headline,is_sarcastic` directly (`0` means not sarcastic; `1` means sarcastic), or use `message`, `text`, or `tweet` with a `label` or `labels` target. Supported label pairs are `sarcastic`/`not_sarcastic`, `terrorism`/`not_terrorism` (also accepts `non_terrorism`), `pro_isis`/`anti_isis`, or `0`/`1`; the meaning of numeric labels in a generic label column is defined by the dataset, not inferred by the app. The model converts text to TF-IDF features, trains a KNN model, and shows the split files, metrics, and graph. The supplied GTD incident dataset has a `success` outcome label, not message labels, so it cannot train the message classifier by itself.

## Expected CSV fields

`success` is required and must contain at least two numeric classes. The model uses whichever of these optional columns are present: `summary`, `iyear`, `imonth`, `region`, `attacktype1`, `targtype1`, and `suicide`. A missing summary yields a neutral sentiment score.
