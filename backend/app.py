"""Flask API for transaction CSV inspection, model evaluation, and scoring."""

from __future__ import annotations

import gzip
import os
import zipfile

import pandas as pd
from flask import Flask, jsonify, request
from flask_cors import CORS

from database import delete_run, initialize, list_runs, save_run, update_run
from fraud_model import DataError, analyze, infer_target, results_at_threshold, score_transactions

MAX_UPLOAD_BYTES = 105 * 1024 * 1024  # multipart overhead for a 100 MiB file
MAX_ARCHIVE_CSV_BYTES = 1024 * 1024 * 1024

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES

allowed_origins = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]

frontend_origin = os.environ.get("FRONTEND_ORIGIN")
if frontend_origin:
    allowed_origins.append(frontend_origin.rstrip("/"))

CORS(app, resources={r"/*": {"origins": allowed_origins}})

# This is a single-user project prototype. Models live in process memory and
# disappear when the Flask process restarts.
state: dict = {
    "model": None,
    "analysis": None,
    "last_result": None,
    "last_run_id": None,
}


def read_upload() -> tuple[pd.DataFrame, str]:
    uploaded = request.files.get("file")
    if uploaded is None or not uploaded.filename:
        raise DataError("Choose a CSV file to upload.")

    name = uploaded.filename.lower()
    if not (
        name.endswith(".csv")
        or name.endswith(".csv.gz")
        or name.endswith(".zip")
    ):
        raise DataError("Upload a .csv, .csv.gz, or .zip file containing one CSV.")

    try:
        if name.endswith(".csv.gz"):
            with gzip.GzipFile(fileobj=uploaded.stream, mode="rb") as source:
                frame = pd.read_csv(source, low_memory=False)

        elif name.endswith(".zip"):
            with zipfile.ZipFile(uploaded.stream) as archive:
                csv_files = [
                    item
                    for item in archive.infolist()
                    if not item.is_dir()
                    and item.filename.lower().endswith(".csv")
                ]

                if len(csv_files) != 1:
                    raise DataError(
                        "The ZIP archive must contain exactly one CSV file."
                    )

                if csv_files[0].file_size > MAX_ARCHIVE_CSV_BYTES:
                    raise DataError(
                        "The CSV inside this archive is larger than the "
                        "1 GB expanded-file limit."
                    )

                with archive.open(csv_files[0]) as source:
                    frame = pd.read_csv(source, low_memory=False)

        else:
            frame = pd.read_csv(uploaded.stream, low_memory=False)

    except DataError:
        raise
    except UnicodeDecodeError as exc:
        raise DataError(
            "This CSV could not be read as UTF-8. Save it as UTF-8 and try again."
        ) from exc
    except (
        gzip.BadGzipFile,
        EOFError,
        zipfile.BadZipFile,
        OSError,
    ) as exc:
        raise DataError(
            "The compressed file is damaged or is not a valid CSV archive."
        ) from exc
    except pd.errors.EmptyDataError as exc:
        raise DataError("The uploaded CSV is empty.") from exc
    except pd.errors.ParserError as exc:
        raise DataError(
            "The CSV rows have inconsistent columns. Check the file and try again."
        ) from exc

    if frame.empty:
        raise DataError("The uploaded CSV contains no rows.")

    frame.columns = [str(column).strip() for column in frame.columns]

    if any(not column for column in frame.columns):
        raise DataError("Every CSV column needs a header.")

    if len(set(frame.columns)) != len(frame.columns):
        raise DataError(
            "Column names must be unique. Rename duplicate headers and try again."
        )

    return frame, uploaded.filename


@app.errorhandler(DataError)
def handle_data_error(error: DataError):
    return jsonify({"error": str(error)}), 400


@app.errorhandler(413)
def handle_large_upload(_error):
    return jsonify({
        "error": (
            "The upload exceeds the 100 MB limit. "
            "Compress the CSV as GZIP or ZIP and try again."
        )
    }), 413


@app.get("/api/health")
def health():
    return jsonify({
        "status": "ok",
        "modelReady": state["model"] is not None,
    })


@app.get("/api/history")
def history():
    initialize()
    return jsonify({"runs": list_runs()})


@app.delete("/api/history/<int:run_id>")
def delete_history_run(run_id: int):
    initialize()

    if not delete_run(run_id):
        return jsonify({
            "error": "This report was already deleted or does not exist."
        }), 404

    if state["last_run_id"] == run_id:
        state["last_run_id"] = None

    return jsonify({"deleted": True, "id": run_id})


@app.post("/api/inspect")
def inspect_csv():
    frame, filename = read_upload()
    target = infer_target(list(frame.columns))

    return jsonify({
        "filename": filename,
        "rowCount": int(len(frame)),
        "columnCount": int(len(frame.columns)),
        "columns": list(frame.columns),
        "targetSuggestion": target,
        "targetCandidates": list(frame.columns),
        "hasTargetSuggestion": target is not None,
    })


@app.post("/api/analyze")
def analyze_csv():
    frame, filename = read_upload()
    target = request.form.get("target_column") or None

    model, result, holdout = analyze(frame, target)

    state["model"] = model
    state["analysis"] = holdout
    state["last_result"] = result

    result["filename"] = filename

    initialize()
    state["last_run_id"] = save_run(
        filename,
        "evaluation",
        result["rowCount"],
        result["metrics"]["flaggedCount"],
        result["threshold"],
        result["metrics"],
    )

    return jsonify(result)


@app.post("/api/threshold")
def change_threshold():
    if state["analysis"] is None:
        raise DataError(
            "Analyze a labeled dataset before changing its threshold."
        )

    try:
        threshold = float(request.json.get("threshold"))
    except (AttributeError, TypeError, ValueError) as exc:
        raise DataError(
            "Provide a numeric threshold between 0.01 and 0.99."
        ) from exc

    result = results_at_threshold(state["analysis"], threshold)
    state["last_result"] = result

    if state["last_run_id"] is not None:
        update_run(state["last_run_id"], threshold, result["metrics"])

    return jsonify(result)


@app.post("/api/score")
def score_csv():
    model = state["model"]

    if model is None:
        raise DataError(
            "Train a model with a labeled transaction CSV before scoring "
            "new transactions."
        )

    frame, filename = read_upload()

    try:
        threshold = float(request.form.get("threshold", 0.5))
    except ValueError as exc:
        raise DataError(
            "Threshold must be a number between 0.01 and 0.99."
        ) from exc

    result = score_transactions(frame, model, threshold)
    result["filename"] = filename

    initialize()

    if request.form.get("record", "true").lower() != "false":
        state["last_run_id"] = save_run(
            filename,
            "scoring",
            result["rowCount"],
            result["flaggedCount"],
            result["threshold"],
        )

    return jsonify(result)


if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=int(os.environ.get("PORT", "5000")),
        debug=True,
    )