import { useEffect, useMemo, useRef, useState } from "react";
import { analyzeCsv, deleteHistoryRun, getHistory, health, inspectCsv, scoreCsv, updateThreshold } from "./api.js";

const navItems = [
  { id: "overview", label: "Overview", icon: "⌂" },
  { id: "analyses", label: "Analyses", icon: "▤" },
  { id: "reports", label: "Reports", icon: "◷" },
  { id: "settings", label: "Settings", icon: "⚙" },
];

const percent = (value) => value == null ? "—" : `${(value * 100).toFixed(1)}%`;
const number = (value) => new Intl.NumberFormat().format(value || 0);
const money = (value) => value == null || value === "" ? "—" : new Intl.NumberFormat(undefined, { maximumFractionDigits: 2 }).format(Number(value));
const MAX_UPLOAD_BYTES = 100 * 1024 * 1024;
const RECOMMENDED_MAX_UPLOAD_BYTES = 5 * 1024 * 1024;
const RECOMMENDED_MAX_ROWS = 10_000;

function App() {
  const [tab, setTab] = useState("overview");
  const [mode, setMode] = useState("train");
  const [file, setFile] = useState(null);
  const [inspection, setInspection] = useState(null);
  const [target, setTarget] = useState("");
  const [result, setResult] = useState(null);
  const [history, setHistory] = useState([]);
  const [threshold, setThreshold] = useState(0.5);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [apiReady, setApiReady] = useState(false);
  const [modelReady, setModelReady] = useState(false);
  const [needsCompression, setNeedsCompression] = useState(false);
  const [dragging, setDragging] = useState(false);
  const inputRef = useRef(null);

  useEffect(() => {
    health().then((status) => {
      setApiReady(true);
      setModelReady(status.modelReady);
      return getHistory();
    }).then((data) => setHistory(data.runs)).catch(() => setApiReady(false));
  }, []);

  const currentData = result?.data || result;
  const stats = currentData?.metrics || currentData;
  const transactions = currentData?.transactions || [];
  const isEvaluation = result?.kind === "evaluation";

  async function selectFile(nextFile) {
    setFile(nextFile || null);
    setInspection(null);
    setNeedsCompression(false);
    setError("");
    if (!nextFile) return;

    const filename = nextFile.name.toLowerCase();
    const supported = filename.endsWith(".csv") || filename.endsWith(".csv.gz") || filename.endsWith(".zip");
    if (!supported) {
      setError("Choose a .csv, .csv.gz, or .zip file containing one CSV.");
      setFile(null);
      return;
    }

    if (filename.endsWith(".csv") && nextFile.size > MAX_UPLOAD_BYTES) {
      setNeedsCompression(true);
      setError("");
      return;
    }

    if (nextFile.size > MAX_UPLOAD_BYTES) {
      setError("This compressed file is still over the 100 MB upload limit.");
      setFile(null);
      return;
    }

    setBusy(true);
    try {
      const details = await inspectCsv(nextFile);
      setInspection(details);
      setTarget(details.targetSuggestion || "");
    } catch (cause) {
      setError(cause.message);
    } finally {
      setBusy(false);
    }
  }

  async function compressSelectedCsv() {
    if (!file || !file.name.toLowerCase().endsWith(".csv")) return;
    if (!window.CompressionStream) {
      setError("This browser does not support built-in GZIP compression. Save the CSV as .csv.gz or ZIP it, then upload that file.");
      return;
    }

    setBusy(true);
    setError("");
    try {
      const stream = file.stream().pipeThrough(new CompressionStream("gzip"));
      const blob = await new Response(stream).blob();
      const compressed = new File([blob], `${file.name}.gz`, { type: "application/gzip" });

      if (compressed.size > MAX_UPLOAD_BYTES) {
        throw new Error("The compressed CSV is still over 100 MB. Try splitting it into smaller CSV files.");
      }

      setFile(compressed);
      setNeedsCompression(false);
      const details = await inspectCsv(compressed);
      setInspection(details);
      setTarget(details.targetSuggestion || "");
    } catch (cause) {
      setError(cause.message);
    } finally {
      setBusy(false);
    }
  }

  async function submitUpload(event) {
    event.preventDefault();
    if (!file) return setError("Choose a CSV file first.");
    if (needsCompression) return setError("Compress this CSV before uploading it.");
    if (mode === "train" && !target) return setError("Select the column that identifies fraudulent transactions.");

    setBusy(true);
    setError("");
    try {
      if (mode === "train") {
        const data = await analyzeCsv(file, target);
        setResult({ kind: "evaluation", data });
        setThreshold(data.threshold);
        setHistory((await getHistory()).runs);
        setApiReady(true);
        setModelReady(true);
      } else {
        const data = await scoreCsv(file, threshold);
        setResult({ kind: "scoring", data });
        setHistory((await getHistory()).runs);
      }
    } catch (cause) {
      setError(cause.message);
    } finally {
      setBusy(false);
    }
  }

  async function commitThreshold(nextValue) {
    setThreshold(nextValue);
    if (isEvaluation) {
      setBusy(true);
      try {
        const data = await updateThreshold(nextValue);
        setResult((current) => ({ ...current, data }));
      } catch (cause) {
        setError(cause.message);
      } finally {
        setBusy(false);
      }
    } else if (result?.kind === "scoring" && file) {
      setBusy(true);
      try {
        const data = await scoreCsv(file, nextValue, false);
        setResult({ kind: "scoring", data });
      } catch (cause) {
        setError(cause.message);
      } finally {
        setBusy(false);
      }
    }
  }

  async function removeReport(run) {
    if (!window.confirm(`Delete the report for “${run.filename}”? This removes its history entry. The uploaded CSV itself was not saved by this app.`)) return;
    try {
      await deleteHistoryRun(run.id);
      setHistory((items) => items.filter((item) => item.id !== run.id));
      setError("");
    } catch (cause) {
      setError(cause.message);
    }
  }

  function downloadCsv() {
    if (!transactions.length) return;
    const keys = ["transactionId", "row", "time", "amount", "score", "risk", "actualFraud"];
    const csv = [
      keys.join(","),
      ...transactions.map((row) => keys.map((key) => {
        const value = row[key] == null ? "" : String(row[key]);
        return `"${value.replaceAll('"', '""')}"`;
      }).join(",")),
    ].join("\n");

    const url = URL.createObjectURL(new Blob([csv], { type: "text/csv" }));
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = "fraud-review-transactions.csv";
    anchor.click();
    URL.revokeObjectURL(url);
  }

  const distribution = currentData?.distribution || { high: 0, review: 0, low: 0 };
  const maxBar = useMemo(
    () => Math.max(1, distribution.high + distribution.review + distribution.low),
    [distribution],
  );

  function renderOverview() {
    const latest = result?.data;
    return <>
      <PageHeading
        title="Overview"
        subtitle="Your fraud monitoring workspace at a glance."
        action={<button className="button primary" onClick={() => setTab("analyses")}>＋ New analysis</button>}
      />
      <div className="metric-grid">
        <Metric label="Files analyzed" value={number(history.length)} foot="In this session" />
        <Metric label="Transactions scanned" value={number(history.reduce((sum, item) => sum + item.rows, 0))} foot="Across your analyses" />
        <Metric label="Flagged for review" value={number(history.reduce((sum, item) => sum + item.flagged, 0))} foot="Model estimates" tone="red" />
        <Metric
          label="Model status"
          value={latest ? "Ready" : "Not trained"}
          foot={latest ? "Available for new files" : "Upload labeled history to begin"}
          tone={latest ? "green" : "neutral"}
        />
      </div>

      <div className="grid-two overview-panels">
        <section className="panel">
          <PanelTitle
            title="Recent analyses"
            action={<button className="text-button" onClick={() => setTab("reports")}>View history →</button>}
          />
          {history.length
            ? <AnalysisList items={history.slice(0, 4)} />
            : <EmptyState
                title="No analyses yet"
                text="Upload a labeled transaction CSV to train and evaluate your first model."
                action={<button className="button primary" onClick={() => setTab("analyses")}>Go to analyses</button>}
              />}
        </section>

        <section className="panel privacy-panel">
          <div className="privacy-icon">⌑</div>
          <h2>Keep your data in context</h2>
          <p>This prototype processes CSVs in the local Flask service. Files are not saved to disk, and the trained model stays in memory until the server restarts.</p>
          <div className="privacy-tag">Local project workspace</div>
        </section>
      </div>

      {latest && <ResultsPanel
        result={currentData}
        transactions={transactions}
        threshold={threshold}
        setThreshold={(value, commit = true) => {
          if (commit) commitThreshold(value);
          else setThreshold(value);
        }}
        maxBar={maxBar}
        onExport={downloadCsv}
        isEvaluation={isEvaluation}
      />}
    </>;
  }

  function renderAnalyses() {
    return <>
      <PageHeading
        title="Analyses"
        subtitle="Train on labeled transaction history or score a new CSV with your trained model."
      />

      <div className="mode-switch" role="tablist" aria-label="Analysis type">
        <button
          role="tab"
          aria-selected={mode === "train"}
          className={mode === "train" ? "selected" : ""}
          onClick={() => {
            setMode("train");
            setFile(null);
            setInspection(null);
            setResult(null);
            setError("");
          }}
        >
          Train &amp; evaluate
        </button>
        <button
          role="tab"
          aria-selected={mode === "score"}
          className={mode === "score" ? "selected" : ""}
          onClick={() => {
            setMode("score");
            setFile(null);
            setInspection(null);
            setResult(null);
            setError("");
          }}
        >
          Score new transactions
        </button>
      </div>

      <form className="upload-panel" onSubmit={submitUpload}>
        <div className="upload-copy">
          <span className="step">{mode === "train" ? "01" : "02"}</span>
          <div>
            <h2>{mode === "train" ? "Upload labeled transaction history" : "Upload transactions to score"}</h2>
            <p>
              {mode === "train"
                ? "Your CSV needs a binary fraud label column, such as Class, is_fraud, or label."
                : "Use transaction feature columns that match the dataset used to train the current model."}
            </p>
          </div>
        </div>

        <div
          className={`dropzone ${dragging ? "dragging" : ""}`}
          onDragOver={(event) => {
            event.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={(event) => {
            event.preventDefault();
            setDragging(false);
            selectFile(event.dataTransfer.files?.[0]);
          }}
        >
          <input
            ref={inputRef}
            type="file"
            accept=".csv,.csv.gz,.zip,text/csv,application/gzip,application/zip"
            hidden
            onChange={(event) => selectFile(event.target.files?.[0])}
          />
          <div className="upload-icon">↑</div>
          <div>
            <strong>{file ? file.name : "Drop your CSV here"}</strong>
            <span>
              {file
                ? `${(file.size / 1024 / 1024).toFixed(2)} MB · ${needsCompression ? "compress before upload" : "ready to inspect"}`
                : "CSV, GZIP, or ZIP · up to 100 MB"}
            </span>
          </div>
          <button type="button" className="button" onClick={() => inputRef.current?.click()}>
            {file ? "Choose another" : "Browse files"}
          </button>
        </div>

        <div className="info-message">
          <strong>Free Render testing guideline:</strong> Keep datasets at or below {number(RECOMMENDED_MAX_ROWS)} rows and {RECOMMENDED_MAX_UPLOAD_BYTES / 1024 / 1024} MB per upload. Actual memory use also depends on the dataset’s columns and data types.
        </div>

        {file && (
          file.size > RECOMMENDED_MAX_UPLOAD_BYTES ||
          (inspection?.rowCount || 0) > RECOMMENDED_MAX_ROWS
        ) && (
          <div role="alert" className="error-message">
            This file is above the recommended free-tier size. It may run out of memory during training or scoring.
          </div>
        )}

        {file?.name.toLowerCase().endsWith(".csv") && (
          <div className="compress-row">
            <div>
              <strong>CSV compressor</strong>
              <span>
                {needsCompression
                  ? "This file is over 100 MB. Compress it in your browser to upload it."
                  : "Compress locally before sending if you want a smaller upload."}
              </span>
            </div>
            <button type="button" className="button" onClick={compressSelectedCsv} disabled={busy}>
              {busy && needsCompression
                ? <><span className="spinner" /> Compressing…</>
                : "Compress CSV to GZIP"}
            </button>
          </div>
        )}

        {inspection && (
          <div className="inspection">
            <div className="inspection-top">
              <div>
                <strong>{number(inspection.rowCount)} rows</strong>
                <span> · {inspection.columnCount} columns detected</span>
              </div>
              <span className="ready-dot">✓ CSV readable</span>
            </div>

            <div className="column-chips">
              {inspection.columns.slice(0, 9).map((column) => <span key={column}>{column}</span>)}
              {inspection.columns.length > 9 && <span>+{inspection.columns.length - 9} more</span>}
            </div>

            {mode === "train" && (
              <label className="field-label">
                Fraud label column
                <select value={target} onChange={(event) => setTarget(event.target.value)}>
                  <option value="">Choose target column…</option>
                  {inspection.targetCandidates.map((column) => (
                    <option key={column} value={column}>
                      {column}{column === inspection.targetSuggestion ? " (suggested)" : ""}
                    </option>
                  ))}
                </select>
              </label>
            )}
          </div>
        )}

        {error && <div role="alert" className="error-message">{error}</div>}

        {mode === "score" && !modelReady && (
          <div className="info-message">
            Train a model first using <strong>Train &amp; evaluate</strong> and a CSV with fraud labels. The model clears when Flask restarts.
          </div>
        )}

        <div className="form-footer">
          <span className="small-note">
            {mode === "train"
              ? "We use a stratified holdout to report performance on unseen rows."
              : `Current review threshold: ${percent(threshold)}.`}
          </span>
          <button
            className="button primary"
            disabled={
              busy ||
              !file ||
              needsCompression ||
              file.size > MAX_UPLOAD_BYTES ||
              (mode === "score" && !modelReady)
            }
          >
            {busy
              ? <><span className="spinner" /> {needsCompression ? "Compressing…" : inspection ? "Processing…" : "Reading CSV…"}</>
              : mode === "train" ? "Train and evaluate →" : "Score transactions →"}
          </button>
        </div>
      </form>

      {result && <ResultsPanel
        result={currentData}
        transactions={transactions}
        threshold={threshold}
        setThreshold={(value, commit = true) => {
          if (commit) commitThreshold(value);
          else setThreshold(value);
        }}
        maxBar={maxBar}
        onExport={downloadCsv}
        isEvaluation={isEvaluation}
      />}
    </>;
  }

  function renderReports() {
    return <>
      <PageHeading title="Reports" subtitle="Review uploads and outcomes from this app session." />
      <section className="panel report-panel">
        <PanelTitle
          title="Analysis history"
          action={<span className="muted">{history.length} {history.length === 1 ? "file" : "files"}</span>}
        />
        {error && <div role="alert" className="error-message">{error}</div>}
        {history.length
          ? <AnalysisList items={history} detailed onDelete={removeReport} />
          : <EmptyState
              title="Your history will appear here"
              text="Run a labeled dataset evaluation or score a new transactions file."
              action={<button className="button primary" onClick={() => setTab("analyses")}>Start an analysis</button>}
            />}
      </section>
      <p className="disclaimer">
        Delete removes a report from analysis history. Uploaded CSV files are processed in memory and are not stored by this app.
      </p>
    </>;
  }

  function renderSettings() {
    return <>
      <PageHeading title="Settings" subtitle="Configure the fraud scoring review threshold for this session." />
      <section className="panel settings-panel">
        <PanelTitle
          title="Scoring preferences"
          action={
            <span className={`connection ${apiReady ? "online" : "offline"}`}>
              <i />{apiReady ? "API connected" : "API unavailable"}
            </span>
          }
        />
        <div className="setting-row">
          <div>
            <strong>Review threshold</strong>
            <p>Transactions scoring above this probability are flagged for review. Adjust it based on the tradeoff between catching fraud and false alerts.</p>
          </div>
          <span className="threshold-badge">{percent(threshold)}</span>
        </div>
        <div className="threshold-control">
          <input
            type="range"
            min="0.05"
            max="0.95"
            step="0.01"
            value={threshold}
            onChange={(event) => setThreshold(Number(event.target.value))}
            onPointerUp={(event) => commitThreshold(Number(event.currentTarget.value))}
            onKeyUp={(event) => commitThreshold(Number(event.currentTarget.value))}
            aria-label="Fraud review threshold"
          />
          <div className="range-labels">
            <span>More alerts · 5%</span>
            <span>Fewer alerts · 95%</span>
          </div>
        </div>
        <div className="setting-note">
          <span>i</span>
          <p>Changing the threshold changes which transactions are flagged. The underlying model stays the same. The prototype keeps the model in memory and does not persist data between server restarts.</p>
        </div>
      </section>

      <section className="panel section-gap">
        <PanelTitle title="Model details" />
        <div className="setting-row">
          <div>
            <strong>Estimator</strong>
            <p>Scikit-learn logistic regression with class weighting for imbalanced fraud labels.</p>
          </div>
          <span className="soft-tag">Supervised</span>
        </div>
        <div className="setting-row">
          <div>
            <strong>Evaluation split</strong>
            <p>Stratified 80/20 train and holdout split. Reported metrics use holdout rows.</p>
          </div>
          <span className="soft-tag">Random seed 42</span>
        </div>
      </section>
    </>;
  }

  const pages = {
    overview: renderOverview,
    analyses: renderAnalyses,
    reports: renderReports,
    settings: renderSettings,
  };

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand"><span className="brand-mark">F</span><span>FraudLens</span></div>
        <div className="nav-label">Workspace</div>
        <nav aria-label="Main navigation">
          {navItems.slice(0, 3).map((item) => (
            <NavButton key={item.id} item={item} active={tab === item.id} onClick={() => setTab(item.id)} />
          ))}
          <div className="nav-label manage-label">Manage</div>
          <NavButton item={navItems[3]} active={tab === "settings"} onClick={() => setTab("settings")} />
        </nav>
        <div className="sidebar-bottom">
          <div className="secure-icon">⌑</div>
          <div><strong>Private workspace</strong><span>Files are processed locally</span></div>
        </div>
      </aside>

      <main className="main">
        <header className="topbar">
          <div className="crumb">Workspace <span>/</span> <strong>{navItems.find((item) => item.id === tab)?.label}</strong></div>
          <div className="top-actions">
            <span className={`connection ${apiReady ? "online" : "offline"}`}><i />{apiReady ? "API online" : "Start Flask API"}</span>
            <div className="user-avatar">DW</div>
          </div>
        </header>
        <div className="page-content">{pages[tab]()}</div>
        <footer className="app-footer">
          <span>FraudLens prototype</span>
          <span>Predictions help prioritize review; they do not confirm fraud.</span>
        </footer>
      </main>
    </div>
  );
}

function NavButton({ item, active, onClick }) {
  return (
    <button
      type="button"
      className={`nav-button ${active ? "active" : ""}`}
      aria-current={active ? "page" : undefined}
      onClick={onClick}
    >
      <span className="nav-icon">{item.icon}</span>
      {item.label}
    </button>
  );
}

function PageHeading({ title, subtitle, action }) {
  return (
    <div className="page-heading">
      <div>
        <h1>{title}</h1>
        <p>{subtitle}</p>
      </div>
      {action}
    </div>
  );
}

function Metric({ label, value, foot, tone = "neutral" }) {
  return (
    <section className="metric-card">
      <div className="metric-label">{label}</div>
      <div className={`metric-value ${tone}`}>{value}</div>
      <div className="metric-foot">{foot}</div>
    </section>
  );
}

function PanelTitle({ title, action }) {
  return (
    <div className="panel-title">
      <h2>{title}</h2>
      {action}
    </div>
  );
}

function EmptyState({ title, text, action }) {
  return (
    <div className="empty-state">
      <span className="empty-icon">↗</span>
      <strong>{title}</strong>
      <p>{text}</p>
      {action}
    </div>
  );
}

function AnalysisList({ items, detailed = false, onDelete }) {
  return (
    <div className="analysis-list">
      {items.map((item, index) => (
        <div className="analysis-row" key={item.id || `${item.filename}-${index}`}>
          <span className="file-badge">CSV</span>
          <div className="analysis-name">
            <strong>{item.filename}</strong>
            <span>{number(item.rows)} rows {detailed && ` · ${number(item.flagged)} flagged`}</span>
          </div>
          <span className={`status-pill ${item.kind === "evaluation" ? "complete" : "scored"}`}>{item.status}</span>
          {onDelete
            ? <button
                type="button"
                className="delete-report-button"
                onClick={() => onDelete(item)}
                aria-label={`Delete report for ${item.filename}`}
                title="Delete report"
              >
                Delete
              </button>
            : <span className="row-chevron">›</span>}
        </div>
      ))}
    </div>
  );
}

function ResultsPanel({ result, transactions, threshold, setThreshold, maxBar, onExport, isEvaluation }) {
  const [page, setPage] = useState(1);
  const pageSize = 10;
  const pageCount = Math.max(1, Math.ceil(transactions.length / pageSize));
  const pageStart = (page - 1) * pageSize;
  const pageTransactions = transactions.slice(pageStart, pageStart + pageSize);
  const hasTransactionId = transactions.some((row) => row.transactionId != null && row.transactionId !== "");

  useEffect(() => setPage(1), [transactions]);

  if (!result) return null;

  const metrics = result.metrics;
  const flagged = metrics ? metrics.flaggedCount : result.flaggedCount;

  return (
    <section className="results-section">
      <div className="results-header">
        <div>
          <div className="eyebrow">{isEvaluation ? "HOLDOUT EVALUATION" : "SCORING COMPLETE"}</div>
          <h2>{result.filename || "Transaction results"}</h2>
          <p>
            {number(result.rowCount)} rows · {number(result.featureCount)} model features
            {result.targetColumn ? ` · label: ${result.targetColumn}` : ""}
          </p>
        </div>
        <button className="button" onClick={onExport} disabled={!transactions.length}>Export visible rows</button>
      </div>

      {metrics && (
        <div className="metric-grid result-metrics">
          <Metric label="Flagged for review" value={number(flagged)} foot={`${percent(flagged / Math.max(metrics.rowCount, 1))} of holdout rows`} tone="red" />
          <Metric label="Precision" value={percent(metrics.precision)} foot="Flagged rows that were fraud" />
          <Metric label="Recall" value={percent(metrics.recall)} foot="Fraud found in the holdout" />
          <Metric label="False positive rate" value={percent(metrics.falsePositiveRate)} foot="Legitimate rows flagged" />
        </div>
      )}

      {!metrics && (
        <div className="metric-grid result-metrics">
          <Metric label="Flagged for review" value={number(flagged)} foot={`${percent(flagged / Math.max(result.rowCount, 1))} of uploaded rows`} tone="red" />
          <Metric label="High risk" value={number(result.distribution?.high)} foot="Score ≥ 0.80" />
          <Metric label="Review" value={number(result.distribution?.review)} foot="Above selected threshold" />
          <Metric label="Low risk" value={number(result.distribution?.low)} foot="Below threshold" />
        </div>
      )}

      <div className="grid-two result-panels">
        <section className="panel">
          <PanelTitle title="Risk distribution" action={<span className="muted">{number(result.rowCount)} transactions</span>} />
          <RiskBar label="High risk" value={result.distribution?.high || 0} total={maxBar} tone="high" />
          <RiskBar label="Review" value={result.distribution?.review || 0} total={maxBar} tone="review" />
          <RiskBar label="Low risk" value={result.distribution?.low || 0} total={maxBar} tone="low" />
          {metrics && (
            <div className="ranking-metrics">
              <span>Average precision <strong>{percent(metrics.averagePrecision)}</strong></span>
              <span>ROC AUC <strong>{percent(metrics.rocAuc)}</strong></span>
            </div>
          )}
        </section>

        <section className="panel threshold-panel">
          <PanelTitle title="Decision threshold" action={<strong className="threshold-badge">{percent(threshold)}</strong>} />
          <p>Raise the threshold to reduce alerts. Lower it to catch more potential fraud, with more false positives.</p>
          <input
            type="range"
            min="0.05"
            max="0.95"
            step="0.01"
            value={threshold}
            onChange={(event) => setThreshold(Number(event.target.value), false)}
            onPointerUp={(event) => setThreshold(Number(event.currentTarget.value))}
            onKeyUp={(event) => setThreshold(Number(event.currentTarget.value))}
            aria-label="Decision threshold"
          />
          <div className="range-labels"><span>More alerts</span><span>Fewer alerts</span></div>
          <div className="threshold-count"><span>Flagged at this threshold</span><strong>{number(flagged)}</strong></div>
        </section>
      </div>

      <section className="panel transaction-panel">
        <PanelTitle
          title="Transactions flagged for review"
          action={<span className="muted">{number(transactions.length)} flagged rows</span>}
        />
        <div className="table-scroll">
          <table>
            <thead>
              <tr>
                <th>{hasTransactionId ? "Transaction ID" : "Source row"}</th>
                <th>Time</th>
                <th>Amount</th>
                <th>Fraud score</th>
                <th>Risk</th>
                {isEvaluation && <th>Actual label</th>}
              </tr>
            </thead>
            <tbody>
              {transactions.length
                ? pageTransactions.map((row) => (
                    <tr key={row.row}>
                      <td>
                        <strong>{row.transactionId || `Row ${row.row}`}</strong>
                        {hasTransactionId && <small>CSV row {row.row}</small>}
                      </td>
                      <td>{row.time || "—"}</td>
                      <td>{money(row.amount)}</td>
                      <td><strong className="score">{percent(row.score)}</strong></td>
                      <td><span className={`risk-pill ${row.risk.toLowerCase()}`}>{row.risk}</span></td>
                      {isEvaluation && (
                        <td>
                          <span className={row.actualFraud ? "actual-fraud" : "actual-safe"}>
                            {row.actualFraud ? "Fraud" : "Legitimate"}
                          </span>
                        </td>
                      )}
                    </tr>
                  ))
                : <tr><td colSpan={isEvaluation ? 6 : 5}>No transactions exceed this threshold.</td></tr>}
            </tbody>
          </table>
        </div>

        {transactions.length > 0 && (
          <div className="pagination" aria-label="Flagged transaction pages">
            <span aria-live="polite">
              Showing {pageStart + 1}–{Math.min(pageStart + pageSize, transactions.length)} of {number(transactions.length)}
            </span>
            <div className="pagination-controls">
              <button
                type="button"
                className="page-button"
                onClick={() => setPage((current) => Math.max(1, current - 1))}
                disabled={page === 1}
                aria-label="Previous page"
              >
                ← Previous
              </button>
              <span>Page {page} of {pageCount}</span>
              <button
                type="button"
                className="page-button"
                onClick={() => setPage((current) => Math.min(pageCount, current + 1))}
                disabled={page === pageCount}
                aria-label="Next page"
              >
                Next →
              </button>
            </div>
          </div>
        )}

        <div className="table-note">
          Showing up to 100 highest-scoring flagged rows. A model risk score supports review but does not confirm fraud.
        </div>
      </section>
    </section>
  );
}

function RiskBar({ label, value, total, tone }) {
  return (
    <div className="risk-bar-row">
      <div className="risk-bar-label">
        <span className={`risk-dot ${tone}`} />
        {label}
        <strong>{number(value)}</strong>
      </div>
      <div className="risk-track">
        <span className={tone} style={{ width: `${Math.max(1, (value / total) * 100)}%` }} />
      </div>
    </div>
  );
}

export default App;