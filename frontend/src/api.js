const API = import.meta.env.VITE_API_URL || "http://127.0.0.1:5000/api";

async function readResponse(response) {
  const body = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(body.error || "The request could not be completed.");
  return body;
}

export async function inspectCsv(file) {
  const form = new FormData();
  form.append("file", file);
  return readResponse(await fetch(`${API}/inspect`, { method: "POST", body: form }));
}

export async function analyzeCsv(file, target) {
  const form = new FormData();
  form.append("file", file);
  if (target) form.append("target_column", target);
  return readResponse(await fetch(`${API}/analyze`, { method: "POST", body: form }));
}

export async function scoreCsv(file, threshold, record = true) {
  const form = new FormData();
  form.append("file", file);
  form.append("threshold", String(threshold));
  form.append("record", String(record));
  return readResponse(await fetch(`${API}/score`, { method: "POST", body: form }));
}

export async function updateThreshold(threshold) {
  return readResponse(await fetch(`${API}/threshold`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ threshold }),
  }));
}

export async function health() {
  return readResponse(await fetch(`${API}/health`));
}

export async function getHistory() {
  return readResponse(await fetch(`${API}/history`));
}

export async function deleteHistoryRun(runId) {
  return readResponse(await fetch(`${API}/history/${encodeURIComponent(runId)}`, { method: "DELETE" }));
}

