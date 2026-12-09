export const BASE_URL = "http://127.0.0.1:8000";

/** Fetch JSON from the backend. Throws Error(message) with the server's `detail` when it fails. */
export async function api(path, options = {}) {
  let response;
  try {
    response = await fetch(`${BASE_URL}${path}`, options);
  } catch {
    throw new Error("Could not connect to the backend. Is it running?");
  }

  let data = null;
  try {
    data = await response.json();
  } catch {
    /* empty or non-JSON body */
  }

  if (!response.ok) {
    const detail = data?.detail;
    throw new Error(
      typeof detail === "string" ? detail : `Request failed (${response.status}).`
    );
  }
  return data;
}

export const post = (path, body) =>
  api(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });

export const postForm = (path, form) => api(path, { method: "POST", body: form });

export const pct = (v, digits = 1) =>
  v === null || v === undefined ? "—" : `${(v * 100).toFixed(digits)}%`;

export const titleCase = (s) =>
  s ? s.replace(/_/g, " ").replace(/^./, (c) => c.toUpperCase()) : "";
