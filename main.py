
from __future__ import annotations

import io
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse


BASE_DIR = Path(__file__).parent
INDEX_FILE = BASE_DIR / "templates" / "index.html"

MAX_UPLOAD_BYTES = 25 * 1024 * 1024   # 25 MB
HIST_BINS = 20
SAMPLE_ROWS = 600                      # rows sent to the browser for scatter plots
MAX_CORR_COLUMNS = 25                  # keeps the heatmap readable
PREVIEW_ROWS = 10

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
log = logging.getLogger("datascope")

app = FastAPI(title="DataScope API", version="2.0.0")
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)


def num(value: Any, digits: int = 4) -> float | None:
    """Return a JSON-safe float (NaN / inf / non-numbers become None)."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return round(v, digits) if np.isfinite(v) else None


def kind_of(s: pd.Series) -> str:
    if pd.api.types.is_bool_dtype(s):
        return "boolean"
    if pd.api.types.is_numeric_dtype(s):
        return "numeric"
    if pd.api.types.is_datetime64_any_dtype(s):
        return "datetime"
    return "categorical"


def to_records(frame: pd.DataFrame) -> list[list[Any]]:
    """DataFrame -> list of rows with NaN/inf replaced by None."""
    safe = frame.replace([np.inf, -np.inf], np.nan).astype(object)
    return safe.where(frame.notna(), None).values.tolist()


async def load_csv(file: UploadFile) -> pd.DataFrame:
    """Validate and parse the upload. Raises friendly HTTP errors."""
    if not (file.filename or "").lower().endswith(".csv"):
        raise HTTPException(400, "Please upload a file that ends in .csv.")
    raw = await file.read()
    if not raw:
        raise HTTPException(400, "The file is empty.")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "File is larger than 25 MB.")

    df = None
    for encoding in ("utf-8-sig", "latin-1"):
        try:
            # sep=None lets pandas detect commas, semicolons, tabs...
            df = pd.read_csv(io.BytesIO(raw), encoding=encoding, sep=None, engine="python")
            break
        except UnicodeDecodeError:
            continue
        except (pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
            raise HTTPException(400, f"Could not parse the CSV: {exc}") from exc
    if df is None or df.empty:
        raise HTTPException(400, "The CSV has no data rows.")
    df.columns = [str(c).strip() for c in df.columns]
    return df


def profile_column(s: pd.Series, n_rows: int) -> dict[str, Any]:
    kind = kind_of(s)
    missing = int(s.isna().sum())
    unique = int(s.nunique(dropna=True))
    out: dict[str, Any] = {
        "name": str(s.name),
        "kind": kind,
        "dtype": str(s.dtype),
        "missing": missing,
        "missing_pct": num(missing / n_rows * 100, 2),
        "unique": unique,
        "constant": unique <= 1,
    }

    if kind == "numeric":
        x = s.replace([np.inf, -np.inf], np.nan).dropna().astype(float)
        if not x.empty:
            q1, median, q3 = x.quantile([0.25, 0.5, 0.75])
            iqr = q3 - q1
            outliers = int(((x < q1 - 1.5 * iqr) | (x > q3 + 1.5 * iqr)).sum()) if iqr > 0 else 0
            counts, edges = np.histogram(x, bins=max(1, min(HIST_BINS, unique)))
            out.update(
                mean=num(x.mean()), std=num(x.std()), min=num(x.min()), q1=num(q1),
                median=num(median), q3=num(q3), max=num(x.max()), skew=num(x.skew(), 2),
                outliers=outliers, outlier_pct=num(outliers / len(x) * 100, 2),
                hist={"edges": [num(e) for e in edges], "counts": counts.tolist()},
            )
    else:
        present = s.dropna().astype(str)
        top = present.value_counts().head(10)
        out["top"] = [{"label": k, "count": int(v)} for k, v in top.items()]
        out["top_share"] = num(top.iloc[0] / len(present) * 100, 1) if len(present) else None
    return out


def correlation_block(df: pd.DataFrame) -> dict[str, Any] | None:
    numeric = df.select_dtypes(include="number").iloc[:, :MAX_CORR_COLUMNS]
    numeric = numeric.loc[:, numeric.nunique() > 1]
    if numeric.shape[1] < 2:
        return None

    corr = numeric.corr()
    names = list(corr.columns)
    pairs = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            r = num(corr.iloc[i, j], 3)
            if r is not None:
                pairs.append({"a": names[i], "b": names[j], "r": r})
    pairs.sort(key=lambda p: abs(p["r"]), reverse=True)

    sample = numeric.sample(min(len(numeric), SAMPLE_ROWS), random_state=0)
    return {
        "columns": names,
        "matrix": [[num(v, 3) for v in row] for row in corr.values],
        "pairs": pairs[:10],
        "sample": {"columns": names, "rows": to_records(sample)},
    }


def quality_score(overview: dict, cols: list[dict]) -> int:
    """0-100 score: penalises missing data, duplicates, constants and outliers."""
    dup_pct = overview["duplicate_rows"] / overview["rows"] * 100
    constants = sum(c["constant"] for c in cols)
    noisy = sum(1 for c in cols if (c.get("outlier_pct") or 0) > 5)
    penalty = (
        min(40, 100 - overview["completeness"])
        + min(20, dup_pct * 2)
        + min(20, constants * 5)
        + min(20, noisy * 5)
    )
    return max(0, round(100 - penalty))


def build_insights(overview: dict, cols: list[dict], corr: dict | None) -> list[dict]:
    notes: list[dict] = []
    add = lambda level, text: notes.append({"level": level, "text": text})

    if overview["completeness"] >= 99.5 and not overview["duplicate_rows"]:
        add("good", "No missing values or duplicate rows. This file is clean.")
    for c in cols:
        if (c["missing_pct"] or 0) >= 30:
            add("warn", f"{c['name']} is {c['missing_pct']}% empty. Consider dropping it or filling the gaps.")
        elif c["missing"]:
            add("info", f"{c['name']} has {c['missing']} empty values ({c['missing_pct']}%).")
    if overview["duplicate_rows"]:
        add("warn", f"{overview['duplicate_rows']} duplicate rows found. Remove them before training a model.")
    for c in cols:
        if c["constant"]:
            add("warn", f"{c['name']} has a single value, so it carries no information.")
        if c["kind"] == "numeric" and (c.get("outlier_pct") or 0) > 5:
            add("warn", f"{c['name']} has {c['outliers']} outliers ({c['outlier_pct']}%).")
        if c["kind"] == "numeric" and abs(c.get("skew") or 0) > 1.5:
            add("info", f"{c['name']} is strongly skewed (skew {c['skew']}). A log transform may help.")
        if c["kind"] == "categorical" and c["unique"] > 0.9 * overview["rows"] and overview["rows"] > 20:
            add("info", f"{c['name']} is almost unique per row. It looks like an ID or free text.")
    if corr and corr["pairs"]:
        p = corr["pairs"][0]
        if abs(p["r"]) >= 0.7:
            add("info", f"{p['a']} and {p['b']} are strongly correlated (r = {p['r']}).")
    return notes[:12]



@app.get("/", include_in_schema=False)
def home():
    if not INDEX_FILE.exists():
        raise HTTPException(500, f"Missing front-end file: {INDEX_FILE}")
    return FileResponse(INDEX_FILE)


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.post("/api/analyze")
async def analyze(file: UploadFile = File(...)):
    """Profile an uploaded CSV in a single pass."""
    df = await load_csv(file)
    n_rows, n_cols = df.shape
    log.info("Analyzing %s (%d rows x %d cols)", file.filename, n_rows, n_cols)

    columns = [profile_column(df[c], n_rows) for c in df.columns]
    missing_cells = int(df.isna().sum().sum())
    kinds = pd.Series([c["kind"] for c in columns]).value_counts().to_dict()

    overview = {
        "rows": n_rows,
        "columns": n_cols,
        "missing_cells": missing_cells,
        "completeness": num(100 - missing_cells / (n_rows * n_cols) * 100, 2),
        "duplicate_rows": int(df.duplicated().sum()),
        "memory_kb": num(df.memory_usage(deep=True).sum() / 1024, 1),
        "kinds": {k: int(v) for k, v in kinds.items()},
    }
    corr = correlation_block(df)

    return {
        "filename": file.filename,
        "overview": overview,
        "quality_score": quality_score(overview, columns),
        "insights": build_insights(overview, columns, corr),
        "columns": columns,
        "correlation": corr,
        "preview": {"columns": list(df.columns), "rows": to_records(df.head(PREVIEW_ROWS))},
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", reload=True)