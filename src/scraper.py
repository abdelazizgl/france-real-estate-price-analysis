from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import List, Optional, Tuple

import pandas as pd
import requests
from bs4 import BeautifulSoup

from .config import DVF_INDEX_URL, RAW_DIR, DEFAULT_MAX_ROWS
from .utils import ensure_dirs, safe_filename

@dataclass
class DVFChoice:
    year: str
    department: str  # e.g. "75", "33", "2A" (if present)
    url: str

    @property
    def source_index_url(self) -> str:
        return self.url.rsplit("/", 1)[0] + "/"

def _get_html(url: str, timeout: int = 30) -> BeautifulSoup:
    r = requests.get(url, timeout=timeout, headers={"User-Agent": "Mozilla/5.0"})
    r.raise_for_status()
    return BeautifulSoup(r.text, "lxml")

def list_years() -> List[str]:
    """
    Scrape the public index to list available years folders.
    Example index shows 2020..2025 directories. (files.data.gouv.fr)
    """
    soup = _get_html(DVF_INDEX_URL)
    years = []
    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        # links can be relative ("2025/") or absolute ("/geo-dvf/latest/csv/2025/")
        name = href.rstrip("/").split("/")[-1]
        if href.endswith("/") and name.isdigit():
            years.append(name)
    years = sorted(set(years))
    if not years:
        raise RuntimeError("No year directories found. The index format may have changed.")
    return years

def list_departments(year: str) -> List[DVFChoice]:
    """
    Scrape departements directory for a given year and return downloadable csv.gz per dept.
    URL structure (public index):
      .../2025/departements/
    """
    base = f"{DVF_INDEX_URL}{year}/departements/"
    soup = _get_html(base)

    choices: List[DVFChoice] = []
    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        if href.endswith(".csv.gz"):
            filename = href.split("/")[-1]
            dept = filename.replace(".csv.gz", "")
            url = base + filename
            choices.append(DVFChoice(year=year, department=dept, url=url))

    choices.sort(key=lambda x: x.department)
    if not choices:
        raise RuntimeError(f"No department files found for year {year}.")
    return choices

def download_csv_gz(choice: DVFChoice, timeout: int = 120) -> str:
    ensure_dirs(RAW_DIR)
    out_path = f"{RAW_DIR}/dvf_{safe_filename(choice.year)}_{safe_filename(choice.department)}.csv.gz"

    r = requests.get(choice.url, timeout=timeout, headers={"User-Agent": "Mozilla/5.0"}, stream=True)
    r.raise_for_status()
    with open(out_path, "wb") as f:
        for chunk in r.iter_content(chunk_size=1024 * 256):
            if chunk:
                f.write(chunk)
    return out_path

def load_dvf(path: str, max_rows: int = DEFAULT_MAX_ROWS) -> pd.DataFrame:
    """
    Read only first max_rows to keep the app responsive.
    The file is gzip CSV.
    """
    chunks = []
    read = 0
    for chunk in pd.read_csv(path, compression="gzip", chunksize=50_000, low_memory=False):
        chunks.append(chunk)
        read += len(chunk)
        if read >= max_rows:
            break
    return pd.concat(chunks, ignore_index=True)

def run(year: str, department: str, max_rows: int = DEFAULT_MAX_ROWS) -> Tuple[str, pd.DataFrame]:
    choices = list_departments(year)
    match = [c for c in choices if c.department.lower() == department.lower()]
    if not match:
        examples = ", ".join([c.department for c in choices[:20]])
        raise ValueError(f"Department '{department}' not found. Examples: {examples} ...")
    choice = match[0]
    path = download_csv_gz(choice)
    df = load_dvf(path, max_rows=max_rows)
    return path, df

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--year", type=str, required=True, help="e.g. 2025")
    parser.add_argument("--dept", type=str, required=True, help="e.g. 75")
    parser.add_argument("--max_rows", type=int, default=DEFAULT_MAX_ROWS)
    args = parser.parse_args()

    path, df = run(args.year, args.dept, max_rows=args.max_rows)
    print(f"Saved: {path} | rows={len(df)} cols={df.shape[1]}")

if __name__ == "__main__":
    main()
