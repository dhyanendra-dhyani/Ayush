"""
load_data_kaggle.py — Download / load the AyurGenixAI dataset.
Tries Kaggle API first, then falls back to local CSV path.
"""

import os
import sys
import glob
import zipfile
import pandas as pd


KAGGLE_SLUG = "kagglekirti123/ayurgenixai-ayurvedic-dataset"
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


def _try_kaggle_download() -> str | None:
    """Attempt download via kaggle CLI. Returns csv path or None."""
    try:
        import kaggle  # noqa: F401
        os.makedirs(DATA_DIR, exist_ok=True)
        os.system(f'kaggle datasets download -d {KAGGLE_SLUG} -p "{DATA_DIR}" --unzip --force')
        csvs = glob.glob(os.path.join(DATA_DIR, "*.csv"))
        if csvs:
            return csvs[0]
    except Exception:
        pass
    return None


def _find_local_csv() -> str | None:
    """Search common locations for the CSV."""
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    search_dirs = [
        project_root,
        os.path.join(project_root, "data"),
        os.path.dirname(project_root),  # parent dir
    ]
    for d in search_dirs:
        if not os.path.isdir(d):
            continue
        for f in os.listdir(d):
            if f.lower().endswith(".csv") and "ayur" in f.lower():
                return os.path.join(d, f)
        # Check for zip files
        for f in os.listdir(d):
            if f.lower().endswith(".zip") and "ayur" in f.lower():
                zip_path = os.path.join(d, f)
                with zipfile.ZipFile(zip_path, 'r') as z:
                    z.extractall(d)
                for ef in os.listdir(d):
                    if ef.lower().endswith(".csv") and "ayur" in ef.lower():
                        return os.path.join(d, ef)
    return None


def load_dataset(csv_path: str | None = None) -> pd.DataFrame:
    """
    Load the AyurGenixAI dataset.
    Priority: explicit path > Kaggle API > local search > interactive prompt.
    """
    path = csv_path

    if path and os.path.isfile(path):
        print(f"[DATA] Using provided path: {path}")
    else:
        print("[DATA] Trying Kaggle API download...")
        path = _try_kaggle_download()

    if not path:
        print("[DATA] Kaggle API unavailable. Searching locally...")
        path = _find_local_csv()

    if not path:
        path = input("[DATA] Enter full path to AyurGenixAI CSV: ").strip().strip('"')
        if not os.path.isfile(path):
            print(f"[ERROR] File not found: {path}")
            sys.exit(1)

    df = pd.read_csv(path)
    print(f"\n{'='*60}")
    print(f"[DATA] Loaded: {path}")
    print(f"[DATA] Shape : {df.shape[0]} rows × {df.shape[1]} columns")
    print(f"\n[DATA] Columns:\n  {list(df.columns)}")
    print(f"\n[DATA] Missing values:\n{df.isnull().sum().to_string()}")
    print(f"\n[DATA] Unique counts:")
    for c in df.columns:
        print(f"  {c}: {df[c].nunique()}")
    print(f"{'='*60}\n")
    return df


if __name__ == "__main__":
    df = load_dataset()
    print(df.head())
