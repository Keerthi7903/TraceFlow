"""
download_dataset.py

Download a ZIP dataset from a URL and extract it to a destination folder.

Usage:
    python download_dataset.py --url "https://..." --out data/raw
If no URL provided, uses the Dropbox URL that was used earlier in this repo.
"""
import argparse
import os
import sys
import requests
from zipfile import ZipFile
from pathlib import Path
from tqdm import tqdm

DEFAULT_URL = "http://dl.dropboxusercontent.com/scl/fi/2j7nx8y3jbyypdm7r100f/dataset.zip?rlkey=veu69cngj0els6emgp549r06u&dl=0"

def download(url: str, dest: Path, chunk_size: int = 1024 * 1024) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    filename = dest / "dataset.zip"
    with requests.get(url, stream=True) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        with open(filename, "wb") as f, tqdm(total=total, unit='B', unit_scale=True, desc="Downloading") as pbar:
            for chunk in r.iter_content(chunk_size=chunk_size):
                if chunk:
                    f.write(chunk)
                    pbar.update(len(chunk))
    return filename

def extract(zip_path: Path, extract_to: Path):
    with ZipFile(zip_path, "r") as z:
        z.extractall(path=extract_to)

def main():
    parser = argparse.ArgumentParser(description="Download and extract dataset zip")
    parser.add_argument("--url", type=str, default=DEFAULT_URL, help="Download URL for dataset zip")
    parser.add_argument("--out", type=str, default="data/raw", help="Output directory for extracted data")
    args = parser.parse_args()

    out_path = Path(args.out).resolve()
    try:
        zip_file = download(args.url, out_path)
        extract(zip_file, out_path)
        zip_file.unlink(missing_ok=True)
        print(f"Downloaded and extracted dataset to: {out_path}")
    except Exception as e:
        print("Download or extraction failed:", e)
        sys.exit(1)

if __name__ == "__main__":
    main()