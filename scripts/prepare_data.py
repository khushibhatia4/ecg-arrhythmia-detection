"""Convenience entrypoint: download MIT-BIH and build the processed splits.

    uv run python scripts/prepare_data.py
"""

from ecg.data import build_dataset, download

if __name__ == "__main__":
    download()
    build_dataset()
