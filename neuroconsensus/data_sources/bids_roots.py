"""Resolve the BIDS tree inside a pinned Pennsieve release without altering raw files."""
from pathlib import Path


def pennsieve_bids_root(source: Path) -> Path:
    candidates = [
        source,
        source / "files" / "DATA",
        source / "Pennsieve-dataset-530-version-1" / "files" / "DATA",
    ]
    matches = [path for path in candidates if (path / "participants.tsv").is_file()
               and (path / "annotations.tsv").is_file()]
    if len(matches) != 1:
        raise ValueError(f"expected one Pennsieve BIDS DATA root under {source}; found {len(matches)}")
    return matches[0]
