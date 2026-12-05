"""Read raw NSS files in whatever format MoSPI ships them, and find each block.

MoSPI file names are long and not consistent between rounds, so instead of hard-coding
names we load every data file in the raw folder and identify each block by a column that
only that block has (its "signature", set in the survey config).
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from .config import SurveyConfig

log = logging.getLogger(__name__)

READERS = {
    ".csv": lambda p: pd.read_csv(p, low_memory=False),
    ".txt": lambda p: pd.read_csv(p, sep=None, engine="python"),
    ".tsv": lambda p: pd.read_csv(p, sep="\t", low_memory=False),
    ".parquet": pd.read_parquet,
    ".dta": lambda p: pd.read_stata(p, convert_categoricals=False),
    ".sav": lambda p: pd.read_spss(p, convert_categoricals=False),
    ".xlsx": pd.read_excel,
}


def normalize_id(s: pd.Series) -> pd.Series:
    """Household ids arrive as int, float or str depending on the file format.
    Make them comparable strings ('7730211011.0' -> '7730211011')."""
    return s.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)


def read_any(path: Path) -> pd.DataFrame:
    reader = READERS.get(path.suffix.lower())
    if reader is None:
        raise ValueError(f"Unsupported file type: {path}")
    df = reader(path)
    df.columns = [str(c).strip().lower() for c in df.columns]
    return df


def list_data_files(raw_dir: Path) -> list[Path]:
    files = [p for p in sorted(raw_dir.rglob("*")) if p.suffix.lower() in READERS]
    if not files:
        raise FileNotFoundError(
            f"No data files found in {raw_dir}. Put the downloaded AIDIS files there "
            "(any of: " + ", ".join(READERS) + ")."
        )
    return files


def load_blocks(cfg: SurveyConfig) -> dict[str, pd.DataFrame]:
    """Return {block_name: DataFrame} for every block in the config, Visit 1 only."""
    files = list_data_files(cfg.raw_dir)
    visit_col = cfg.keys["visit"]
    found: dict[str, list[pd.DataFrame]] = {name: [] for name in cfg.blocks}

    for path in files:
        df = read_any(path)
        matches = [n for n, spec in cfg.blocks.items() if spec["signature"].lower() in df.columns]
        if not matches:
            log.info("skip %s (no known signature column)", path.name)
            continue
        if len(matches) > 1:
            raise ValueError(f"{path.name} matches several blocks: {matches}")
        if visit_col in df.columns:
            df = df[pd.to_numeric(df[visit_col], errors="coerce") == cfg.visit]
            if df.empty:
                log.info("skip %s (no visit-%s rows)", path.name, cfg.visit)
                continue
        hh = cfg.keys["household"]
        if hh not in df.columns:
            raise KeyError(f"{path.name} has no household key column '{hh}'")
        df = df.assign(**{hh: normalize_id(df[hh])})
        log.info("%-15s <- %s (%d rows)", matches[0], path.name, len(df))
        found[matches[0]].append(df)

    missing = [n for n, dfs in found.items() if not dfs]
    if missing:
        raise FileNotFoundError(f"Could not find raw files for blocks: {missing}")
    return {n: pd.concat(dfs, ignore_index=True) for n, dfs in found.items()}


def inspect_raw(cfg: SurveyConfig) -> pd.DataFrame:
    """One row per raw file: shape, matched block, first columns. Handy for debugging."""
    rows = []
    for path in list_data_files(cfg.raw_dir):
        df = read_any(path)
        block = [n for n, s in cfg.blocks.items() if s["signature"].lower() in df.columns]
        rows.append(
            {
                "file": path.name,
                "rows": len(df),
                "cols": df.shape[1],
                "block": ",".join(block) or "-",
                "columns": ", ".join(df.columns[:12]),
            }
        )
    return pd.DataFrame(rows)
