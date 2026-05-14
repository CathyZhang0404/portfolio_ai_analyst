"""Load and validate a Robinhood-style portfolio CSV.

The CSV is expected to have these columns (case-insensitive, flexible names
are accepted):

    ticker, quantity, average_cost, current_price, market_value

Robinhood's exported "Account Summary" CSV uses slightly different column
names ("Symbol", "Shares", "Average Cost", "Last Price", "Equity"), so this
loader normalizes them before returning a clean DataFrame.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Union

import pandas as pd

# Mapping from common synonyms (lower-cased, stripped) -> canonical name.
_COLUMN_ALIASES: Mapping[str, str] = {
    "ticker": "ticker",
    "symbol": "ticker",
    "stock": "ticker",
    "instrument": "ticker",
    "quantity": "quantity",
    "qty": "quantity",
    "shares": "quantity",
    "share quantity": "quantity",
    "average_cost": "average_cost",
    "average cost": "average_cost",
    "avg_cost": "average_cost",
    "avg cost": "average_cost",
    "cost basis per share": "average_cost",
    "current_price": "current_price",
    "current price": "current_price",
    "last price": "current_price",
    "price": "current_price",
    "market_value": "market_value",
    "market value": "market_value",
    "equity": "market_value",
    "value": "market_value",
}

REQUIRED_COLUMNS: tuple[str, ...] = (
    "ticker",
    "quantity",
    "average_cost",
    "current_price",
    "market_value",
)


class PortfolioLoadError(ValueError):
    """Raised when a portfolio CSV cannot be loaded or validated."""


def _normalize_columns(columns: Iterable[str]) -> list[str]:
    """Lowercase, strip, and map synonyms to canonical column names."""
    out: list[str] = []
    for col in columns:
        key = str(col).strip().lower()
        out.append(_COLUMN_ALIASES.get(key, key))
    return out


def _coerce_numeric(series: pd.Series) -> pd.Series:
    """Strip ``$``, ``,``, parentheses, and convert to float."""
    if series.dtype.kind in {"i", "f"}:
        return series.astype(float)
    cleaned = (
        series.astype(str)
        .str.replace(",", "", regex=False)
        .str.replace("$", "", regex=False)
        .str.replace("(", "-", regex=False)
        .str.replace(")", "", regex=False)
        .str.strip()
    )
    return pd.to_numeric(cleaned, errors="coerce")


def load_portfolio(
    source: Union[str, Path, "pd.DataFrame", "io.IOBase"],  # noqa: F821
) -> pd.DataFrame:
    """Load a portfolio from a CSV path, file-like object, or DataFrame.

    Parameters
    ----------
    source
        Path to a CSV file, an open file/buffer, or an existing DataFrame.

    Returns
    -------
    pandas.DataFrame
        Columns: ``ticker``, ``quantity``, ``average_cost``,
        ``current_price``, ``market_value``, ``cost_basis``,
        ``unrealized_pl``, ``unrealized_pl_pct``, ``weight``.
    """
    if isinstance(source, pd.DataFrame):
        df = source.copy()
    else:
        try:
            df = pd.read_csv(source)
        except FileNotFoundError as exc:
            raise PortfolioLoadError(f"Portfolio CSV not found: {source}") from exc
        except pd.errors.EmptyDataError as exc:
            raise PortfolioLoadError("Portfolio CSV is empty.") from exc

    if df.empty:
        raise PortfolioLoadError("Portfolio CSV has no rows.")

    df.columns = _normalize_columns(df.columns)

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise PortfolioLoadError(
            f"Portfolio CSV missing required columns: {missing}. "
            f"Found columns: {list(df.columns)}"
        )

    df = df.loc[:, list(REQUIRED_COLUMNS)].copy()
    df["ticker"] = df["ticker"].astype(str).str.upper().str.strip()
    df = df[df["ticker"].str.len() > 0]
    if df.empty:
        raise PortfolioLoadError("Portfolio CSV has no valid ticker rows.")

    for col in ("quantity", "average_cost", "current_price", "market_value"):
        df[col] = _coerce_numeric(df[col])

    df = df.dropna(subset=["ticker", "quantity"])
    df = df[df["quantity"] > 0]
    if df.empty:
        raise PortfolioLoadError("Portfolio CSV had no positive-quantity rows.")

    # Recompute market_value when missing/zero so downstream math is safe.
    needs_mv = df["market_value"].isna() | (df["market_value"] <= 0)
    df.loc[needs_mv, "market_value"] = (
        df.loc[needs_mv, "quantity"] * df.loc[needs_mv, "current_price"]
    )

    df["cost_basis"] = df["quantity"] * df["average_cost"]
    df["unrealized_pl"] = df["market_value"] - df["cost_basis"]
    df["unrealized_pl_pct"] = (
        df["unrealized_pl"] / df["cost_basis"].replace({0: pd.NA})
    ) * 100.0

    total_mv = df["market_value"].sum()
    df["weight"] = df["market_value"] / total_mv if total_mv else 0.0

    df = df.sort_values("market_value", ascending=False).reset_index(drop=True)
    return df


def load_robinhood_snapshot(source: Union[str, Path]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load ``data/robinhood_snapshot.json`` written by ``scripts/pull_robinhood.py``.

    Returns ``(portfolio_df, account_dict)`` where ``account_dict`` holds
    ``total_equity``, ``cash``, ``options_equity``, etc., plus ``pulled_at``
    at the top level when present in the snapshot file.
    """
    path = Path(source)
    if not path.is_file():
        raise PortfolioLoadError(f"Robinhood snapshot not found: {path}")
    try:
        with path.open(encoding="utf-8") as f:
            payload = json.load(f)
    except json.JSONDecodeError as exc:
        raise PortfolioLoadError(f"Invalid snapshot JSON: {path}") from exc

    positions = payload.get("positions")
    if not positions:
        raise PortfolioLoadError("Snapshot JSON contains no positions.")

    df = pd.DataFrame(positions)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise PortfolioLoadError(
            f"Snapshot missing columns: {missing}. Found: {list(df.columns)}"
        )

    keep = list(REQUIRED_COLUMNS)
    if "name" in df.columns:
        keep = list(REQUIRED_COLUMNS) + ["name"]
    df = df.loc[:, [c for c in keep if c in df.columns]].copy()

    df["ticker"] = df["ticker"].astype(str).str.upper().str.strip()
    df = df[df["ticker"].str.len() > 0]
    if df.empty:
        raise PortfolioLoadError("Snapshot has no valid ticker rows.")

    for col in ("quantity", "average_cost", "current_price", "market_value"):
        df[col] = _coerce_numeric(df[col])

    df = df.dropna(subset=["ticker", "quantity"])
    df = df[df["quantity"] > 0]
    if df.empty:
        raise PortfolioLoadError("Snapshot had no positive-quantity rows.")

    needs_mv = df["market_value"].isna() | (df["market_value"] <= 0)
    df.loc[needs_mv, "market_value"] = (
        df.loc[needs_mv, "quantity"] * df.loc[needs_mv, "current_price"]
    )

    df["cost_basis"] = df["quantity"] * df["average_cost"]
    df["unrealized_pl"] = df["market_value"] - df["cost_basis"]
    df["unrealized_pl_pct"] = (
        df["unrealized_pl"] / df["cost_basis"].replace({0: pd.NA})
    ) * 100.0

    total_mv = df["market_value"].sum()
    df["weight"] = df["market_value"] / total_mv if total_mv else 0.0

    df = df.sort_values("market_value", ascending=False).reset_index(drop=True)

    account = dict(payload.get("account") or {})
    if payload.get("pulled_at"):
        account["pulled_at"] = payload["pulled_at"]
    return df, account


def portfolio_summary(portfolio: pd.DataFrame) -> dict:
    """Return high-level totals for a normalized portfolio DataFrame."""
    total_mv = float(portfolio["market_value"].sum())
    total_cost = float(portfolio["cost_basis"].sum())
    total_pl = total_mv - total_cost
    total_pl_pct = (total_pl / total_cost * 100.0) if total_cost else 0.0

    # Concentration: largest position weight + Herfindahl-Hirschman Index.
    weights = portfolio["weight"].fillna(0.0)
    hhi = float((weights ** 2).sum())  # 1.0 = single position, ~1/N = even
    top_weight = float(weights.max()) if not weights.empty else 0.0
    n_positions = int((portfolio["quantity"] > 0).sum())

    return {
        "n_positions": n_positions,
        "total_market_value": total_mv,
        "total_cost_basis": total_cost,
        "total_unrealized_pl": total_pl,
        "total_unrealized_pl_pct": total_pl_pct,
        "top_position_weight": top_weight,
        "hhi_concentration": hhi,
    }
