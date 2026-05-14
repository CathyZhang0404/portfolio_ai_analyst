"""Pull live Robinhood stock positions into ``data/robinhood_snapshot.json``.

The **Daily Brief dashboard** reads only this JSON snapshot (not a CSV).
Re-run any time you want fresh holdings and account totals.

Optional legacy CSV (for ``run_analysis.py``)::

    python scripts/pull_robinhood.py --legacy-csv

USAGE
-----
Run from your **local terminal** (not the Cursor sandbox).  Prompts for
credentials; calls Robinhood's unofficial API via ``robin_stocks``; writes
``data/robinhood_snapshot.json``, then logs out.

    pip install robin_stocks
    python scripts/pull_robinhood.py


SECURITY MODEL
--------------
* Username / password / MFA via ``input()`` / ``getpass``. Never saved.
* ``store_session=False`` — no token cache under ``~/.tokens``.
* ``r.authentication.logout()`` on exit.


LIMITATIONS
-----------
* Unofficial API; endpoints may change.
* Each row is a **Robinhood stock/equity position** (includes ADRs, some warrants /
  listings that ``build_holdings`` used to drop when fundamentals failed). Options /
  crypto are still **not** one row each — those sit in ``account``.
"""

from __future__ import annotations

import argparse
import csv
import getpass
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SNAPSHOT = ROOT / "data" / "robinhood_snapshot.json"
LEGACY_CSV = ROOT / "data" / "my_robinhood.csv"
SNAPSHOT_VERSION = 1


def _import_robin_stocks():
    try:
        import robin_stocks.robinhood as r  # type: ignore
    except ImportError:
        sys.stderr.write(
            "ERROR: robin_stocks is not installed.\n"
            "Install it with:\n"
            "    pip install robin_stocks\n"
        )
        sys.exit(1)
    return r


def _to_float(x, default=None):
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def _pull_holdings(r) -> tuple[list[dict], list[str]]:
    """Return one row per **open equity position** (raw RH positions).

    Important: ``r.account.build_holdings()`` wraps ``get_fundamentals`` inside
    a bare ``except: pass``.  Any symbol that fails fundamentals (warrants,
    thin listings, transient 400s) is **silently omitted**, which can make the
    summed stock MV tens of thousands **below** what Robinhood shows.  We build
    from ``get_open_stock_positions()`` instead and only need quote × quantity.
    """
    warnings: list[str] = []
    raw = r.account.get_open_stock_positions() or []
    rows: list[dict] = []
    for item in raw:
        if not item:
            continue
        qty = _to_float(item.get("quantity"))
        if qty is None or qty <= 0:
            continue
        try:
            inst = r.stocks.get_instrument_by_url(item["instrument"])
        except Exception as exc:
            warnings.append(f"instrument {item.get('instrument')!r}: {exc}")
            continue
        if not inst:
            warnings.append("empty instrument record, skipped")
            continue
        symbol = (inst.get("symbol") or "").upper().strip()
        if not symbol:
            warnings.append("position without symbol, skipped")
            continue
        inst_type = (inst.get("type") or "").strip()
        avg = _to_float(item.get("average_buy_price"))
        price: float | None = None
        try:
            lp = r.stocks.get_latest_price(symbol, includeExtendedHours=True)
            if lp and len(lp) > 0 and lp[0] is not None:
                price = _to_float(lp[0])
        except Exception:
            pass
        if price is None:
            try:
                iid = inst.get("id")
                if iid:
                    q = r.stocks.get_stock_quote_by_id(iid)
                    if q:
                        price = _to_float(
                            q.get("last_extended_hours_trade_price")
                            or q.get("last_trade_price")
                        )
            except Exception:
                pass
        price_source = "quote"
        if price is None and avg is not None:
            price = avg
            price_source = "avg_cost_fallback"
            warnings.append(f"{symbol}: no quote; MV uses average cost")
        if price is None:
            warnings.append(f"{symbol}: no price, skipped")
            continue
        equity = qty * price
        name = ""
        try:
            name = r.stocks.get_name_by_symbol(symbol) or ""
        except Exception:
            pass
        rows.append(
            {
                "ticker": symbol,
                "quantity": qty,
                "average_cost": avg,
                "current_price": price,
                "market_value": equity,
                "name": name,
                "instrument_type": inst_type,
                "price_source": price_source,
            }
        )
    rows.sort(key=lambda x: x["market_value"] or 0.0, reverse=True)
    return rows, warnings


def _pull_account_summary(r) -> dict:
    summary: dict = {
        "stocks_equity": None,
        "cash": None,
        "cash_portfolio": None,
        "cash_uncleared_deposits": None,
        "options_equity": None,
        "options_equity_aggregate": None,
        "options_equity_open": None,
        "crypto_equity": None,
        "total_equity": None,
        "extended_hours_equity": None,
        "portfolio_market_value": None,
        "extended_hours_market_value": None,
        "portfolio_securities_value_ref": None,
    }

    try:
        portfolio = r.profiles.load_portfolio_profile() or {}
        te = _to_float(portfolio.get("equity"))
        te_eh = _to_float(portfolio.get("extended_hours_equity"))
        summary["extended_hours_equity"] = te_eh
        if te is not None and te_eh is not None:
            summary["total_equity"] = max(te, te_eh)
        else:
            summary["total_equity"] = te if te is not None else te_eh
        summary["portfolio_market_value"] = _to_float(portfolio.get("market_value"))
        summary["extended_hours_market_value"] = _to_float(
            portfolio.get("extended_hours_market_value")
        )
        pmv = summary["portfolio_market_value"] or 0.0
        ehmv = summary["extended_hours_market_value"] or 0.0
        if pmv or ehmv:
            summary["portfolio_securities_value_ref"] = max(pmv, ehmv)
    except Exception as exc:
        print(f"WARN: could not fetch portfolio profile: {exc}", file=sys.stderr)

    try:
        account = r.profiles.load_account_profile() or {}
        # ``portfolio_cash`` is the main sweep cash; add uncleared deposits when present
        # (Robinhood's own UI often bundles these into "buying power" / equity).
        pc = _to_float(account.get("portfolio_cash"))
        uncleared = _to_float(account.get("uncleared_deposits"))
        cash_raw = _to_float(account.get("cash"))
        summary["cash_portfolio"] = pc
        summary["cash_uncleared_deposits"] = uncleared
        total_cash = (pc or 0.0) + (uncleared or 0.0)
        if total_cash <= 0 and cash_raw is not None:
            total_cash = cash_raw
        for k in ("cash", "cash_available_for_withdrawal"):
            if total_cash <= 0:
                v = _to_float(account.get(k))
                if v is not None:
                    total_cash = v
                    break
        summary["cash"] = total_cash if total_cash else None
    except Exception as exc:
        print(f"WARN: could not fetch account profile: {exc}", file=sys.stderr)

    try:
        opt_equity_agg = 0.0
        opt_positions = r.options.get_aggregate_positions() or []
        for p in opt_positions:
            v = _to_float(p.get("equity") or p.get("market_value"))
            if v is not None:
                opt_equity_agg += v
        # Open positions often carry market_value where aggregate list is empty.
        opt_equity_open = 0.0
        open_opts = r.options.get_open_option_positions() or []
        for p in open_opts:
            v = _to_float(
                p.get("market_value")
                or p.get("chain_market_value")
                or p.get("delta_adjusted_market_value")
            )
            if v is not None:
                opt_equity_open += v
        summary["options_equity_aggregate"] = opt_equity_agg if opt_positions else 0.0
        summary["options_equity_open"] = opt_equity_open if open_opts else 0.0
        summary["options_equity"] = max(opt_equity_agg, opt_equity_open)
    except Exception:
        summary["options_equity"] = 0.0
        summary["options_equity_aggregate"] = 0.0
        summary["options_equity_open"] = 0.0

    try:
        cr_positions = r.crypto.get_crypto_positions() or []
        cr_equity = 0.0
        for p in cr_positions:
            qty = _to_float(p.get("quantity") or p.get("quantity_available"))
            sym = (p.get("currency") or {}).get("code")
            if not sym or qty is None or qty <= 0:
                continue
            try:
                quote = r.crypto.get_crypto_quote(sym) or {}
                px = _to_float(quote.get("mark_price") or quote.get("ask_price"))
                if px is not None:
                    cr_equity += qty * px
            except Exception:
                pass
        summary["crypto_equity"] = cr_equity if cr_positions else 0.0
    except Exception:
        summary["crypto_equity"] = 0.0

    return summary


def _write_legacy_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        backup = path.with_name(f"{path.stem}.bak.{stamp}{path.suffix}")
        path.rename(backup)
        print(f"Backed up existing CSV to {backup.name}")

    fields = ["ticker", "quantity", "average_cost", "current_price", "market_value", "name"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k) for k in fields})


def _write_snapshot(
    rows: list[dict],
    account: dict,
    path: Path,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pulled_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    account = {**account, "stocks_equity": sum((r["market_value"] or 0.0) for r in rows)}
    payload = {
        "format_version": SNAPSHOT_VERSION,
        "pulled_at": pulled_at,
        "positions": rows,
        "account": account,
    }
    tmp = path.with_suffix(".json.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    tmp.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_SNAPSHOT,
        help=f"Snapshot JSON path (default: {DEFAULT_SNAPSHOT.relative_to(ROOT)})",
    )
    parser.add_argument(
        "--legacy-csv",
        type=Path,
        nargs="?",
        const=LEGACY_CSV,
        default=None,
        metavar="PATH",
        help=f"Also write a CSV for run_analysis.py (default path: {LEGACY_CSV.relative_to(ROOT)})",
    )
    args = parser.parse_args()

    r = _import_robin_stocks()

    print("Robinhood live portfolio export")
    print("--------------------------------")
    print("Writes data/robinhood_snapshot.json (Daily Brief reads this).")
    print("Credentials are read interactively and never saved to disk.")
    print()

    username = input("Robinhood email/username: ").strip()
    if not username:
        print("Aborted: empty username.", file=sys.stderr)
        return 1
    password = getpass.getpass("Password: ")
    if not password:
        print("Aborted: empty password.", file=sys.stderr)
        return 1

    login_ok = False
    try:
        print("Logging in (you may be prompted for a 2FA code)...")
        r.authentication.login(
            username=username,
            password=password,
            store_session=False,
            expiresIn=300,
        )
        login_ok = True

        print("Fetching positions...")
        rows, hold_warnings = _pull_holdings(r)
        if hold_warnings:
            for w in hold_warnings[:25]:
                print(f"  (holdings) {w}", file=sys.stderr)
            if len(hold_warnings) > 25:
                print(f"  ... {len(hold_warnings) - 25} more holdings warnings", file=sys.stderr)
        if not rows:
            print(
                "No stock positions returned. (Crypto/options are not listed as lines.)",
                file=sys.stderr,
            )
            return 2

        print(f"Pulled {len(rows)} equity positions (open stock positions API).")
        stocks_total = sum((row["market_value"] or 0.0) for row in rows)
        priced_with_cost = sum(1 for row in rows if row.get("average_cost"))
        print(f"Stocks / equities market value (sum of rows): ${stocks_total:,.2f}")
        print(f"Positions with cost basis: {priced_with_cost}/{len(rows)}")

        print()
        print("Fetching account-level summary (cash / options / crypto)...")
        summary = _pull_account_summary(r)
        summary["stocks_equity"] = stocks_total
        pref = summary.get("portfolio_securities_value_ref")
        if pref is not None:
            delta = stocks_total - pref
            print(
                f"Robinhood portfolio market_value (API ref): ${pref:,.2f}  "
                f"(diff vs row sum: ${delta:+,.2f})"
            )

        print()
        print("Robinhood account breakdown:")
        print(f"  Stocks:    ${stocks_total:>14,.2f}")
        cp = summary.get("cash_portfolio")
        cu = summary.get("cash_uncleared_deposits")
        if cp is not None or cu is not None:
            print(
                f"  Cash:      ${summary['cash'] or 0:>14,.2f}   "
                f"(portfolio_cash {cp or 0:,.2f} + uncleared_deposits {cu or 0:,.2f})"
            )
        else:
            print(f"  Cash:      ${summary['cash'] or 0:>14,.2f}")
        oa, oo = summary.get("options_equity_aggregate") or 0, summary.get("options_equity_open") or 0
        print(
            f"  Options:   ${summary['options_equity'] or 0:>14,.2f}   "
            f"(aggregate ${oa:,.2f} vs open-positions ${oo:,.2f} — we use the larger)"
        )
        print(f"  Crypto:    ${summary['crypto_equity'] or 0:>14,.2f}")
        print(f"  ---")
        rh_total = summary["total_equity"]
        computed = stocks_total + (summary["cash"] or 0) + (summary["options_equity"] or 0) + (
            summary["crypto_equity"] or 0
        )
        remainder = (rh_total - computed) if rh_total is not None else None
        if rh_total is not None:
            print(f"  Robinhood total (from app): ${rh_total:>10,.2f}")
        print(f"  Sum of lines above:         ${computed:>10,.2f}")
        if remainder is not None and abs(remainder) > 1.0:
            print(
                f"  Remainder (in RH total):    ${remainder:>10,.2f}  "
                f"(margin, pendings, API limits — see dashboard)"
            )

        _write_snapshot(rows, summary, args.output)
        print(f"Wrote {args.output}")

        if args.legacy_csv is not None:
            _write_legacy_csv(rows, args.legacy_csv)
            print(f"Also wrote legacy CSV: {args.legacy_csv}")

        print()
        print("Preview (top 10 by market value):")
        for row in rows[:10]:
            avg = f"${row['average_cost']:,.2f}" if row["average_cost"] else "?"
            px = f"${row['current_price']:,.2f}" if row["current_price"] else "?"
            mv = f"${row['market_value']:,.2f}" if row["market_value"] else "?"
            print(f"  {row['ticker']:<6} qty={row['quantity']:<8} avg={avg:<10} px={px:<10} mv={mv}")
        if len(rows) > 10:
            print(f"  ... and {len(rows) - 10} more")
        return 0

    except KeyboardInterrupt:
        print("\nAborted by user.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    finally:
        if login_ok:
            try:
                r.authentication.logout()
                print("Logged out.")
            except Exception:
                pass


if __name__ == "__main__":
    sys.exit(main())
