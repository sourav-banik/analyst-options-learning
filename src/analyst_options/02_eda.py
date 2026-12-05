"""Audit the completed raw extract and summarize its composition before processing."""

from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
from logging import getLogger
from pathlib import Path
from runpy import run_path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


logger = getLogger("analyst_options.eda")
write_json = run_path(str(Path(__file__).with_name("_artifacts.py")))["write_json"]


# Read only the fields used by the audit. The inventory checks full tables without loading
# unused vendor columns or materializing every option quote.
TABLE_COLUMNS = {
    "ibes_crsp_links": ("sdate", "permno", "ticker", "edate"),
    "optionmetrics_crsp_links": ("sdate", "permno", "secid", "edate"),
    "daily_stocks": ("date", "permno", "prc", "ret", "vol"),
    "stock_names": ("namedt", "permno"),
    "corporate_events": ("date", "permno"),
    "delistings": ("dlstdt", "permno"),
    "eps_forecasts": ("anndats", "ticker", "actdats", "fpedats", "value"),
    "eps_actuals": ("anndats", "ticker", "actdats", "pends", "value"),
    "optionmetrics_distributions": ("ex_date", "secid"),
    "ciz_daily_stocks": ("date", "permno", "prc", "ret", "vol"),
    "ciz_stock_names": ("namedt", "permno"),
    "ciz_corporate_events": ("date", "permno"),
    "ciz_delistings": ("dlstdt", "permno"),
}
QUOTE_COLUMNS = ("date", "secid", "optionid", "exdate", "cp_flag", "best_bid", "best_offer", "impl_volatility")
QUOTE_NULL_COLUMNS = (*QUOTE_COLUMNS, "delta", "volume", "open_interest")


def _eda_day(value):
    return None if pd.isna(value) else pd.Timestamp(value).date().isoformat()


def _eda_pct(count, total):
    return round(100 * count / total, 4) if total else None


def _eda_median(values):
    observed = values.dropna()
    return None if observed.empty else round(float(observed.median()), 4)


# Check membership keys and dated links at the start of each cohort.
def _audit_universe(members, manifest, issues):
    if len(members) != manifest["membership_rows"] or members.permco.nunique() != manifest["issuer_count"]:
        issues.append("Membership row or issuer count differs from the extraction manifest.")
    keys = ["permno", "permco", "member_from", "member_through"]
    if members[keys].isna().any().any() or members.member_from.gt(members.member_through).any():
        issues.append("Some membership rows have missing keys or reversed dates.")
    if members.duplicated(["member_from", "permco"]).any():
        issues.append("Some issuers appear more than once within a cohort.")

    cohorts, previous = [], set()
    for (start, end), cohort in members.groupby(["member_from", "member_through"], sort=True):
        issuers = set(cohort.permco.dropna())
        cohorts.append({
            "member_from": _eda_day(start), "member_through": _eda_day(end),
            "issuers": len(issuers), "instruments": int(cohort.permno.nunique()),
            "issuers_in_previous_cohort": len(issuers & previous),
        })
        previous = issuers
    return {"membership_rows": len(members), "unique_issuers": int(members.permco.nunique()),
            "unique_instruments": int(members.permno.nunique()), "cohorts": cohorts}


def _audit_anchor_links(members, links, identifier, membership_column):
    selected = members[["permno", "member_from", membership_column]].reset_index(names="membership_row")
    selected = selected.rename(columns={membership_column: identifier})
    matches = selected.merge(links.dropna(subset=[identifier, "permno"]), on=["permno", identifier], how="inner")
    matched = matches.member_from.ge(matches.sdate) & (
        matches.edate.isna() | matches.member_from.le(matches.edate)
    )
    return len(selected) - int(matches.loc[matched, "membership_row"].nunique())


# Describe stock and analyst observations from the full projected tables.
def _audit_tables(root, queries, common_end, issues):
    inventory, indicators, frames = [], [], {}
    for query in queries:
        name = query["name"]
        if name not in TABLE_COLUMNS:
            continue
        columns = TABLE_COLUMNS[name]
        path = root / query["files"][0]
        try:
            table = pd.read_parquet(path, columns=list(columns))
        except (OSError, pa.ArrowException, KeyError) as exc:
            issues.append(f"{name}: could not read expected columns ({type(exc).__name__}).")
            continue
        dates = pd.to_datetime(table[columns[0]])
        if len(table) != query["rows"]:
            issues.append(f"{name}: row count differs from the extraction manifest.")
        inventory.append({
            "source": name, "rows": len(table), "first_date": _eda_day(dates.min()),
            "last_date": _eda_day(dates.max()), "distinct_ids": int(table[columns[1]].nunique()),
            "rows_after_common_end": int(dates.gt(common_end).sum()),
        })
        quality = {"source": name, **{f"missing_{col}_pct": _eda_pct(int(table[col].isna().sum()), len(table))
                                     for col in columns}}
        if name in ("daily_stocks", "ciz_daily_stocks"):
            keys = table[["permno", "date"]]
            quality["duplicate_security_dates"] = int(keys.dropna().duplicated().sum())
            quality["zero_price_rows"] = int(table.prc.eq(0).sum())
            quality["negative_price_rows"] = int(table.prc.lt(0).sum())
            frames[name] = keys
        elif name in ("eps_forecasts", "eps_actuals"):
            activation_lag = (pd.to_datetime(table.actdats) - dates).dt.days.dropna()
            quality["activation_before_announcement"] = int(activation_lag.lt(0).sum())
            quality["median_activation_lag_days"] = _eda_median(activation_lag)
        elif name.endswith("_crsp_links"):
            quality["reversed_link_dates"] = int(pd.to_datetime(table.edate).lt(dates).sum())
            frames[name] = table
        indicators.append(quality)
    return inventory, indicators, frames


def _audit_market(root, market, common_end, issues):
    inventory, checks = [], []
    for symbol, record in market.items():
        close = record.get("close_column", "SPX" if symbol == "spx" else "CLOSE")
        try:
            payload = (root / record["path"]).read_bytes()
            frame = pd.read_csv(BytesIO(payload), usecols=["DATE", close])
        except (OSError, ValueError) as exc:
            issues.append(f"{symbol}: could not read the downloaded index ({type(exc).__name__}).")
            continue
        dates = pd.to_datetime(frame.DATE, format="%m/%d/%Y", errors="coerce")
        prices = pd.to_numeric(frame[close], errors="coerce")
        inventory.append({
            "source": symbol, "rows": len(frame), "first_date": _eda_day(dates.min()),
            "last_date": _eda_day(dates.max()), "distinct_ids": 1,
            "rows_after_common_end": int(dates.gt(common_end).sum()),
        })
        checks.append({
            "source": symbol, "duplicate_dates": int(dates.dropna().duplicated().sum()),
            "invalid_dates": int(dates.isna().sum()), "invalid_closes": int((~np.isfinite(prices) | prices.le(0)).sum()),
        })
        if sha256(payload).hexdigest() != record["sha256"]:
            issues.append(f"{symbol}: file checksum differs from the extraction manifest.")
    return inventory, checks


# Inspect every quote footer for row totals, date ranges, and null counts. The quote sample
# covers checks that require actual prices or contract IDs.
def _audit_quote_metadata(root, manifest, issues):
    months, schemas = [], Counter()
    nulls, covered = Counter(), Counter()
    quote_queries = [query for query in manifest["queries"] if query["name"].startswith("options_")]
    paths = [file for query in quote_queries for file in query["files"]]
    if Counter(paths) != Counter(manifest["option_files"]) or len(set(paths)) != len(paths):
        issues.append("Option file lists disagree or contain duplicate paths.")
    quote_root = root / manifest["raw_directories"]["optionmetrics"] / "quotes"
    on_disk = {path.relative_to(root).as_posix() for path in quote_root.glob("*/*.parquet")}
    if extra := on_disk.difference(paths):
        issues.append(f"{len(extra)} option files are present outside the manifest.")

    for query in quote_queries:
        month = query["name"].removeprefix("options_")
        rows, bad_files, mismatched_parts, missing_fields, out_of_range_groups = 0, 0, 0, 0, 0
        first, last = None, None
        low, high = (pd.Timestamp(query["params"][key]) for key in ("start", "end"))
        expected_parts = {part["name"]: part for part in query.get("parts", [])}
        for filename in query["files"]:
            path = root / filename
            try:
                parquet = pq.ParquetFile(path)
                metadata = parquet.metadata
                part = expected_parts.get(path.name)
                if part and (metadata.num_rows != part["rows"] or path.stat().st_size != part["bytes"]):
                    mismatched_parts += 1
            except (OSError, pa.ArrowException):
                bad_files += 1
                continue
            schemas[str(parquet.schema_arrow.remove_metadata())] += 1
            rows += metadata.num_rows
            field_indices = {name: index for index, name in enumerate(parquet.schema.names)}
            missing_fields += int(not set(QUOTE_COLUMNS).issubset(field_indices))
            columns = {name: field_indices[name] for name in QUOTE_NULL_COLUMNS if name in field_indices}
            for group_index in range(metadata.num_row_groups):
                group = metadata.row_group(group_index)
                for name, index in columns.items():
                    stats = group.column(index).statistics
                    if stats is not None and stats.has_null_count:
                        nulls[name] += stats.null_count
                        covered[name] += group.num_rows
                if "date" in columns:
                    stats = group.column(columns["date"]).statistics
                    if stats is not None and stats.has_min_max:
                        gmin, gmax = pd.Timestamp(stats.min), pd.Timestamp(stats.max)
                        first = gmin if first is None else min(first, gmin)
                        last = gmax if last is None else max(last, gmax)
                        out_of_range_groups += int(gmin < low or gmax > high)
        if bad_files or mismatched_parts or missing_fields or rows != query["rows"] or out_of_range_groups:
            issues.append(f"Options {month}: {bad_files} unreadable parts, {mismatched_parts} part-count or size "
                          f"mismatches, {missing_fields} parts missing fields, {out_of_range_groups} date-range "
                          f"violations, {rows:,} of {query['rows']:,} expected rows.")
        months.append({
            "month": month, "files": len(query["files"]), "rows": rows,
            "first_date": _eda_day(first), "last_date": _eda_day(last),
        })
    expected_months = [month.strftime("%Y%m") for month in pd.period_range(*manifest["sample_period"], freq="M")]
    if sorted(month["month"] for month in months) != expected_months:
        issues.append("The option-month list differs from the common sample period.")
    if len(schemas) > 1:
        issues.append(f"Option quotes have {len(schemas)} distinct Parquet schemas.")
    missing = [{"field": name, "null_rows": nulls[name], "rows_with_statistics": covered[name],
                "null_pct": _eda_pct(nulls[name], covered[name])} for name in QUOTE_NULL_COLUMNS]
    return {
        "months": sorted(months, key=lambda row: row["month"]), "files": len(paths),
        "rows": sum(month["rows"] for month in months), "schema_file_counts": sorted(schemas.values()),
        "nulls": missing,
    }


# Inspect one full trading session in each of six evenly spaced months.
def _sample_quote_sessions(root, queries, months, sessions, issues):
    eligible = [month for month in months if month["first_date"] and month["last_date"]]
    if not eligible or sessions.empty:
        return []
    samples = []
    files = {query["name"]: query["files"] for query in queries}
    for i in np.linspace(0, len(eligible) - 1, min(6, len(eligible)), dtype=int):
        month = eligible[i]
        dates = sessions[(sessions >= month["first_date"]) & (sessions <= month["last_date"])]
        if dates.empty:
            issues.append(f"Options {month['month']}: no matching stock session for the quote sample.")
            continue
        session = dates[len(dates) // 2]
        try:
            quotes = pq.read_table(
                [root / file for file in files[f"options_{month['month']}"]],
                columns=list(QUOTE_COLUMNS), filters=[("date", "==", session.to_pydatetime())],
            ).to_pandas()
        except (OSError, pa.ArrowException, KeyError) as exc:
            issues.append(f"Options {_eda_day(session)}: sample could not be read ({type(exc).__name__}).")
            continue
        bid, ask = quotes.best_bid, quotes.best_offer
        observed = bid.notna() & ask.notna()
        valid_spread = observed & np.isfinite(bid) & np.isfinite(ask) & bid.gt(0) & ask.ge(bid)
        spread = (ask[valid_spread] - bid[valid_spread]) / ((ask[valid_spread] + bid[valid_spread]) / 2)
        dte = (quotes.exdate - quotes.date).dt.days.dropna()
        keys = quotes[["secid", "optionid", "date"]].dropna()
        samples.append({
            "date": _eda_day(session), "rows": len(quotes), "underlyings": int(quotes.secid.nunique()),
            "duplicate_contract_dates": int(keys.duplicated().sum()),
            "calls_pct": _eda_pct(int(quotes.cp_flag.eq("C").sum()), len(quotes)),
            "zero_bid_pct": _eda_pct(int(bid.eq(0).sum()), int(bid.notna().sum())),
            "crossed_quote_pct": _eda_pct(int(ask[observed].lt(bid[observed]).sum()), int(observed.sum())),
            "iv_missing_pct": _eda_pct(int(quotes.impl_volatility.isna().sum()), len(quotes)),
            "median_dte_days": _eda_median(dte),
            "median_relative_spread_pct": _eda_median(spread * 100),
        })
    return samples


def analyze_extract(project_root, run_id):
    """Return a report for an existing extract without opening WRDS or editing raw data."""
    root = Path(project_root).resolve()
    audit = (root / "outputs/shared/data_audits" / run_id).resolve()
    if not audit.is_relative_to(root / "outputs/shared/data_audits"):
        raise ValueError("The run ID must identify a project data audit folder.")
    path = audit / "extraction.json"
    if not path.is_file():
        raise FileNotFoundError(f"No completed extract at {path}. Finish Step 01 for this run first.")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest["run_id"] != run_id:
        raise ValueError("The extraction manifest run ID does not match the requested run.")

    issues = []
    common_end = pd.Timestamp(manifest["sample_period"][1])
    members = pd.read_parquet(root / manifest["universe_membership"])
    universe = _audit_universe(members, manifest, issues)
    inventory, quality, frames = _audit_tables(root, manifest["queries"], common_end, issues)
    market_inventory, market_checks = _audit_market(root, manifest["market"], common_end, issues)
    anchor_links = {}
    for name, identifier, member_column in (
        ("ibes_crsp_links", "ticker", "ibes_ticker"), ("optionmetrics_crsp_links", "secid", "secid"),
    ):
        if name in frames:
            anchor_links[name] = _audit_anchor_links(members, frames[name], identifier, member_column)

    stock_keys = [frames[name] for name in ("daily_stocks", "ciz_daily_stocks") if name in frames]
    sessions = pd.DatetimeIndex(sorted({day for frame in stock_keys for day in frame.date.dropna().unique()}))
    seam_overlap = None
    if "daily_stocks" in frames and "ciz_daily_stocks" in frames:
        legacy, current = stock_keys
        legacy_overlap = legacy.loc[legacy.date.ge(current.date.min())].dropna().drop_duplicates()
        seam_overlap = len(legacy_overlap.merge(current.dropna().drop_duplicates(), on=["permno", "date"]))

    options = _audit_quote_metadata(root, manifest, issues)
    options["sample_sessions"] = _sample_quote_sessions(root, manifest["queries"], options["months"], sessions, issues)
    return {
        "run_id": run_id, "requested_period": manifest["requested_period"], "common_period": manifest["sample_period"],
        "universe": universe, "inventory": inventory + market_inventory, "table_quality": quality,
        "market_checks": market_checks, "memberships_missing_anchor_link": anchor_links,
        "overlapping_legacy_ciz_security_dates": seam_overlap,
        "options": options, "integrity_issues": issues,
    }


def run_eda(project_root, settings):
    """Run the pre-processing audit and save its report beside the extract manifest."""
    report = analyze_extract(project_root, settings["run_id"])
    path = Path(project_root).resolve() / "outputs/shared/data_audits" / report["run_id"] / "eda.json"
    write_json(path, report)
    options = report["options"]
    logger.info("Audited %s issuers and %s option rows across %s months.",
                format(report["universe"]["unique_issuers"], ","), format(options["rows"], ","), len(options["months"]))
    if report["integrity_issues"]:
        logger.warning("The data audit found %s integrity issues. See %s.", len(report["integrity_issues"]), path.name)
    return path
