"""Build daily point-in-time stock, analyst, and option tables from a completed extract."""

from collections import Counter
from contextlib import ExitStack
from datetime import datetime, time, timezone
from hashlib import sha256
from io import BytesIO
import json
from logging import getLogger
from pathlib import Path
import re
from runpy import run_path
from shutil import rmtree
from uuid import uuid4

from filelock import FileLock
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


logger = getLogger("analyst_options.normalize")
artifacts = run_path(str(Path(__file__).with_name("_artifacts.py")))


SIGNAL_KEYS = ["security_id", "issuer_id", "signal_date"]
EPS_KEYS = ["security_id", "issuer_id", "ibes_ticker", "fiscal_period", "currency", "measure", "periodicity"]
FORECAST_ORDER = ["issue_date", "issued_at", "available_date", "activated_at", "broker_id"]
STOCK_PILOT_FIELDS = ["return_5d", "return_20d", "stock_price", "realized_volatility", "share_volume",
                      "mean_share_volume"]
ANALYST_PILOT_FIELDS = [
    "consensus_eps", "dispersion_over_price", "analyst_count", "revision_over_price", "revision_up_share",
    "revision_down_share", "update_count", "mean_forecast_age_days", "days_since_latest_update",
    "stale_forecast_share", "historical_mae_over_price", "forward_earnings_yield",
    "matched_analyst_revision_7d_over_price", "analyst_updating_share_7d",
    "last_earnings_surprise_over_price", "last_eps_yoy_change_over_price", "days_since_last_earnings",
    "days_to_estimated_earnings",
]
SURFACE_LEVELS = ["atm_iv", "skew_iv", "term_structure_iv"]
OPTION_PILOT_FIELDS = [
    "atm_iv", "put_minus_call_iv", "term_structure_iv", "skew_iv", "atm_iv_minus_realized_vol",
    "atm_iv_change", "skew_iv_change", "term_structure_iv_change", "atm_iv_percentile",
    "put_volume_share", "put_open_interest_share",
]
MARKET_PILOT_FIELDS = ["spx_return_5d", "spx_return_20d", "spx_realized_volatility_20d", "spx_drawdown_60d",
                       "vix_level", "vix_change_5d"]
LEG_PILOT_FIELDS = ["relative_spread", "volume", "prior_open_interest", "iv", "delta", "gamma", "vega", "theta"]
CANDIDATE_PILOT_FIELDS = [f"leg_mean_{field}" for field in LEG_PILOT_FIELDS] + [
    "premium_over_stock_price", "moneyness", "dte_days", "is_call", "is_put",
]
QUOTE_NAMES = {
    "secid": "option_security_id", "optionid": "contract_id", "symbol": "option_symbol",
    "cp_flag": "option_type", "strike_price": "strike", "exdate": "expiry", "last_date": "last_trade_date",
    "best_bid": "bid", "best_offer": "ask", "impl_volatility": "iv", "ss_flag": "settlement_flag",
    "cfadj": "adjustment_factor",
}


# Publish each Parquet file only after its writer closes. Readers can then use the completed
# month marker to distinguish reusable output from an interrupted build.
def _save_parquet(path, frame):
    with artifacts["atomic_output"](path) as pending:
        frame.to_parquet(pending, index=False, compression="zstd")


def _table_records(frame, keys, counts, nullable_keys=()):
    distinct = frame.drop_duplicates()
    complete = distinct.dropna(subset=[column for column in keys if column not in nullable_keys])
    conflicts = complete.duplicated(keys, keep=False)
    counts.update(input_rows=len(frame), exact_copies=len(frame) - len(distinct),
                  missing_key=len(distinct) - len(complete), conflicting_key_rows=int(conflicts.sum()))
    return complete.loc[~conflicts].copy()


# Resolve IDs on the observable date; reject overlaps that identify different securities.
def _dated_map(pairs, links, key, date, target):
    identities = pairs[[key, date]].drop_duplicates().dropna()
    matches = identities.merge(links[[key, target, "valid_from", "valid_to"]], on=key)
    in_range = matches[date].ge(matches.valid_from) & (matches.valid_to.isna() | matches[date].le(matches.valid_to))
    matches = matches.loc[in_range & matches[target].notna(), [key, date, target]].drop_duplicates()
    matches["ambiguous"] = matches.duplicated([key, date], keep=False)
    matches.loc[matches.ambiguous, target] = pd.NA
    return matches.drop_duplicates([key, date])


def _attach_identity(frame, links, issuers, allowed, key, date, counts):
    identity = _dated_map(frame, links, key, date, "security_id")
    frame = frame.merge(identity, on=[key, date], how="left", validate="many_to_one")
    ambiguous = int(frame.ambiguous.eq(True).sum())
    counts.update(ambiguous_security=ambiguous, unresolved_security=int(frame.security_id.isna().sum()) - ambiguous,
                  outside_extract=int((frame.security_id.notna() & ~frame.security_id.isin(allowed)).sum()))
    frame = frame.loc[frame.security_id.isin(allowed)].drop(columns="ambiguous")
    identity = _dated_map(frame, issuers, "security_id", date, "issuer_id")
    frame = frame.merge(identity, on=["security_id", date], how="left", validate="many_to_one")
    counts["unresolved_issuer"] = int(frame.issuer_id.isna().sum())
    counts["ambiguous_issuer"] = int(frame.ambiguous.eq(True).sum())
    return frame.drop(columns="ambiguous").astype({"security_id": "Int64", "issuer_id": "Int64"})


def _crsp_tables(raw, name):
    legacy = pd.read_parquet(raw / f"{name}.parquet").assign(crsp_format="legacy")
    path = raw / f"ciz_{name}.parquet"
    if not path.is_file():
        return legacy
    current = pd.read_parquet(path).assign(crsp_format="ciz")
    if name == "stock_names" and not current.empty:
        seam = current.namedt.min() - pd.Timedelta(days=1)
        legacy["nameendt"] = legacy.nameendt.clip(upper=seam).fillna(seam)
    return pd.concat([legacy, current], ignore_index=True)


def _normalize_core(root, extract, output, end):
    paths = {name: root / path for name, path in extract["raw_directories"].items()}
    members = pd.read_parquet(root / extract["universe_membership"]).rename(
        columns={"permno": "security_id", "permco": "issuer_id"}
    ).astype({"security_id": "Int64", "issuer_id": "Int64"})
    allowed = set(members.security_id)
    issuers = _crsp_tables(paths["crsp"], "stock_names").rename(columns={
        "permno": "security_id", "permco": "issuer_id", "namedt": "valid_from", "nameendt": "valid_to",
    }).astype({"security_id": "Int64", "issuer_id": "Int64"})
    links = {}
    for source, identifier, key in (("ibes", "ticker", "ibes_ticker"), ("optionmetrics", "secid", "option_security_id")):
        links[source] = pd.read_parquet(paths[source] / f"{source}_crsp_links.parquet").rename(columns={
            identifier: key, "permno": "security_id", "sdate": "valid_from", "edate": "valid_to",
            "score": "match_score", "ncusip": "historical_cusip",
        }).drop_duplicates().astype({"security_id": "Int64", key: "Int64" if source == "optionmetrics" else "string"})
    link_history = pd.concat([
        frame.rename(columns={key: "source_id"}).assign(
            source=source, source_id=frame[key].astype("string"), in_extract=frame.security_id.isin(allowed))
        for source, key, frame in (("ibes", "ibes_ticker", links["ibes"]),
                                   ("optionmetrics", "option_security_id", links["optionmetrics"]))
    ], ignore_index=True)

    coverage = {"daily_stocks": {}}
    stocks = _crsp_tables(paths["crsp"], "daily_stocks").rename(columns={
        "permno": "security_id", "permco": "issuer_id", "prc": "quoted_price", "ret": "stock_return",
        "retx": "return_ex_distributions", "vol": "volume", "shrout": "shares_outstanding_thousands",
        "cfacpr": "price_adjustment_factor", "cfacshr": "share_adjustment_factor",
    })
    stocks = _table_records(stocks.loc[stocks.date.le(end) & stocks.security_id.isin(allowed)],
                            ["security_id", "date"], coverage["daily_stocks"])
    stocks = stocks.astype({"security_id": "Int64", "issuer_id": "Int64"})
    stocks["stock_price"] = stocks.quoted_price.abs()
    stocks["price_is_quote_average"] = stocks.quoted_price.lt(0)
    stocks["eps_factor_basis"] = stocks.crsp_format
    legacy = stocks.loc[stocks.crsp_format.eq("legacy")]
    ciz = stocks.loc[stocks.crsp_format.eq("ciz")]
    if not legacy.empty and not ciz.empty:
        old = legacy.loc[legacy.date.eq(legacy.date.max())].set_index("security_id").share_adjustment_factor
        new = ciz.loc[ciz.date.eq(ciz.date.min())].set_index("security_id").share_adjustment_factor
        continuous = new.index[new.gt(0) & new.eq(old.reindex(new.index))]
        stocks.loc[stocks.security_id.isin(continuous), "eps_factor_basis"] = "legacy"
    stocks = stocks.sort_values(["date", "security_id"])
    coverage["daily_stocks"]["saved_rows"] = len(stocks)

    for name, table in (("universe_membership", members), ("security_links", link_history),
                        ("issuer_history", issuers), ("daily_stocks", stocks)):
        _save_parquet(output / f"{name}.parquet", table)
    for name, date in (("corporate_events", "date"), ("delistings", "dlstdt")):
        events = _crsp_tables(paths["crsp"], name).rename(columns={
            "permno": "security_id", "permco": "issuer_id", date: "effective_date", "dclrdt": "declared_date",
        })
        events = events.loc[events.effective_date.le(end) & events.security_id.isin(allowed)]
        _save_parquet(output / f"crsp_{name}.parquet", events)
    distributions = pd.read_parquet(paths["optionmetrics"] / "optionmetrics_distributions.parquet").rename(
        columns={"secid": "option_security_id", "ex_date": "effective_date"})
    _save_parquet(output / "optionmetrics_distributions.parquet", distributions)
    return stocks, members, issuers, links, coverage


def _normalize_eps(root, extract, output, end, issuers, links, allowed, coverage):
    raw = root / extract["raw_directories"]["ibes"]
    for filename, name, fields, series in (
        ("eps_forecasts", "analyst_records", {"estimator": "broker_id", "analys": "analyst_id",
         "fpedats": "fiscal_period", "fpi": "forecast_horizon", "value": "forecast_eps",
         "report_curr": "currency", "pdf": "reported_eps_basis"}, ["broker_id", "analyst_id", "forecast_horizon"]),
        ("eps_actuals", "earnings_actuals", {"pends": "fiscal_period", "pdicity": "periodicity",
         "value": "actual_eps", "curr_act": "currency"}, ["periodicity"]),
    ):
        audit = coverage[name] = {}
        frame = pd.read_parquet(raw / f"{filename}.parquet").rename(columns={
            "ticker": "ibes_ticker", "anndats": "issue_date", "actdats": "activation_date", **fields,
        })
        if name == "analyst_records":
            frame = frame.astype({"broker_id": "Int64", "analyst_id": "Int64"})
        keys = ["ibes_ticker", "fiscal_period", "measure", "currency", *series,
                "issue_date", "anntims", "activation_date", "acttims"]
        frame = _table_records(frame, keys, audit, nullable_keys=("anntims", "acttims"))
        if name == "analyst_records":
            frame["reviewed_at"] = frame.pop("revdats") + pd.to_timedelta(frame.pop("revtims"), errors="coerce")
        frame["issued_at"] = frame.issue_date + pd.to_timedelta(frame.pop("anntims"), errors="coerce")
        frame["activated_at"] = frame.activation_date + pd.to_timedelta(frame.pop("acttims"), errors="coerce")
        frame["available_at"] = frame[["issued_at", "activated_at"]].max(axis=1, skipna=False)
        frame["available_date"] = frame[["issue_date", "activation_date"]].max(axis=1)
        audit["activation_before_issue"] = int(frame.activation_date.lt(frame.issue_date).sum())
        audit["after_common_end"] = int(frame.available_date.gt(end).sum())
        frame = _attach_identity(frame.loc[frame.available_date.le(end)], links, issuers, allowed,
                                 "ibes_ticker", "available_date", audit)
        audit["saved_rows"] = len(frame)
        _save_parquet(output / f"{name}.parquet", frame.sort_values(["available_date", "security_id"]))


# Build daily stock features on a shared trading calendar and apply dated membership.
def _stock_features(stocks, members, start, end, settings):
    sessions = pd.DatetimeIndex(stocks.date.unique()).sort_values()
    calendar = pd.DataFrame({"signal_date": sessions})
    calendar["previous_session"] = calendar.signal_date.shift()
    calendar["earliest_entry_date"] = calendar.signal_date.shift(-1)
    calendar = calendar.loc[calendar.signal_date.between(start, end)].reset_index(drop=True)
    if calendar.empty:
        raise ValueError("The extract has no stock sessions in its common sample period.")
    cutoff = pd.Timedelta(settings["signal_cutoff_et"])
    calendar["signal_cutoff"] = (calendar.signal_date + cutoff).dt.tz_localize("America/New_York")

    returns = stocks.pivot(index="date", columns="security_id", values="stock_return").reindex(sessions)
    volumes = stocks.pivot(index="date", columns="security_id", values="volume").reindex(sessions)
    prices = stocks.pivot(index="date", columns="security_id", values="stock_price").reindex(sessions)
    controls = {
        "return_1d": returns,
        **{f"return_{window}d": (1 + returns).rolling(window).apply(np.prod, raw=True) - 1
           for window in settings["stock_windows"]},
        "realized_volatility": returns.rolling(20).std() * np.sqrt(252),
        "mean_share_volume": volumes.rolling(20).mean(),
        "stock_drawdown_20d": prices / prices.rolling(20).max().where(lambda value: value.gt(0)) - 1,
    }
    # Lookup only in-sample securities rather than materializing the empty cells of the pivot.
    fields = ["security_id", "issuer_id", "date", "stock_price", "price_is_quote_average", "volume",
              "share_adjustment_factor", "eps_factor_basis"]
    frame = stocks.loc[stocks.date.between(start, end) & stocks.issuer_id.notna(), fields].rename(
        columns={"date": "signal_date", "volume": "share_volume"}
    )
    frame = frame.merge(members[["security_id", "issuer_id", "member_from", "member_through"]],
                        on=["security_id", "issuer_id"], validate="many_to_many")
    frame = frame.loc[frame.signal_date.between(frame.member_from, frame.member_through)].copy()
    if frame.duplicated(["issuer_id", "signal_date"]).any():
        raise ValueError("Dated membership assigns multiple rows to an issuer on the same session.")
    rows = sessions.get_indexer(frame.signal_date)
    for name, panel in controls.items():
        columns = panel.columns.get_indexer(frame.security_id)
        frame[name] = panel.to_numpy(dtype=float, na_value=np.nan)[rows, columns]
    frame["stock_price"] = frame.stock_price.where(frame.stock_price.gt(0))
    frame["stock_volume_ratio_20d"] = frame.share_volume / frame.mean_share_volume.where(frame.mean_share_volume.gt(0))
    for flag, source in (("stock_price_missing", "stock_price"), ("stock_window_missing", "realized_volatility"),
                         ("stock_volume_missing", "mean_share_volume")):
        frame[flag] = frame[source].isna()
    return calendar, frame.sort_values(SIGNAL_KEYS).reset_index(drop=True)


# Preserve the share basis of each EPS observation and use the first known actual per period.
def _eps_with_basis(records, stocks, value):
    factors = stocks[["security_id", "date", "share_adjustment_factor", "eps_factor_basis"]]
    factors = factors.loc[factors.share_adjustment_factor.gt(0)].rename(columns={"date": "factor_date"})
    records = records.astype({"security_id": "int64"})
    joined = pd.merge_asof(
        records.sort_values("issue_date"), factors.astype({"security_id": "int64"}).sort_values("factor_date"),
        left_on="issue_date", right_on="factor_date", by="security_id",
    )
    joined["eps_base"] = joined[value] / joined.share_adjustment_factor
    return joined.drop(columns=["factor_date", "share_adjustment_factor"])


def _prepare_analyst_history(output, stocks, extract, settings):
    params = {item["name"]: item["params"] for item in extract["queries"] if item["name"] in
              {"eps_forecasts", "eps_actuals"}}
    forecast = pd.read_parquet(output / "analyst_records.parquet")
    actual = pd.read_parquet(output / "earnings_actuals.parquet")
    periodicity = params["eps_actuals"]["periodicity"]
    forecasts = forecast.loc[forecast.forecast_horizon.eq(params["eps_forecasts"]["fpi"])].assign(periodicity=periodicity)
    forecasts = forecasts.dropna(subset=EPS_KEYS + ["analyst_id", "forecast_eps"])
    forecasts = _eps_with_basis(forecasts, stocks, "forecast_eps")
    forecasts = forecasts.sort_values(FORECAST_ORDER, na_position="first").reset_index(drop=True)
    forecasts["record_priority"] = np.arange(len(forecasts), dtype=np.int64)
    actual = _eps_with_basis(actual.loc[actual.periodicity.eq(periodicity)].dropna(subset=EPS_KEYS), stocks, "actual_eps")
    actual = actual.sort_values(["available_date", "available_at", "issue_date", "issued_at"]).drop_duplicates(EPS_KEYS)
    releases = actual[EPS_KEYS + ["issue_date", "available_date", "eps_base", "eps_factor_basis"]].rename(columns={
        "issue_date": "actual_issue_date", "available_date": "actual_available_date",
        "eps_base": "actual_base", "eps_factor_basis": "actual_factor_basis",
    })
    matched = forecasts.merge(releases, on=EPS_KEYS, how="inner", validate="many_to_one")
    matched = matched.loc[matched.available_date.lt(matched.actual_issue_date)].sort_values("record_priority")
    matched = matched.drop_duplicates(EPS_KEYS + ["analyst_id"], keep="last")
    comparable = matched.loc[(matched.eps_factor_basis == matched.actual_factor_basis)
                             & matched.eps_base.notna() & matched.actual_base.notna()].copy()
    comparable["absolute_error_base"] = (comparable.eps_base - comparable.actual_base).abs()
    timely = comparable.loc[comparable.issue_date.ge(
        comparable.actual_issue_date - pd.Timedelta(days=settings["max_forecast_age_days"]))]
    consensus = timely.groupby(EPS_KEYS).agg(
        pre_release_eps=("eps_base", "mean"), surprise_forecast_available_date=("available_date", "max"))
    releases = releases.join(consensus, on=EPS_KEYS, validate="one_to_one")
    releases["surprise"] = releases.actual_base - releases.pre_release_eps
    releases["yoy_change"] = np.nan
    series = [column for column in EPS_KEYS if column != "fiscal_period"]
    tolerance = pd.Timedelta(days=30)
    for _, history in releases.dropna(subset=["actual_base"]).groupby(series, sort=False):
        for row in history.itertuples():
            gap = (history.fiscal_period - (row.fiscal_period - pd.DateOffset(years=1))).abs()
            eligible = history.loc[gap.le(tolerance) & history.actual_available_date.lt(row.actual_issue_date)
                                   & history.actual_factor_basis.eq(row.actual_factor_basis)]
            if not eligible.empty:
                nearest = gap.loc[eligible.index].idxmin()
                releases.at[row.Index, "yoy_change"] = row.actual_base - history.at[nearest, "actual_base"]
    return forecasts, releases, comparable


def _last_per_analyst(positions, analysts, priority):
    ordered = positions[np.lexsort((priority[positions], analysts[positions]))]
    names = analysts[ordered]
    if len(names) < 2:
        return ordered
    return ordered[np.r_[names[1:] != names[:-1], True]]


def _average(values):
    values = values[np.isfinite(values)]
    return float(values.mean()) if len(values) else np.nan


def _forecast_revisions(current, previous, analysts, eps, offset):
    _, new, old = np.intersect1d(analysts[current], analysts[previous], return_indices=True, assume_unique=True)
    changes = eps[current[new] - offset] - eps[previous[old] - offset]
    return changes[np.isfinite(changes)]


def _release_state(releases, count):
    known = releases.iloc[:count].drop_duplicates("fiscal_period", keep="last")
    if known.empty:
        return None, np.nan
    known = known.sort_values(["actual_issue_date", "fiscal_period", "actual_available_date", "ibes_ticker"])
    # Keep financial releases with observed EPS for surprise and expected-release timing.
    known = known.loc[known.actual_base.notna()]
    if known.empty:
        return None, np.nan
    lag = (known.actual_issue_date - known.fiscal_period).dt.days
    lag = lag[lag.ge(0)].tail(4)
    return known.iloc[-1], float(lag.median()) if len(lag) >= 2 else np.nan


def _analyst_day_features(signals, forecasts, releases, errors, settings):
    forecasts = forecasts.sort_values(["available_date", "record_priority"])
    releases = releases.sort_values(["actual_available_date", "actual_issue_date", "ibes_ticker"])
    errors = errors.sort_values("actual_available_date")
    issue = forecasts.issue_date.to_numpy(dtype="datetime64[D]")
    available = forecasts.available_date.to_numpy(dtype="datetime64[D]")
    fiscal = forecasts.fiscal_period.to_numpy(dtype="datetime64[D]")
    analysts = forecasts.analyst_id.to_numpy(dtype="int64")
    priority = forecasts.record_priority.to_numpy(dtype="int64")
    values = forecasts.eps_base.to_numpy(dtype=float, na_value=np.nan)
    forecast_basis = forecasts.eps_factor_basis.fillna("").to_numpy()
    release_dates = releases.actual_available_date.to_numpy(dtype="datetime64[D]")
    released_periods = releases.fiscal_period.to_numpy(dtype="datetime64[D]")
    error_dates = errors.actual_available_date.to_numpy(dtype="datetime64[D]")
    error_values = errors.absolute_error_base.to_numpy(dtype=float, na_value=np.nan)
    error_analysts = errors.analyst_id.to_numpy(dtype="int64")
    error_basis = errors.actual_factor_basis.fillna("").to_numpy()
    age_window = np.timedelta64(settings["max_forecast_age_days"], "D")
    revision = np.timedelta64(settings["revision_days"], "D")
    short_revision = np.timedelta64(7, "D")
    accuracy = np.timedelta64(settings["accuracy_days"], "D")
    rows, last_count = [], -1

    for signal in signals.itertuples(index=False):
        day = np.datetime64(signal.signal_date.date(), "D")
        prior, short_prior = day - revision, day - short_revision
        first = available.searchsorted(min(prior, short_prior) - age_window)
        stop = available.searchsorted(day)
        recent = np.arange(first, stop)
        eligible = recent[issue[recent] >= day - age_window]
        count = release_dates.searchsorted(day)
        if count != last_count:
            last_release, typical_lag = _release_state(releases, count)
            past_periods = np.unique(released_periods[:count])
            last_count = count
        eligible = eligible[~np.isin(fiscal[eligible], past_periods)]
        target = fiscal[eligible].min() if len(eligible) else np.datetime64("NaT", "D")
        tracked = recent[fiscal[recent] == target]
        current = _last_per_analyst(eligible[fiscal[eligible] == target], analysts, priority)
        old = _last_per_analyst(tracked[(available[tracked] < prior) & (issue[tracked] >= prior - age_window)],
                               analysts, priority)
        short = _last_per_analyst(
            tracked[(available[tracked] < short_prior) & (issue[tracked] >= short_prior - age_window)],
            analysts, priority)
        eps = values[first:stop].copy()
        # Only compare split-adjusted EPS values from a common CRSP share basis.
        eps[forecast_basis[first:stop] != signal.eps_factor_basis] = np.nan
        current_eps = eps[current - first]
        changes = _forecast_revisions(current, old, analysts, eps, first)
        short_changes = _forecast_revisions(current, short, analysts, eps, first)
        ages = (day - issue[current]).astype(float)
        last_update = available[current].max() if len(current) else np.datetime64("NaT", "D")
        known_errors = np.arange(error_dates.searchsorted(day - accuracy), error_dates.searchsorted(day))
        known_errors = known_errors[np.isin(error_analysts[known_errors], analysts[current])
                                    & (error_basis[known_errors] == signal.eps_factor_basis)]
        _, groups = np.unique(error_analysts[known_errors], return_inverse=True)
        mae = np.bincount(groups, weights=error_values[known_errors]) / np.bincount(groups)
        factor = signal.share_adjustment_factor
        factor = float(factor) if pd.notna(factor) and factor > 0 else np.nan
        price = float(signal.stock_price) if pd.notna(signal.stock_price) else np.nan
        scale = factor / price
        consensus = _average(current_eps) * factor
        valid = current_eps[np.isfinite(current_eps)]
        compatible = last_release is not None and last_release.actual_factor_basis == signal.eps_factor_basis
        rows.append({
            "fiscal_period": pd.Timestamp(target), "consensus_eps": consensus,
            "dispersion_over_price": valid.std(ddof=1) * scale if len(valid) > 1 else np.nan,
            "analyst_count": len(current), "revision_over_price": _average(changes) * scale,
            "revision_pair_count": len(changes), "revision_up_share": _average(changes > 1e-10),
            "revision_down_share": _average(changes < -1e-10),
            "update_count": int((available[tracked] >= prior).sum()), "mean_forecast_age_days": _average(ages),
            "days_since_latest_update": int((day - last_update).astype(int)) if not np.isnat(last_update) else np.nan,
            "stale_forecast_share": _average(ages > settings["stale_days"]), "historical_mae_over_price": _average(mae) * scale,
            "accuracy_analyst_count": len(mae), "latest_forecast_available_date": pd.Timestamp(last_update),
            "latest_accuracy_actual_available_date": pd.Timestamp(error_dates[known_errors].max()) if len(known_errors) else pd.NaT,
            "forward_earnings_yield": consensus / price, "matched_analyst_revision_7d_over_price": _average(short_changes) * scale,
            "analyst_updating_share_7d": _average(available[current] >= short_prior),
            "last_earnings_surprise_over_price": float(last_release.surprise) * scale
            if compatible and pd.notna(last_release.surprise) else np.nan,
            "last_eps_yoy_change_over_price": float(last_release.yoy_change) * scale
            if compatible and pd.notna(last_release.yoy_change) else np.nan,
            "days_since_last_earnings": (signal.signal_date - last_release.actual_issue_date).days if last_release is not None else np.nan,
            "days_to_estimated_earnings": (pd.Timestamp(target) - signal.signal_date).days + typical_lag,
            "last_earnings_available_date": last_release.actual_available_date if last_release is not None else pd.NaT,
            "last_earnings_issue_date": last_release.actual_issue_date if last_release is not None else pd.NaT,
            "surprise_forecast_available_date": last_release.surprise_forecast_available_date if last_release is not None else pd.NaT,
        })
    result = pd.DataFrame(rows)
    for flag, column in (("forecast_missing", "consensus_eps"), ("dispersion_missing", "dispersion_over_price"),
                         ("revision_missing", "revision_over_price"), ("accuracy_missing", "historical_mae_over_price")):
        result[flag] = result[column].isna()
    dates = [column for column in result if column.endswith("_date")] + ["fiscal_period"]
    result[dates] = result[dates].astype("datetime64[ns]")
    counts = ["analyst_count", "revision_pair_count", "update_count", "accuracy_analyst_count"]
    result[counts] = result[counts].astype("int32")
    floats = result.select_dtypes(include="number").columns.difference(counts)
    result[floats] = result[floats].astype("float64")
    return result


# Normalize quotes by contract bucket, preserving a prior-session link across month boundaries.
def _quote_history(quotes, previous_file, previous_date):
    columns = ["date", "contract_id", "security_id", "open_interest"]
    history = quotes[columns]
    if previous_file is not None and previous_file.is_file():
        previous = pd.read_parquet(previous_file, columns=columns,
                                   filters=[("date", "==", previous_date.to_pydatetime())])
        history = pd.concat([previous, history], ignore_index=True)
    return history.rename(columns={"date": "open_interest_date", "open_interest": "prior_open_interest"})


def _quote_features(quotes, stock, schedule, previous_file, previous_date):
    keys = ["contract_id", "security_id"]
    history = _quote_history(quotes, previous_file, previous_date)
    quotes["previous_session"] = quotes.date.map(schedule.set_index("signal_date").previous_session)
    quotes = quotes.merge(history, left_on=["previous_session", *keys], right_on=["open_interest_date", *keys],
                          how="left", validate="many_to_one")
    quotes = quotes.drop(columns="previous_session").merge(
        stock[["security_id", "issuer_id", "signal_date", "stock_price"]].rename(columns={"signal_date": "date"}),
        on=["security_id", "issuer_id", "date"], how="left", validate="many_to_one")
    quotes["dte_days"] = (quotes.expiry - quotes.date).dt.days.astype("Int16")
    standard = quotes.settlement_flag.eq("0") & quotes.contract_size.eq(100)
    quotes["multiplier"] = quotes.contract_size.where(standard).astype("Int16")
    valid = (np.isfinite(quotes.bid) & np.isfinite(quotes.ask) & quotes.bid.ge(0)
             & quotes.ask.gt(0) & quotes.ask.ge(quotes.bid))
    quotes["quote_valid"] = valid.fillna(False).astype(bool)
    quotes["is_call"] = quotes.option_type.eq("C").fillna(False).astype(bool)
    quotes["is_put"] = quotes.option_type.eq("P").fillna(False).astype(bool)
    quotes["trade_type"] = quotes.option_type.map({"C": "long_call", "P": "long_put"}).astype("string")
    usable = (quotes.quote_valid & quotes.multiplier.notna() & (quotes.is_call | quotes.is_put)
              & quotes.dte_days.gt(0) & quotes.stock_price.gt(0))
    quotes["option_feature_eligible"] = usable.fillna(False).astype(bool)
    quotes["premium_mid"] = ((quotes.bid + quotes.ask) / 2).where(quotes.quote_valid)
    quotes["premium_ask_per_contract"] = (quotes.ask * quotes.multiplier).where(quotes.quote_valid)
    quotes["relative_spread"] = (quotes.ask - quotes.bid) / quotes.premium_mid.where(quotes.premium_mid.gt(0))
    quotes["premium_over_stock_price"] = quotes.ask.where(quotes.quote_valid) / quotes.stock_price
    quotes["moneyness"] = quotes.strike / quotes.stock_price - 1
    quotes["log_moneyness"] = np.log((1 + quotes.moneyness).where(quotes.moneyness.gt(-1)))
    intrinsic = (quotes.stock_price - quotes.strike).where(quotes.is_call, quotes.strike - quotes.stock_price)
    quotes["intrinsic_value"] = intrinsic.clip(lower=0).where(quotes.is_call | quotes.is_put)
    quotes["extrinsic_value"] = quotes.premium_mid - quotes.intrinsic_value
    quotes["iv"] = quotes.iv.where(quotes.iv.gt(0) & np.isfinite(quotes.iv))
    quotes["iv_missing"] = quotes.iv.isna()
    quotes["greeks_missing"] = quotes[["delta", "gamma", "vega", "theta"]].isna().any(axis=1)
    quotes["open_interest_missing"] = quotes.prior_open_interest.isna()
    quotes["volume_missing"] = quotes.volume.isna()
    if quotes.open_interest_date.ge(quotes.date).any():
        raise ValueError("Option open interest must come from an earlier session.")
    return quotes.drop(columns="stock_price")


def _surface_features(chain, settings):
    if chain.empty:
        return pd.DataFrame(columns=SIGNAL_KEYS + ["atm_iv", "far_atm_iv", "put_minus_call_iv",
                            "term_structure_iv", "skew_iv", "put_volume_share", "put_open_interest_share"])
    eligible = chain.loc[chain.iv.gt(0)]
    unique = eligible.sort_values(["relative_spread", "contract_id"]).drop_duplicates(
        SIGNAL_KEYS + ["expiry", "strike", "option_type"])
    pairs = unique.pivot(index=SIGNAL_KEYS + ["expiry", "strike", "dte_days", "moneyness"],
                         columns="option_type", values="iv").reindex(columns=["C", "P"]).dropna().reset_index()
    pairs["mean_iv"] = (pairs.C + pairs.P) / 2
    pairs["atm_gap"] = pairs.moneyness.abs()
    tenors = {}
    for name, (target, low, high) in settings["iv_tenors"].items():
        tenor = pairs.loc[pairs.dte_days.between(low, high)].copy()
        tenor["tenor_gap"] = (tenor.dte_days - target).abs()
        tenors[name] = tenor.sort_values(["tenor_gap", "expiry", "atm_gap", "strike"]).drop_duplicates(SIGNAL_KEYS)
    near, far = tenors["near"], tenors["far"]
    result = near[SIGNAL_KEYS + ["mean_iv"]].rename(columns={"mean_iv": "atm_iv"}).copy()
    result["put_minus_call_iv"] = near.P - near.C
    result = result.merge(far[SIGNAL_KEYS + ["mean_iv"]].rename(columns={"mean_iv": "far_atm_iv"}),
                          on=SIGNAL_KEYS, how="outer", validate="one_to_one")
    result["term_structure_iv"] = result.far_atm_iv - result.atm_iv
    wings = eligible[SIGNAL_KEYS + ["expiry", "option_type", "moneyness", "delta", "contract_id", "iv"]].merge(
        near[SIGNAL_KEYS + ["expiry"]], on=SIGNAL_KEYS + ["expiry"], validate="many_to_one")
    wings = wings.loc[(wings.option_type.eq("C") & wings.moneyness.gt(0) & wings.delta.gt(0))
                      | (wings.option_type.eq("P") & wings.moneyness.lt(0) & wings.delta.lt(0))].copy()
    wings["delta_gap"] = (wings.delta.abs() - settings["skew_delta"]).abs()
    wings = wings.sort_values(["delta_gap", "contract_id"]).drop_duplicates(SIGNAL_KEYS + ["option_type"])
    wing_iv = wings.pivot(index=SIGNAL_KEYS, columns="option_type", values="iv").reindex(columns=["C", "P"])
    result = result.join((wing_iv.P - wing_iv.C).rename("skew_iv"), on=SIGNAL_KEYS)
    flows = ["volume", "prior_open_interest"]
    activity = chain.loc[chain.dte_days.between(*settings["option_activity_dte_range"]),
                         SIGNAL_KEYS + ["option_type", *flows]].copy()
    for column in flows:
        activity[column] = activity[column].where(activity[column].ge(0) & np.isfinite(activity[column]))
    totals = activity.groupby(SIGNAL_KEYS + ["option_type"], observed=True)[flows].sum(min_count=1).unstack()
    shares = pd.DataFrame(index=totals.index)
    for column, name in zip(flows, ("put_volume_share", "put_open_interest_share")):
        sides = totals[column].reindex(columns=["P", "C"])
        total = sides.P + sides.C
        shares[name] = sides.P / total.where(total.gt(0))
    return result.join(shares, on=SIGNAL_KEYS, how="outer")


def _month_checkpoint(directory, expected_rows):
    record = artifacts["read_checkpoint"](directory / "_complete.json")
    if record is None or record.get("input_rows") != expected_rows:
        return None
    try:
        observed = {path.name: path.stat().st_size for path in directory.glob("*.parquet")}
        if observed == record.get("files"):
            return record
    except FileNotFoundError:
        return None
    return None


def _normalize_quote_month(root, directory, query, stock, schedule, links, issuers, allowed, settings):
    staging = directory.parent / f".{directory.name}-{uuid4().hex[:8]}"
    staging.mkdir()
    previous = staging / "previous"
    work = staging / "quotes"
    work.mkdir()
    try:
        return _write_quote_month(root, directory, query, stock, schedule, links, issuers, allowed, settings, staging, work)
    finally:
        published = not work.exists()
        if (published or not previous.exists()) and staging.resolve().parent == directory.parent.resolve():
            rmtree(staging)


def _write_quote_month(root, directory, query, stock, schedule, links, issuers, allowed, settings, staging, work):
    buckets = settings["option_partition_buckets"]
    spool = staging / "spool"
    spool.mkdir()
    rows = 0
    with ExitStack() as stack:
        writers = {}
        for filename in query["files"]:
            chunk = pd.read_parquet(root / filename)
            rows += len(chunk)
            if not chunk.date.dropna().dt.strftime("%Y%m").eq(directory.name).all():
                raise ValueError(f"A quote date is outside partition {directory.name}.")
            partition_keys = chunk.optionid.fillna(-1).astype("int64").mod(buckets)
            for bucket, part in chunk.groupby(partition_keys):
                arrow = pa.Table.from_pandas(part, preserve_index=False)
                if bucket not in writers:
                    writers[bucket] = stack.enter_context(
                        pq.ParquetWriter(spool / f"{bucket:03d}.parquet", arrow.schema, compression="zstd"))
                writers[bucket].write_table(arrow)
    if rows != query["rows"]:
        raise ValueError(f"Raw quote count differs from the manifest in {directory.name}.")

    counts = Counter()
    date = schedule.previous_session.min()
    earlier_partition = date.strftime("%Y%m") if pd.notna(date) else None
    for path in sorted(spool.glob("*.parquet")):
        quotes = pd.read_parquet(path).rename(columns=QUOTE_NAMES)
        quotes = quotes.astype({"option_security_id": "Int64", "contract_id": "Int64",
                                "date": "datetime64[ns]", "expiry": "datetime64[ns]",
                                "last_trade_date": "datetime64[ns]"})
        audit = {}
        quotes = _table_records(quotes, ["contract_id", "date"], audit)
        quotes = _attach_identity(quotes, links, issuers, allowed, "option_security_id", "date", audit)
        quotes["strike"] = quotes.strike / 1000
        file = f"bucket_{path.stem}.parquet"
        earlier_file = (directory.parent / earlier_partition / file
                        if earlier_partition is not None and earlier_partition != directory.name else None)
        enriched = _quote_features(quotes, stock, schedule, earlier_file, date)
        audit.update(saved_rows=len(enriched), eligible_feature_rows=int(enriched.option_feature_eligible.sum()),
                     invalid_quote_rows=int((~enriched.quote_valid).sum()),
                     unknown_multiplier_rows=int(enriched.multiplier.isna().sum()))
        counts.update(audit)
        _save_parquet(work / file, enriched.sort_values(["date", "contract_id"]))
        path.unlink()

    fields = ["date", "security_id", "issuer_id", "contract_id", "option_type", "strike", "expiry",
              "iv", "delta", "dte_days", "moneyness", "relative_spread", "volume", "prior_open_interest"]
    parts = sorted(work.glob("bucket_*.parquet"))
    chain = (pd.read_parquet(parts, columns=fields, filters=[("option_feature_eligible", "==", True)])
             if parts else pd.DataFrame(columns=fields))
    surface = _surface_features(chain.rename(columns={"date": "signal_date"}), settings)
    _save_parquet(work / "_issuer_surface.parquet", surface)
    record = {"input_rows": rows, "coverage": dict(counts),
              "files": {path.name: path.stat().st_size for path in sorted(work.glob("*.parquet"))}}
    artifacts["write_json"](work / "_complete.json", record)
    artifacts["publish_partition"](work, directory)
    return record


# Build same-close market features and explicit one- and five-session option changes.
def _market_features(root, extract, calendar, data_settings):
    result = calendar[["signal_date", "signal_cutoff"]].copy()
    for symbol, default_column, release_offset in (
        ("spx", "SPX", "16:00:00"), ("vix", "CLOSE", "16:16:00"),
    ):
        record = extract["market"][symbol]
        payload = (root / record["path"]).read_bytes()
        if sha256(payload).hexdigest() != record["sha256"]:
            raise ValueError(f"{symbol.upper()} does not match the extract manifest.")
        column = data_settings.get("market_sources", {}).get(symbol, {}).get("close_column", default_column)
        source = pd.read_csv(BytesIO(payload), usecols=["DATE", column])
        source["date"] = pd.to_datetime(source.DATE, format="%m/%d/%Y")
        price = source.set_index("date")[column].sort_index()
        if not price.index.is_unique or not (np.isfinite(price) & price.gt(0)).all():
            raise ValueError(f"{symbol.upper()} must have unique dates and positive closes.")
        if symbol == "spx":
            market = pd.DataFrame({
                "spx_return_5d": price.pct_change(5, fill_method=None),
                "spx_return_20d": price.pct_change(20, fill_method=None),
                "spx_realized_volatility_20d": price.pct_change(fill_method=None).rolling(20).std() * np.sqrt(252),
                "spx_drawdown_60d": price / price.rolling(60).max() - 1,
            })
        else:
            level = price / 100
            market = pd.DataFrame({"vix_level": level, "vix_change_5d": level.diff(5)})
        known_at = f"{symbol}_available_at"
        market[known_at] = (market.index + pd.Timedelta(release_offset)).tz_localize("America/New_York")
        result = pd.merge_asof(result, market, left_on="signal_cutoff", right_on=known_at, direction="backward")
        if not result[known_at].le(result.signal_cutoff).all():
            raise ValueError(f"The extract needs a {symbol.upper()} close available by every signal.")
    return result


def _prior_iv_percentiles(history, days, minimum):
    values = history.atm_iv.to_numpy(dtype=float, na_value=np.nan)
    dates = history.signal_date.to_numpy(dtype="datetime64[D]")
    starts = dates.searchsorted(dates - np.timedelta64(days, "D"))
    ranks = np.full(len(values), np.nan)
    for index, (value, start) in enumerate(zip(values, starts)):
        previous = values[start:index]
        previous = previous[np.isfinite(previous)]
        if np.isfinite(value) and len(previous) >= minimum:
            ranks[index] = ((previous < value).sum() + 0.5 * (previous == value).sum()) / len(previous)
    return ranks


def _add_option_context(stock, monthly, calendar, settings):
    fields = ["atm_iv", "far_atm_iv", "put_minus_call_iv", "term_structure_iv",
              "skew_iv", "put_volume_share", "put_open_interest_share"]
    surface = pd.concat(monthly, ignore_index=True) if monthly else stock[SIGNAL_KEYS].iloc[:0].copy()
    for column in fields:
        surface[column] = surface[column].astype("float64") if column in surface else np.nan
    daily = stock.merge(surface, on=SIGNAL_KEYS, how="left", validate="one_to_one").sort_values(SIGNAL_KEYS)
    daily = daily.reset_index(drop=True)
    daily["atm_iv_minus_realized_vol"] = daily.atm_iv - daily.realized_volatility
    by_date = calendar.set_index("signal_date")
    current = daily.set_index(SIGNAL_KEYS)[SURFACE_LEVELS]
    for lag in (1, 5):
        old_dates = daily.signal_date.map(by_date.index.to_series().shift(lag))
        prior_keys = pd.MultiIndex.from_arrays([daily.security_id, daily.issuer_id, old_dates], names=SIGNAL_KEYS)
        changes = current.to_numpy() - current.reindex(prior_keys).to_numpy()
        daily[[f"{column}_change_{lag}d" for column in SURFACE_LEVELS]] = changes
    for column in SURFACE_LEVELS:
        daily[f"{column}_change"] = daily[f"{column}_change_5d"]
        daily[f"{column}_missing"] = daily[column].isna()
    daily["atm_iv_percentile"] = np.nan
    for _, history in daily.groupby(["security_id", "issuer_id"], sort=False):
        daily.loc[history.index, "atm_iv_percentile"] = _prior_iv_percentiles(
            history, settings["iv_history_days"], settings["min_prior_iv_observations"])
    return daily


def _write_daily_features(output, daily, forecasts, releases, errors, settings):
    directory = output / "daily_features"
    directory.mkdir(exist_ok=True)
    groups = [frame.groupby(["security_id", "issuer_id"], sort=False) for frame in (forecasts, releases, errors)]
    counts = Counter()
    pending = {}
    try:
        with ExitStack() as stack:
            writers = {}
            for identity, stock in daily.groupby(["security_id", "issuer_id"], sort=False):
                inputs = [group.get_group(identity) if identity in group.indices else group.obj.iloc[:0]
                          for group in groups]
                earnings = _analyst_day_features(stock, *inputs, settings)
                frame = pd.concat([stock.reset_index(drop=True), earnings], axis=1)
                dates = ["latest_forecast_available_date", "latest_accuracy_actual_available_date",
                         "last_earnings_available_date"]
                if any(frame[column].ge(frame.signal_date).any() for column in dates):
                    raise ValueError(f"Analyst information crosses the cutoff for {identity}.")
                for year, partition in frame.groupby(frame.signal_date.dt.year, sort=False):
                    arrow = pa.Table.from_pandas(partition, preserve_index=False)
                    if year not in writers:
                        pending[year] = directory / f".{year}.part"
                        writers[year] = stack.enter_context(pq.ParquetWriter(
                            pending[year], arrow.schema, compression="zstd"))
                    writers[year].write_table(arrow)
                    counts[year] += len(partition)
        for year, path in pending.items():
            path.replace(directory / f"{year}.parquet")
    finally:
        for path in pending.values():
            path.unlink(missing_ok=True)
    return {str(year): count for year, count in sorted(counts.items())}


# Resolve source lineage before writing any normalized artifacts.
def _validate_normalization(settings, extract):
    cutoff = time.fromisoformat(settings["signal_cutoff_et"])
    if cutoff.tzinfo or cutoff < time(16):
        raise ValueError("The signal cutoff must be at or after 16:00 ET.")
    for field in ("option_partition_buckets", "revision_days", "stale_days",
                  "max_forecast_age_days", "accuracy_days", "iv_history_days", "min_prior_iv_observations"):
        if type(settings[field]) is not int or settings[field] < 1:
            raise ValueError(f"normalization.{field} must be a positive integer.")
    windows = settings["stock_windows"]
    if (not {5, 20}.issubset(windows) or len(set(windows)) != len(windows)
            or any(type(window) is not int or window < 2 for window in windows)):
        raise ValueError("Stock windows must be distinct session counts and include 5 and 20.")
    ceiling = extract["option_history_days"]
    tenors = settings["iv_tenors"]
    if set(tenors) != {"near", "far"} or any(not 0 < low <= target <= high <= ceiling
                                            for target, low, high in tenors.values()):
        raise ValueError("Configure near and far IV tenors within the downloaded option maturity range.")
    low, high = settings["option_activity_dte_range"]
    if not 0 < low <= high <= ceiling or not 0 < settings["skew_delta"] < 1:
        raise ValueError("The activity maturity range and skew delta must be valid for the extract.")


def _quote_queries(extract):
    queries = {query["name"].removeprefix("options_"): query for query in extract["queries"]
               if query["name"].startswith("options_")}
    months = [month.strftime("%Y%m") for month in pd.period_range(*extract["sample_period"], freq="M")]
    files = [path for query in queries.values() for path in query["files"]]
    if (sorted(queries) != months or sorted(files) != sorted(extract["option_files"])
            or len(set(files)) != len(files)):
        raise ValueError("The extract needs one quote query per sample month and a consistent option file list.")
    return queries


def _run_normalization(root, output, extract_path, extract, data_settings, settings):
    quotes = output / "daily_option_panel"
    quotes.mkdir(exist_ok=True)
    manifest_path = output / "normalization.json"
    scope = {"schema_version": 1, "extraction_sha256": sha256(extract_path.read_bytes()).hexdigest(),
             "settings": settings, "market_sources": data_settings.get("market_sources", {})}
    plan_path = output / "plan.json"
    if plan_path.is_file():
        if json.loads(plan_path.read_text(encoding="utf-8")) != scope:
            raise ValueError("The output folder belongs to another normalization scope. Set a new dataset_name.")
    elif any(quotes.iterdir()):
        raise ValueError("The existing option partitions need their matching normalization plan.")
    else:
        artifacts["write_json"](plan_path, scope)

    queries = _quote_queries(extract)
    cached = {month: _month_checkpoint(quotes / month, query["rows"]) for month, query in queries.items()}
    if manifest_path.is_file() and all(cached.values()):
        saved = json.loads(manifest_path.read_text(encoding="utf-8"))
        if all((output / file).is_file() for file in saved["files"]):
            logger.info("Reusing daily features and %s completed option months.", len(cached))
            return manifest_path
    manifest_path.unlink(missing_ok=True)

    start, end = map(pd.Timestamp, extract["sample_period"])
    stocks, members, issuers, links, coverage = _normalize_core(root, extract, output, end)
    calendar, stock = _stock_features(stocks, members, start, end, settings)
    _save_parquet(output / "signal_calendar.parquet", calendar)
    _save_parquet(output / "market_features.parquet", _market_features(root, extract, calendar, data_settings))
    logger.info("Preparing daily signals for %s issuers across %s sessions.", members.issuer_id.nunique(),
                format(len(calendar), ","))

    stock_month = stock.signal_date.dt.strftime("%Y%m")
    calendar_month = calendar.signal_date.dt.strftime("%Y%m")
    months, monthly = {}, []
    changed = set()
    allowed = set(members.security_id)
    for month, query in sorted(queries.items()):
        directory = quotes / month
        schedule = calendar.loc[calendar_month.eq(month)]
        before = schedule.previous_session.min()
        previous_month = before.strftime("%Y%m") if pd.notna(before) else None
        record = cached[month]
        incomplete = record is None
        if incomplete or (previous_month != month and previous_month in changed):
            record = _normalize_quote_month(root, directory, query, stock.loc[stock_month.eq(month)], schedule,
                                            links["optionmetrics"], issuers, allowed, settings)
            if incomplete:
                changed.add(month)
            logger.debug("Normalized %s with %s option quotes.", month, format(record["coverage"].get("saved_rows", 0), ","))
        months[month] = record
        values = pd.read_parquet(directory / "_issuer_surface.parquet")
        if not values.empty:
            monthly.append(values)

    _normalize_eps(root, extract, output, end, issuers, links["ibes"], allowed, coverage)
    forecasts, releases, errors = _prepare_analyst_history(output, stocks, extract, settings)
    daily = _add_option_context(stock, monthly, calendar, settings)
    logger.info("Building point-in-time features for %s issuer sessions.", format(len(daily), ","))
    daily_rows = _write_daily_features(output, daily, forecasts, releases, errors, settings)
    files = sorted(path.name for path in output.glob("*.parquet")) + [
        f"daily_features/{year}.parquet" for year in daily_rows
    ]
    panel_rows = sum(month["coverage"].get("saved_rows", 0) for month in months.values())
    stored_bytes = sum(sum(month["files"].values()) for month in months.values())
    stored_bytes += sum((output / file).stat().st_size for file in files)
    manifest = {
        **scope, "run_id": extract["run_id"], "frequency": "daily", "sample_period": extract["sample_period"],
        "extraction_manifest": extract_path.relative_to(root).as_posix(),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "files": files, "option_partitions": {"directory": quotes.name, "partition": "quote month",
                                             "bucket": "contract_id modulo option_partition_buckets"},
        "rows": {"daily_features": sum(daily_rows.values()), "daily_option_panel": panel_rows,
                 "signal_calendar": len(calendar), "market_features": len(calendar)},
        "parquet_bytes": stored_bytes,
        "daily_features_by_year": daily_rows, "coverage": coverage, "option_months": months,
        "keys": {"daily_features": SIGNAL_KEYS, "daily_stocks": ["security_id", "date"],
                 "daily_option_panel": ["contract_id", "date"], "market_features": ["signal_date"]},
        "pilot_predictors": {"stock": STOCK_PILOT_FIELDS, "analyst": ANALYST_PILOT_FIELDS,
                             "option": OPTION_PILOT_FIELDS, "market": MARKET_PILOT_FIELDS,
                             "candidate": CANDIDATE_PILOT_FIELDS, "option_leg": LEG_PILOT_FIELDS},
        "metadata_only": ["security_id", "issuer_id", "contract_id", "signal_date", "signal_cutoff",
                          "earliest_entry_date", "previous_session", "member_from", "member_through",
                          "fiscal_period", "last_trade_date", "open_interest", "open_interest_date"],
    }
    artifacts["write_json"](manifest_path, manifest)
    return manifest_path


def normalize_data(project_root, data_settings, settings):
    """Normalize a completed local extract and return the new dataset manifest."""
    root = Path(project_root).resolve()
    run_id = data_settings["run_id"]
    name = settings.get("dataset_name", "daily")
    if any(not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", value) for value in (run_id, name)):
        raise ValueError("Use lowercase letters, digits, underscores, or hyphens for the run ID and dataset name.")
    extract_path = root / "outputs/shared/data_audits" / run_id / "extraction.json"
    if not extract_path.is_file():
        raise FileNotFoundError(f"Finish Step 01 for {run_id} before normalizing.")
    extract = json.loads(extract_path.read_text(encoding="utf-8"))
    if extract["run_id"] != run_id:
        raise ValueError("The extract manifest does not belong to the configured run.")
    _validate_normalization(settings, extract)
    output = (root / "data/processed" / run_id / name).resolve()
    if not output.is_relative_to(root / "data/processed"):
        raise ValueError("The normalized dataset directory must be inside data/processed.")
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(output / ".normalize.lock", timeout=0):
        return _run_normalization(root, output, extract_path, extract, data_settings, settings)
