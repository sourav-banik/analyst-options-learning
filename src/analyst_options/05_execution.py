"""Replay hypothetical signed packages on historical quotes and write after-cost outcomes."""

from datetime import datetime, timezone
from hashlib import sha256
from itertools import groupby
import json
from logging import getLogger
from pathlib import Path
import re
from runpy import run_path

from filelock import FileLock
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


logger = getLogger("analyst_options.execution")
artifacts = run_path(str(Path(__file__).with_name("_artifacts.py")))


EXEC_OPTION_FIELDS = [
    "date", "contract_id", "security_id", "issuer_id", "option_security_id", "option_type", "strike",
    "expiry", "multiplier", "adjustment_factor", "am_settlement", "bid", "ask", "volume", "quote_valid",
]
EXEC_STOCK_FIELDS = ["date", "security_id", "issuer_id", "bid", "ask", "volume",
                     "stock_price", "price_is_quote_average"]
EXEC_LEG_FIELDS = ["candidate_id", "leg_number", "instrument_type", "contract_id", "option_type",
                   "signed_quantity", "strike", "expiry", "multiplier"]
EXEC_CHOICE_FIELDS = ["candidate_id", "signal_date", "trade_type", "first_preferred_horizon", "last_preferred_horizon"]
EXEC_CANDIDATE_FIELDS = ["candidate_id", "signal_date", "security_id", "issuer_id", "trade_type",
                         "planned_entry_date", "expiry", "stock_shares", "cash_collateral", "leg_count"]
EXEC_ORDER_FIELDS = EXEC_CANDIDATE_FIELDS[:5]
EXEC_STOCK_DIV_CODES = {1212, 1222, 1232, 1242, 1252}
EXEC_FILL_REASONS = np.array(["filled", "volume_limit", "invalid_quote", "missing_quote", "changed_terms"])
EXEC_LABEL_SCHEMA = pa.schema([
    ("candidate_id", pa.string()), ("signal_date", pa.timestamp("ns")), ("security_id", pa.int64()),
    ("issuer_id", pa.int64()), ("trade_type", pa.string()), ("holding_sessions", pa.int16()),
    ("planned_entry_date", pa.timestamp("ns")), ("planned_exit_date", pa.timestamp("ns")),
    ("entry_fill_date", pa.timestamp("ns")), ("exit_date", pa.timestamp("ns")),
    ("outcome_through_date", pa.timestamp("ns")), ("realized_holding_sessions", pa.int16()),
    ("entry_status", pa.string()), ("exit_status", pa.string()), ("exit_reason", pa.string()),
    ("entry_leg_prices", pa.list_(pa.float64())), ("exit_leg_prices", pa.list_(pa.float64())),
    ("entry_cashflow", pa.float64()), ("exit_cashflow", pa.float64()),
    ("entry_fees", pa.float64()), ("exit_fees", pa.float64()),
    ("entry_slippage", pa.float64()), ("exit_slippage", pa.float64()),
    ("dividend_cashflow", pa.float64()), ("borrow_cost", pa.float64()), ("committed_capital", pa.float64()),
    ("capital_basis", pa.string()), ("net_pnl", pa.float64()), ("net_return_on_committed_capital", pa.float64()),
    ("assigned_short_contracts", pa.int16()), ("exercised_long_contracts", pa.int16()),
])


# Use only completed monthly inputs. Read the compact quote columns once per signal month.
def _execution_paths(root, data, normalization, candidates, settings):
    run = data["run_id"]
    daily = normalization.get("dataset_name", "daily")
    candidate_name, outcome_name = candidates["dataset_name"], settings["dataset_name"]
    if any(not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", name) for name in (run, daily, candidate_name, outcome_name)):
        raise ValueError("Use lowercase run and dataset names with letters, digits, underscores, or hyphens.")
    processed = root / "data/processed"
    source = (processed / run / daily).resolve()
    candidate_root = (source / candidate_name).resolve()
    output = (candidate_root / outcome_name).resolve()
    if not source.is_relative_to(processed) or candidate_root.parent != source or output.parent != candidate_root:
        raise ValueError("Execution inputs and outputs must be inside the configured processed dataset.")
    return source, candidate_root, output


def _execution_scope(settings, candidate_manifest):
    available = candidate_manifest["holding_sessions"]
    requested = settings["holding_sessions"]
    if requested == "all":
        horizons = available
    elif (isinstance(requested, list) and requested and all(type(value) is int for value in requested)
          and len(requested) == len(set(requested)) and set(requested).issubset(available)):
        horizons = sorted(requested)
    else:
        raise ValueError("Choose 'all' or distinct holding periods present in the candidate manifest.")
    names = settings["strategies"]
    supported = candidate_manifest["strategies"]
    if names != "all" and (not isinstance(names, list) or not names or not set(names).issubset(supported)):
        raise ValueError("Choose 'all' or strategy names from the candidate manifest.")
    for key in ("option_fee_per_contract", "stock_fee_per_share", "option_spread_slippage",
                "stock_spread_slippage", "stock_borrow_annual_rate", "expiry_intrinsic_threshold",
                "expiry_fee_per_contract"):
        if not np.isfinite(settings[key]) or settings[key] < 0:
            raise ValueError(f"execution.{key} must be finite and nonnegative.")
    for key in ("option_volume_share", "stock_volume_share"):
        if settings[key] is not None and not 0 < settings[key] <= 1:
            raise ValueError(f"execution.{key} must be null or in (0, 1].")
    for key in ("short_option_collateral_fraction", "short_stock_collateral_fraction"):
        if not np.isfinite(settings[key]) or settings[key] <= 0:
            raise ValueError(f"execution.{key} must be finite and positive.")
    if type(settings["exit_retry_sessions"]) is not int or settings["exit_retry_sessions"] < 0:
        raise ValueError("Exit retry sessions must be a nonnegative integer.")
    period = pd.DatetimeIndex(settings["signal_period"] or candidate_manifest["signal_period"])
    if len(period) != 2 or period.isna().any() or period[0] > period[1]:
        raise ValueError("Supply two ordered signal dates.")
    manifest_period = pd.DatetimeIndex(candidate_manifest["signal_period"])
    if period[0] < manifest_period[0] or period[1] > manifest_period[1]:
        raise ValueError("The execution signal period must be within candidate coverage.")
    return np.asarray(horizons, dtype=np.int16), list(supported) if names == "all" else names, period


def _read_choice_month(directory, counts, dates, names, horizons):
    for name in ("candidates", "legs", "choices"):
        path = directory / f"{name}.parquet"
        if path.stat().st_size != counts[name]["bytes"] or pq.read_metadata(path).num_rows != counts[name]["rows"]:
            raise ValueError(f"The completed Step 04 files changed in {directory.name}.")
    filters = [("signal_date", ">=", dates[0]), ("signal_date", "<=", dates[-1])]
    choices = pd.read_parquet(directory / "choices.parquet", columns=EXEC_CHOICE_FIELDS,
                              filters=[*filters, ("trade_type", "in", names)])
    index = np.searchsorted(horizons, choices.first_preferred_horizon.to_numpy(), side="left")
    choices = choices.loc[(index < len(horizons))
                          & (horizons[np.minimum(index, len(horizons) - 1)] <= choices.last_preferred_horizon)].copy()
    if choices.empty:
        return choices, pd.DataFrame(columns=EXEC_CANDIDATE_FIELDS), pd.DataFrame(columns=EXEC_LEG_FIELDS)
    candidates = pd.read_parquet(directory / "candidates.parquet", columns=EXEC_CANDIDATE_FIELDS,
                                 filters=[*filters, ("trade_type", "in", names)])
    selected = set(choices.candidate_id)
    candidates = candidates.loc[candidates.candidate_id.isin(selected)]
    legs = pd.read_parquet(directory / "legs.parquet", columns=EXEC_LEG_FIELDS, filters=filters)
    legs = legs.loc[legs.candidate_id.isin(selected)]
    if candidates.candidate_id.nunique() != len(candidates) or set(candidates.candidate_id) != selected:
        raise ValueError(f"Invalid candidate identifiers in {directory.name}.")
    return choices, candidates, legs


def _execution_events(source, sessions):
    crsp = pd.read_parquet(source / "crsp_corporate_events.parquet")
    ciz_cash = crsp.get("ciz_ordinary_cash", pd.Series(False, index=crsp.index))
    ordinary = (crsp.distcd.isin(EXEC_STOCK_DIV_CODES) | ciz_cash.eq(True)).fillna(False)
    ordinary &= (crsp.facpr.eq(0) & crsp.facshr.eq(0)
                 & crsp.acperm.fillna(0).eq(0) & crsp.accomp.fillna(0).eq(0)).fillna(False)
    valid_cash = ordinary & crsp.divamt.gt(0).fillna(False) & np.isfinite(crsp.divamt).fillna(False)
    option = pd.read_parquet(source / "optionmetrics_distributions.parquet")
    option = option.loc[~option.cancel_flag.eq("1").fillna(False)]
    option_cash = (option.distr_type.eq("1") & option.adj_factor.eq(1) & option.liquid_flag.eq("0")
                   & option.link_secid.eq(0)).fillna(False)
    delist = pd.read_parquet(source / "crsp_delistings.parquet", columns=["security_id", "effective_date", "dlstcd"])
    delist = delist.loc[delist.dlstcd.ne(100).fillna(True), ["security_id", "effective_date"]]

    def event_index(frame, key):
        frame = frame.dropna(subset=[key, "effective_date"])
        return {int(identifier): np.unique(sessions.searchsorted(rows.effective_date))
                for identifier, rows in frame.groupby(key, sort=False)}

    cash = crsp.loc[valid_cash, ["security_id", "effective_date", "divamt"]].dropna()
    cash["session"] = sessions.searchsorted(cash.effective_date)
    cash = cash.groupby(["session", "security_id"], as_index=False).divamt.sum()
    dividends = {int(day): rows.set_index("security_id").divamt
                 for day, rows in cash.groupby("session", sort=True)}
    return (event_index(pd.concat([crsp.loc[~valid_cash, delist.columns], delist]), "security_id"),
            event_index(option.loc[~option_cash], "option_security_id"), dividends)


def _read_execution_options(paths, dates, option_ids):
    filters = [("date", ">=", dates[0]), ("date", "<=", dates[-1]), ("contract_id", "in", option_ids)]
    try:
        return pd.read_parquet(paths, columns=EXEC_OPTION_FIELDS, filters=filters)
    except (OSError, pa.ArrowInvalid) as error:
        logger.debug("Retrying option quotes from %s through %s one file at a time (%s).",
                     dates[0].date(), dates[-1].date(), error)
    # A concurrent Parquet read can fail even when each file is readable on its own.
    # If the serial read also fails, report the exact file and quote window.
    parts = []
    for path in paths:
        try:
            parts.append(pd.read_parquet(path, columns=EXEC_OPTION_FIELDS, filters=filters,
                                         use_threads=False, pre_buffer=False))
        except (OSError, pa.ArrowInvalid) as error:
            raise OSError(f"Could not read normalized option quotes from {path} "
                          f"for {dates[0].date()} through {dates[-1].date()}: {error}") from error
    return pd.concat(parts, ignore_index=True)


def _load_execution_market(source, metadata, sessions, low, high, option_ids, security_ids):
    dates = sessions[low:high + 1]
    buckets = metadata.get("settings", {}).get("option_partition_buckets")
    # Step 03 partitions normalized quotes by contract ID modulo the bucket count.
    needed = ({f"bucket_{int(contract_id) % buckets:03d}.parquet" for contract_id in option_ids}
              if type(buckets) is int and buckets > 0 else None)
    options = {}
    for month in dates.to_period("M").unique():
        label = month.strftime("%Y%m")
        record = metadata["option_months"].get(label)
        paths = [] if record is None else [
            source / "daily_option_panel" / label / name for name in record["files"]
            if name.startswith("bucket_") and (needed is None or name in needed)
        ]
        if not paths or not len(option_ids):
            continue
        subset = dates[dates.to_period("M") == month]
        frame = _read_execution_options(paths, subset, option_ids)
        if frame.duplicated(["date", "contract_id"]).any():
            raise ValueError(f"Duplicate market option keys in {label}.")
        options.update({day: day_rows.set_index("contract_id") for day, day_rows in frame.groupby("date", sort=False)})
    stocks = pd.read_parquet(source / "daily_stocks.parquet", columns=EXEC_STOCK_FIELDS, filters=[
        ("date", ">=", dates[0]), ("date", "<=", dates[-1]), ("security_id", "in", security_ids),
    ])
    return options, {day: rows.set_index("security_id") for day, rows in stocks.groupby("date", sort=False)}


class PackageLegCountError(ValueError):
    """The loaded legs do not match their saved package counts."""


# Each package trades as a unit. Build a grid in leg-number order so pricing can reject the
# whole order when a quote is missing, invalid, or too small for any required leg.
def _execution_legs(candidates, legs):
    keys = candidates.candidate_id
    locations = pd.Series(np.arange(len(keys)), index=keys)
    row = legs.candidate_id.map(locations)
    width = int(candidates.leg_count.max())
    column = legs.leg_number.to_numpy(dtype=int) - 1
    if row.isna().any() or (column < 0).any() or (column >= width).any():
        raise ValueError("A Step 04 leg is outside its saved package.")
    row = row.to_numpy(dtype=int)
    if len(np.unique(row * width + column)) != len(row):
        raise ValueError("Duplicate leg numbers in a package.")
    grids = {}
    for field, dtype, default in (
        ("contract_id", "int64", -1), ("signed_quantity", "int16", 0), ("multiplier", "int16", 0),
        ("strike", "float64", np.nan), ("expiry", "datetime64[ns]", np.datetime64("NaT", "ns")),
        ("option_type", "U1", ""), ("instrument_type", "U6", ""),
    ):
        grid = np.full((len(keys), width), default, dtype=dtype)
        grid[row, column] = legs[field].to_numpy(dtype=dtype, na_value=default)
        grids[field] = grid
    grids["security_id"] = candidates.security_id.to_numpy(dtype=np.int64)
    grids["issuer_id"] = candidates.issuer_id.to_numpy(dtype=np.int64)
    if not np.array_equal((grids["signed_quantity"] != 0).sum(axis=1), candidates.leg_count.to_numpy(dtype=int)):
        raise PackageLegCountError("Step 04 leg counts do not agree with the package.")
    return grids


def _execution_quotes(legs, market, date, positions):
    kind = legs["instrument_type"][positions]
    shape = kind.shape
    values = {name: np.full(shape, np.nan) for name in
              ("bid", "ask", "volume", "option_security_id", "adjustment_factor", "am_settlement")}
    values.update({name: np.zeros(shape, dtype=bool) for name in ("found", "matched", "valid")})
    for is_option, quotes in ((True, market[0].get(date)), (False, market[1].get(date))):
        indices, columns = np.where(kind == ("option" if is_option else "stock"))
        if not len(indices) or quotes is None:
            continue
        rows = positions[indices]
        ids = legs["contract_id"][rows, columns] if is_option else legs["security_id"][rows]
        observed = quotes.reindex(ids)
        found = quotes.index.get_indexer(ids) >= 0
        terms = observed.issuer_id.eq(legs["issuer_id"][rows]).fillna(False).to_numpy(dtype=bool)
        if is_option:
            for field in ("option_type", "strike", "expiry", "multiplier"):
                terms &= observed[field].eq(legs[field][rows, columns]).fillna(False).to_numpy(dtype=bool)
            terms &= observed.security_id.eq(legs["security_id"][rows]).fillna(False).to_numpy(dtype=bool)
        index = (indices, columns)
        values["found"][index] = found
        values["matched"][index] = terms
        valid = observed.quote_valid if is_option else observed.bid.gt(0)
        values["valid"][index] = valid.eq(True).to_numpy(dtype=bool, na_value=False)
        for field in values.keys() & set(observed.columns) - {"valid", "matched", "found"}:
            values[field][index] = observed[field].to_numpy(dtype=float, na_value=np.nan)
    return values


def price_execution_packages(legs, quotes, positions, settings, closing=False):
    """Price whole signed packages at the quoted side and apply fees, slippage and capacity."""
    quantity = legs["signed_quantity"][positions] * (-1 if closing else 1)
    stock = legs["instrument_type"][positions] == "stock"
    active = quantity != 0
    multiplier = legs["multiplier"][positions]
    bid, ask = quotes["bid"], quotes["ask"]
    extra = (ask - bid) * np.where(stock, settings["stock_spread_slippage"], settings["option_spread_slippage"])
    price = np.where(quantity > 0, ask + extra, np.maximum(0, bid - extra))
    valid = quotes["valid"] & np.isfinite(bid) & np.isfinite(ask) & (bid >= 0) & (ask >= bid) & (ask > 0) & (price > 0)
    capacity = np.full(quantity.shape, np.inf)
    for key, mask in (("option_volume_share", ~stock), ("stock_volume_share", stock)):
        participation = settings[key]
        if participation is not None:
            volume = quotes["volume"][mask]
            capacity[mask] = np.floor(np.where(np.isfinite(volume) & (volume > 0), volume, 0) * participation)
    reason = np.zeros(quantity.shape, dtype=np.int8)
    reason[active & (capacity < np.abs(quantity))] = 1
    reason[active & ~valid] = 2
    reason[active & ~quotes["found"]] = 3
    reason[active & quotes["found"] & ~quotes["matched"]] = 4
    status = EXEC_FILL_REASONS[reason.max(axis=1)]
    signed_units = quantity * multiplier
    return {
        "status": status, "price": np.where(active, price, np.nan),
        "cashflow": -np.where(active, price * signed_units, 0).sum(axis=1),
        "fees": (np.abs(quantity) * np.where(stock, settings["stock_fee_per_share"],
                                            settings["option_fee_per_contract"])).sum(axis=1),
        "slippage": np.where(active, np.abs((price - np.where(quantity > 0, ask, bid)) * signed_units), 0).sum(axis=1),
    }


# Use the same opening cash requirement for sizing and return calculation. A filled trade
# without a priced exit keeps its committed capital and a missing realized outcome.
def _stock_mark(market, date, ids):
    daily = market[1].get(date)
    if daily is None:
        return np.full(len(ids), np.nan)
    observed = daily.reindex(ids)
    return observed.stock_price.where(observed.price_is_quote_average.eq(False)).to_numpy(dtype=float, na_value=np.nan)


def _opening_capital(candidates, legs, entry, spot, settings):
    units = legs["signed_quantity"] * legs["multiplier"]
    is_option = legs["instrument_type"] == "option"
    right = legs["option_type"]
    strike = legs["strike"]
    shares = candidates.stock_shares.to_numpy(dtype=float)
    first = candidates.expiry.to_numpy(dtype="datetime64[ns]")
    same_expiry = (~is_option | (legs["expiry"] == first[:, None])).all(axis=1)
    debit = entry["fees"] - entry["cashflow"]
    worst = np.full(len(candidates), np.inf)
    for col in range(strike.shape[1] + 1):
        level = np.zeros(len(candidates)) if col == strike.shape[1] else np.nan_to_num(strike[:, col], nan=0)
        payoff = np.where(right == "C", np.maximum(level[:, None] - strike, 0),
                          np.maximum(strike - level[:, None], 0))
        value = np.where(is_option, payoff * units, 0).sum(axis=1) + shares * level
        worst = np.minimum(worst, value)
    slope = np.where(right == "C", units, 0).sum(axis=1) + shares
    naked_put = candidates.trade_type.eq("short_put").to_numpy()
    proxy = ~same_expiry | (slope < 0) | naked_put
    short_units = np.where(is_option & (units < 0), -units, 0)
    gross_option_collateral = np.where(short_units > 0, short_units * (
        entry["price"] + settings["short_option_collateral_fraction"] * spot[:, None]), 0).sum(axis=1)
    long_stock = np.where((legs["instrument_type"] == "stock") & (units > 0), entry["price"] * units, 0).sum(axis=1)
    short_stock = np.where(shares < 0, -shares * spot * settings["short_stock_collateral_fraction"], 0)
    at_risk = np.where(proxy, np.maximum(debit, 0) + gross_option_collateral + short_stock, debit - worst)
    reserve = candidates.cash_collateral.to_numpy(dtype=float)
    capital = np.maximum.reduce([debit, at_risk, reserve, long_stock, short_stock])
    basis = np.where(proxy, "gross_collateral_proxy", "expiry_risk")
    basis = np.where((units >= 0).all(axis=1) & (shares == 0), "long_debit", basis)
    basis = np.where(shares != 0, np.where(proxy, "stock_collateral_proxy", "stock_and_expiry_risk"), basis)
    basis = np.where(reserve > 0, "cash_secured", basis)
    return capital, basis


def _next_execution_event(ids, index, first, final):
    unique, inverse = np.unique(ids, return_inverse=True)
    results = np.full(len(unique), final, dtype=np.int64)
    for pos, value in enumerate(unique):
        dates = index.get(value)
        if dates is not None:
            start = dates.searchsorted(first)
            if start < len(dates):
                results[pos] = dates[start]
    return results[inverse].reshape(ids.shape)


def _event_limits(candidates, legs, entry_quotes, market, events, sessions, entry_day, last_day):
    crsp_events, option_events, dividends = events
    size = len(candidates)
    ids = legs["security_id"]
    option_ids = np.nan_to_num(entry_quotes["option_security_id"], nan=-1).astype(np.int64)
    no_event = len(sessions)
    first_crsp = _next_execution_event(ids, crsp_events, entry_day, no_event)
    first_option = _next_execution_event(option_ids, option_events, entry_day, no_event).min(axis=1)
    hard_stop = np.minimum(first_crsp, first_option)
    early_call = (legs["option_type"] == "C") & (legs["signed_quantity"] < 0)
    assignment = np.full(size, no_event)
    div_flows = []
    for day, amounts in dividends.items():
        if not entry_day < day <= last_day:
            continue
        amount = amounts.reindex(ids, fill_value=0).to_numpy(dtype=float)
        shares = candidates.stock_shares.to_numpy(dtype=float)
        if np.any((amount > 0) & (shares != 0)):
            div_flows.append((day, amount * shares))
        positions = np.flatnonzero((amount > 0) & early_call.any(axis=1) & (assignment > day))
        if not len(positions):
            continue
        prior_close = sessions[day - 1]
        quote = _execution_quotes(legs, market, prior_close, positions)
        spot = _stock_mark(market, prior_close, ids[positions])
        intrinsic = spot[:, None] - legs["strike"][positions]
        risk = (intrinsic > 0) & ((quote["bid"] - intrinsic <= amount[positions, None])
                                  | ~np.isfinite(quote["bid"])
                                  | ~quote["valid"] | ~quote["matched"])
        # A missing underlying close leaves a dividend assignment decision unresolved.
        risk |= ~np.isfinite(intrinsic)
        exposed = (risk & early_call[positions]).any(axis=1)
        assignment[positions[exposed]] = day
    return hard_stop, assignment, div_flows


def _expiry_values(legs, market, entry_quotes, day, positions, settings):
    spot = _stock_mark(market, day, legs["security_id"][positions])
    is_option = legs["instrument_type"][positions] == "option"
    units = legs["signed_quantity"][positions] * legs["multiplier"][positions]
    right = legs["option_type"][positions]
    strike = legs["strike"][positions]
    expiry_marks = legs["expiry"][positions].copy()
    expiry_marks[~is_option] = np.datetime64("NaT")
    earliest = np.min(np.where(is_option, expiry_marks, np.datetime64("2262-04-11", "ns")), axis=1)
    common = (~is_option | (expiry_marks == earliest[:, None])).all(axis=1)
    pm_terms = (~is_option | (entry_quotes["am_settlement"][positions] == 0)).all(axis=1)
    intrinsic = np.maximum(np.where(right == "C", spot[:, None] - strike, strike - spot[:, None]), 0)
    threshold = settings["expiry_intrinsic_threshold"]
    above_threshold = (intrinsic >= threshold) | np.isclose(intrinsic, threshold, rtol=0, atol=1e-10)
    triggered = is_option & above_threshold & (intrinsic > 0)
    observed = _execution_quotes(legs, market, day, positions)
    # Only the stock leg must still have an executable quote at intrinsic settlement.
    stock_grids = {**legs, "signed_quantity": np.where(legs["instrument_type"] == "stock", legs["signed_quantity"], 0)}
    stock_fills = price_execution_packages(stock_grids, observed, positions, settings, closing=True)
    changed = is_option & observed["found"] & ~observed["matched"]
    for term in ("option_security_id", "adjustment_factor", "am_settlement"):
        first, current = entry_quotes[term][positions], observed[term]
        changed |= is_option & np.isfinite(first) & np.isfinite(current) & (first != current)
    qty = legs["signed_quantity"][positions]
    legs_value = np.where(is_option, np.where(triggered, intrinsic, 0), stock_fills["price"])
    return {
        "valid": common & pm_terms & ~changed.any(axis=1) & np.isfinite(spot) & (spot > 0)
        & (stock_fills["status"] == "filled"),
        "price": legs_value,
        "cashflow": np.where(triggered, intrinsic * units, 0).sum(axis=1) + stock_fills["cashflow"],
        "fees": (np.abs(qty) * triggered).sum(axis=1) * settings["expiry_fee_per_contract"] + stock_fills["fees"],
        "slippage": stock_fills["slippage"],
        "assigned": np.where(triggered, -np.minimum(qty, 0), 0).sum(axis=1),
        "exercised": np.where(triggered, np.maximum(qty, 0), 0).sum(axis=1),
    }


def _fill_prices(prices, counts, mask):
    return [values[:length].tolist() if filled else None
            for values, length, filled in zip(prices, counts, mask)]


def _replay_exit(candidates, legs, market, sessions, positions, entry_day, horizon, entry, entry_quotes,
                 capital, basis, hard_stop, assignment, dividends, settings):
    expected = entry_day + int(horizon)
    final = min(expected + settings["exit_retry_sessions"], len(sessions) - 1)
    selected = candidates.iloc[positions]
    qty = legs["signed_quantity"][positions]
    active = qty != 0
    expiry = selected.expiry.to_numpy(dtype="datetime64[ns]")
    expiry_session = sessions.searchsorted(expiry, side="right") - 1
    known_expiry = expiry <= sessions[-1].to_datetime64()
    valid = entry["status"][positions] == "filled"
    pending = valid.copy()
    state = np.where(valid, "unresolved", "entry_canceled").astype("U32")
    reason = np.where(valid, "retry_window_exhausted", entry["status"][positions]).astype("U32")
    cashflow, fees, slippage = (np.full(len(selected), np.nan) for _ in range(3))
    prices = np.full(qty.shape, np.nan)
    filled_day = np.full(len(selected), -1, dtype=np.int64)
    through = np.full(len(selected), entry_day, dtype=np.int64)
    assigned, exercised = (np.zeros(len(selected), dtype=np.int16) for _ in range(2))
    stop = np.minimum(hard_stop[positions], assignment[positions])

    for day in range(expected, final + 1):
        if not pending.any():
            break
        events = pending & (stop <= day)
        if events.any():
            state[events] = "unresolved"
            reason[events] = np.where(hard_stop[positions][events] <= assignment[positions][events],
                                      "corporate_action", "early_assignment_risk")
            through[events] = stop[events]
            pending[events] = False
        at_expiry = np.flatnonzero(pending & known_expiry & (expiry_session <= day))
        if len(at_expiry):
            closed = _expiry_values(legs, market, entry_quotes, sessions[day], positions[at_expiry], settings)
            ok = at_expiry[closed["valid"]]
            take = closed["valid"]
            state[ok] = "expiry_intrinsic"
            reason[at_expiry] = np.where(take, "expiry_intrinsic", "expiry_unresolved")
            cashflow[ok], fees[ok], slippage[ok] = (closed[name][take] for name in ("cashflow", "fees", "slippage"))
            assigned[ok], exercised[ok] = closed["assigned"][take], closed["exercised"][take]
            prices[ok] = closed["price"][take]
            filled_day[ok] = day
            through[at_expiry] = day
            pending[at_expiry] = False
        open_rows = np.flatnonzero(pending)
        if not len(open_rows):
            continue
        live = positions[open_rows]
        observed = _execution_quotes(legs, market, sessions[day], live)
        for term in ("option_security_id", "adjustment_factor", "am_settlement"):
            first, current = entry_quotes[term][live], observed[term]
            same = ~np.isfinite(first) | ~np.isfinite(current) | (first == current)
            observed["matched"] &= same
        result = price_execution_packages(legs, observed, live, settings, closing=True)
        through[open_rows] = day
        reason[open_rows] = result["status"]
        take = result["status"] == "filled"
        ok = open_rows[take]
        state[ok] = "filled"
        cashflow[ok], fees[ok], slippage[ok] = (result[name][take] for name in ("cashflow", "fees", "slippage"))
        prices[ok] = result["price"][take]
        filled_day[ok] = day
        pending[ok] = False
        pending[open_rows[result["status"] == "changed_terms"]] = False

    resolved = filled_day >= 0
    dividend = np.zeros(len(selected), dtype=float)
    for date, payoff in dividends:
        dividend += np.where(filled_day >= date, payoff[positions], 0)
    exit_dates = pd.Series(sessions.take(np.maximum(filled_day, 0))).where(resolved)
    elapsed = (exit_dates - sessions[entry_day]).dt.days.to_numpy(dtype=float)
    short_stock = np.where((qty < 0) & (legs["instrument_type"][positions] == "stock"),
                           -qty * entry["price"][positions], 0).sum(axis=1)
    borrow = short_stock * settings["stock_borrow_annual_rate"] * elapsed / 365
    entry_fees = entry["fees"][positions]
    entry_cash = entry["cashflow"][positions]
    pnl = np.where(valid, entry_cash - entry_fees + cashflow - fees + dividend - borrow, 0)
    capital = np.where(valid, capital[positions], np.nan)
    data = selected[EXEC_ORDER_FIELDS].reset_index(drop=True)
    data["holding_sessions"] = horizon
    data["planned_entry_date"], data["planned_exit_date"] = sessions[entry_day], sessions[expected]
    data["entry_fill_date"] = pd.Series(sessions[entry_day], index=data.index).where(valid)
    data["exit_date"] = exit_dates
    data["outcome_through_date"] = sessions.take(through)
    data["realized_holding_sessions"] = pd.Series(filled_day - entry_day, dtype="Int16").where(resolved)
    data["entry_status"], data["exit_status"], data["exit_reason"] = entry["status"][positions], state, reason
    counts = active.sum(axis=1)
    data["entry_leg_prices"] = _fill_prices(entry["price"][positions], counts, valid)
    data["exit_leg_prices"] = _fill_prices(prices, counts, resolved)
    data["entry_cashflow"], data["exit_cashflow"] = np.where(valid, entry_cash, np.nan), cashflow
    data["entry_fees"], data["exit_fees"] = np.where(valid, entry_fees, 0), fees
    data["entry_slippage"], data["exit_slippage"] = np.where(valid, entry["slippage"][positions], 0), slippage
    data["dividend_cashflow"], data["borrow_cost"] = np.where(resolved, dividend, np.nan), borrow
    data["committed_capital"] = capital
    data["capital_basis"] = pd.Series(basis[positions]).where(valid)
    data["net_pnl"], data["net_return_on_committed_capital"] = pnl, pnl / capital
    data["assigned_short_contracts"], data["exercised_long_contracts"] = assigned, exercised
    return data


# Replay each candidate and holding period once even when several recipes choose it. All
# recipes then share the same fill, fees, and resolved or unresolved exit state.
def _replay_one_signal(candidates, choices, legs, market, sessions, dates, events, settings):
    candidates = candidates.reset_index(drop=True)
    grid = _execution_legs(candidates, legs)
    rows = np.arange(len(candidates))
    entry_date = candidates.planned_entry_date.iloc[0]
    entry_day = sessions.get_indexer([entry_date])[0]
    if entry_day < 0 or not candidates.planned_entry_date.eq(entry_date).all():
        raise ValueError("The signal has an inconsistent or unavailable entry date.")
    entry_quotes = _execution_quotes(grid, market, entry_date, rows)
    entry = price_execution_packages(grid, entry_quotes, rows, settings)
    spot = _stock_mark(market, entry_date, grid["security_id"])
    capital, basis = _opening_capital(candidates, grid, entry, spot, settings)
    last_day = min(entry_day + max(dates) + settings["exit_retry_sessions"], len(sessions) - 1)
    hard_stop, assignment, dividends = _event_limits(
        candidates, grid, entry_quotes, market, events, sessions, entry_day, last_day)
    opened = entry["status"] == "filled"
    entry["status"] = entry["status"].astype("U32")
    entry["status"][opened & (~np.isfinite(capital) | (capital <= 0))] = "unavailable_collateral"
    entry["status"][opened & (hard_stop <= entry_day)] = "corporate_action"
    for duration, planned_exit in sorted(dates.items()):
        live = choices.loc[choices.first_preferred_horizon.le(duration) & choices.last_preferred_horizon.ge(duration)]
        if live.empty:
            continue
        if sessions[entry_day + duration] != planned_exit:
            raise ValueError("The holding schedule disagrees with the trading calendar.")
        selected = np.flatnonzero(candidates.candidate_id.isin(live.candidate_id.unique()))
        if len(selected):
            yield _replay_exit(candidates, grid, market, sessions, selected, entry_day, duration, entry, entry_quotes,
                               capital, basis, hard_stop, assignment, dividends, settings)


def _replay_candidate_month(source, normalized, sessions, choices, candidates, legs, schedule, events, settings):
    if choices.empty:
        return
    low = int(sessions.searchsorted(candidates.planned_entry_date.min()))
    high = min(int(sessions.searchsorted(schedule.planned_exit_date.max())) + settings["exit_retry_sessions"],
               len(sessions) - 1)
    option_ids = legs.contract_id.dropna().astype("int64").unique().tolist()
    stock_ids = candidates.security_id.dropna().astype("int64").unique().tolist()
    market = _load_execution_market(source, normalized, sessions, low, high, option_ids, stock_ids)
    date_by_candidate = candidates.set_index("candidate_id").signal_date
    legs = legs.assign(signal_date=legs.candidate_id.map(date_by_candidate))
    legs_by_day = legs.groupby("signal_date", sort=False)
    choices_by_day = choices.groupby("signal_date", sort=False)
    schedule_by_day = schedule.groupby("signal_date", sort=False)
    for date, eligible in candidates.groupby("signal_date", sort=True):
        calendar = schedule_by_day.get_group(date).set_index("holding_sessions").planned_exit_date.to_dict()
        yield from _replay_one_signal(eligible, choices_by_day.get_group(date), legs_by_day.get_group(date),
                                      market, sessions, calendar, events, settings)


def _execution_checkpoint(directory, month):
    record = artifacts["read_checkpoint"](directory / f"{month}.json")
    if record is None or not isinstance(record.get("exit_status_counts"), dict):
        return None
    label = directory / f"{month}.parquet"
    try:
        if label.stat().st_size == record.get("bytes") and pq.read_metadata(label).num_rows == record.get("rows"):
            return record
    except (FileNotFoundError, pa.ArrowInvalid):
        return None
    return None


def _save_execution_month(directory, month, payloads):
    label = directory / f"{month}.parquet"
    counts = {}
    with artifacts["atomic_output"](label) as pending:
        with pq.ParquetWriter(pending, EXEC_LABEL_SCHEMA, compression="zstd") as writer:
            # Buffer one signal date at a time. Sort repeated packages by horizon before writing
            # so the execution archive remains compact and predictable to read.
            frames = (frame for frame in payloads if not frame.empty)
            for _, day in groupby(frames, key=lambda frame: frame.signal_date.iat[0]):
                tables = []
                for frame in day:
                    for status, count in frame.exit_status.value_counts().items():
                        counts[status] = counts.get(status, 0) + int(count)
                    tables.append(pa.Table.from_pandas(frame, schema=EXEC_LABEL_SCHEMA, preserve_index=False))
                table = pa.concat_tables(tables).sort_by([("candidate_id", "ascending"), ("holding_sessions", "ascending")])
                writer.write_table(table, row_group_size=200_000)
        record = {"file": label.name, "rows": pq.read_metadata(pending).num_rows,
                  "bytes": pending.stat().st_size, "exit_status_counts": counts}
    artifacts["write_json"](directory / f"{month}.json", record)
    return record


def _run_execution(root, source, candidate_root, output, normalized, candidate_path, candidate_manifest, settings, scope):
    horizons, names, period = scope
    plan = {
        "schema_version": 1,
        "candidate_sha256": sha256(candidate_path.read_bytes()).hexdigest(),
        "normalization_sha256": sha256((source / "normalization.json").read_bytes()).hexdigest(),
        "settings": settings,
    }
    plan_path = output / "plan.json"
    if plan_path.is_file():
        if json.loads(plan_path.read_text(encoding="utf-8")) != plan:
            raise ValueError("This output belongs to another simulation scope. Set a new execution.dataset_name.")
    else:
        if any(output.glob("??????.parquet")):
            raise ValueError("Existing outcomes require their matching execution plan.json.")
        artifacts["write_json"](plan_path, plan)
    sessions = pd.DatetimeIndex(pd.read_parquet(source / "signal_calendar.parquet", columns=["signal_date"]).signal_date)
    if not sessions.is_monotonic_increasing or not sessions.is_unique:
        raise ValueError("The normalized trading calendar must be strictly ordered.")
    schedule = pd.read_parquet(candidate_root / candidate_manifest["holding_schedule"], filters=[
        ("signal_date", ">=", period[0]), ("signal_date", "<=", period[1]),
        ("holding_sessions", "in", horizons.tolist()),
    ])
    months = list(schedule.groupby(schedule.signal_date.dt.strftime("%Y%m"), sort=True))
    if not months:
        raise ValueError("The requested dates have no Step 04 holding windows.")
    results = {month: _execution_checkpoint(output, month) for month, _ in months}
    manifest_path = output / "outcomes.json"
    if manifest_path.is_file() and all(results.values()):
        logger.info("Reusing %s completed outcome months.", len(results))
        return manifest_path
    manifest_path.unlink(missing_ok=True)
    logger.info("Replaying %s of %s outcome months.", sum(record is None for record in results.values()), len(results))
    events = _execution_events(source, sessions)
    for month, plan_month in months:
        if results[month] is not None:
            continue
        dates = pd.DatetimeIndex(plan_month.signal_date).sort_values()
        choices, candidates, legs = _read_choice_month(
            candidate_root / month, candidate_manifest["months"][month]["files"], dates, names, horizons)
        labels = _replay_candidate_month(source, normalized, sessions, choices, candidates, legs, plan_month,
                                         events, settings)
        results[month] = _save_execution_month(output, month, labels)
        logger.debug("Wrote %s outcomes for %s. Exit counts %s.", format(results[month]["rows"], ","), month,
                     results[month]["exit_status_counts"])
    status_codes = {status for record in results.values() for status in record["exit_status_counts"]}
    summary = {status: sum(record["exit_status_counts"].get(status, 0) for record in results.values())
               for status in sorted(status_codes)}
    manifest = {
        **plan, "run_id": normalized["run_id"], "built_at_utc": datetime.now(timezone.utc).isoformat(),
        "candidate_manifest": candidate_path.relative_to(root).as_posix(),
        "normalization_manifest": (source / "normalization.json").relative_to(root).as_posix(),
        "signal_period": [date.date().isoformat() for date in period], "holding_sessions": horizons.tolist(),
        "keys": ["candidate_id", "holding_sessions"], "rows": sum(item["rows"] for item in results.values()),
        "exit_status_counts": summary, "months": results,
        "parquet_bytes": sum(item["bytes"] for item in results.values()),
    }
    artifacts["write_json"](manifest_path, manifest)
    return manifest_path


def build_outcomes(project_root, data, normalization, candidates, settings):
    """Build Step 05 trade outcome labels for an existing Step 04 dataset."""
    root = Path(project_root).resolve()
    source, candidate_root, output = _execution_paths(root, data, normalization, candidates, settings)
    candidate_path = candidate_root / "candidates.json"
    normalized_path = source / "normalization.json"
    if not candidate_path.is_file() or not normalized_path.is_file():
        raise FileNotFoundError("Finish Steps 03 and 04 for the configured dataset before simulating trades.")
    candidate_manifest = json.loads(candidate_path.read_text(encoding="utf-8"))
    if (candidate_manifest["run_id"] != data["run_id"]
            or candidate_manifest["input_sha256"] != sha256(normalized_path.read_bytes()).hexdigest()):
        raise ValueError("The completed candidates do not match the current normalized dataset.")
    normalized = json.loads(normalized_path.read_text(encoding="utf-8"))
    scope = _execution_scope(settings, candidate_manifest)
    output.mkdir(exist_ok=True)
    with FileLock(output / ".outcomes.lock", timeout=0):
        return _run_execution(root, source, candidate_root, output, normalized, candidate_path,
                              candidate_manifest, settings, scope)
