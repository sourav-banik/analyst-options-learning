"""Construct daily or weekly option packages and index their feasible holding periods."""

from contextlib import ExitStack
from datetime import datetime, timezone
from hashlib import sha256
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


logger = getLogger("analyst_options.candidates")
artifacts = run_path(str(Path(__file__).with_name("_artifacts.py")))


CANDIDATE_SIGNAL_KEYS = ["signal_date", "security_id", "issuer_id"]
EXPIRY_KEYS = [*CANDIDATE_SIGNAL_KEYS, "expiry"]
CHAIN_FIELDS = [
    "date", "security_id", "issuer_id", "contract_id", "option_type", "strike", "expiry",
    "bid", "ask", "multiplier", "volume", "prior_open_interest", "open_interest_date", "iv",
    "delta", "gamma", "vega", "theta", "relative_spread", "moneyness", "dte_days",
]
LEG_AVERAGES = ["relative_spread", "volume", "prior_open_interest", "iv", "delta", "gamma", "vega", "theta"]
GREEKS = ["delta", "gamma", "vega", "theta"]
STOCK_QUOTE_FIELDS = ["stock_bid", "stock_ask", "stock_price", "share_volume"]

# Each signed quantity is per package. Geometry supplies the leg order used here.
TRADE_SPECS = {
    "call": {"long_call": ((1,), 0), "short_call": ((-1,), 0),
             "covered_call": ((-1,), 100), "protective_call": ((1,), -100)},
    "put": {"long_put": ((1,), 0), "short_put": ((-1,), 0), "cash_secured_put": ((-1,), 0),
            "covered_put": ((-1,), -100), "protective_put": ((1,), 100)},
    "straddle": {"long_straddle": ((1, 1), 0), "short_straddle": ((-1, -1), 0)},
    "strangle": {"long_strangle": ((1, 1), 0), "short_strangle": ((-1, -1), 0),
                 "collar": ((1, -1), 100), "reverse_collar": ((-1, 1), -100)},
    "call_vertical": {"bull_call_spread": ((1, -1), 0), "bear_call_spread": ((-1, 1), 0)},
    "put_vertical": {"bull_put_spread": ((1, -1), 0), "bear_put_spread": ((-1, 1), 0)},
    "call_butterfly": {"long_call_butterfly": ((1, -2, 1), 0), "short_call_butterfly": ((-1, 2, -1), 0)},
    "put_butterfly": {"long_put_butterfly": ((1, -2, 1), 0), "short_put_butterfly": ((-1, 2, -1), 0)},
    "iron_condor": {"short_iron_condor": ((1, -1, -1, 1), 0), "long_iron_condor": ((-1, 1, 1, -1), 0)},
    "call_calendar": {"long_call_calendar": ((-1, 1), 0), "short_call_calendar": ((1, -1), 0)},
    "put_calendar": {"long_put_calendar": ((-1, 1), 0), "short_put_calendar": ((1, -1), 0)},
    "call_diagonal_up": {"long_call_diagonal_up": ((-1, 1), 0), "short_call_diagonal_up": ((1, -1), 0)},
    "call_diagonal_down": {"long_call_diagonal_down": ((-1, 1), 0), "short_call_diagonal_down": ((1, -1), 0)},
    "put_diagonal_up": {"long_put_diagonal_up": ((-1, 1), 0), "short_put_diagonal_up": ((1, -1), 0)},
    "put_diagonal_down": {"long_put_diagonal_down": ((-1, 1), 0), "short_put_diagonal_down": ((1, -1), 0)},
}
STRATEGIES = {name: spec for variants in TRADE_SPECS.values() for name, spec in variants.items()}

CANDIDATE_COLUMNS = [
    "candidate_id", *CANDIDATE_SIGNAL_KEYS, "trade_type", "planned_entry_date", "expiry", "last_safe_exit_date",
    "strike", "dte_days", "moneyness", "max_holding_sessions", "leg_count", "option_leg_count", "stock_shares",
    "is_call", "is_put", "premium_over_stock_price", "signal_option_cashflow", "signal_stock_cashflow",
    "signal_net_cashflow", "signal_spread", "gross_option_premium", "cash_collateral",
    "requires_option_assignment", "requires_stock_borrow", "requires_margin_model",
    *[f"leg_mean_{feature}" for feature in LEG_AVERAGES], *[f"net_{greek}" for greek in GREEKS],
]
LEG_COLUMNS = [
    "candidate_id", *CANDIDATE_SIGNAL_KEYS, "leg_number", "instrument_type", "instrument_id", "contract_id",
    "option_type", "signed_quantity", "strike", "expiry", "multiplier", "bid", "ask",
    "volume", "prior_open_interest", "open_interest_date", "iv", "delta", "gamma", "vega", "theta",
    "relative_spread", "dte_days", "moneyness",
]
CHOICE_COLUMNS = ["candidate_id", *CANDIDATE_SIGNAL_KEYS, "trade_type", "recipe",
                  "first_preferred_horizon", "last_preferred_horizon"]


# Build the holding schedule from observed sessions, including holidays and gaps. Every
# candidate month uses this schedule to agree on the next entry and feasible exits.
def _candidate_settings(settings, ceiling):
    if settings["signal_frequency"] not in ("daily", "weekly"):
        raise ValueError("Use daily or weekly signal frequency.")
    horizons = settings["holding_sessions"]
    if horizons != "all" and (
        not isinstance(horizons, list) or not horizons or any(type(n) is not int or n < 1 for n in horizons)
        or len(set(horizons)) != len(horizons)
    ):
        raise ValueError("Use 'all' or distinct positive integers for holding_sessions.")
    if type(settings["expiry_buffer_days"]) is not int or settings["expiry_buffer_days"] < 0:
        raise ValueError("Use a nonnegative integer expiry buffer.")
    for key in ("spread_strike_steps", "min_expiry_gap_days"):
        if type(settings[key]) is not int or settings[key] < 1:
            raise ValueError(f"candidates.{key} must be a positive integer.")
    for key in ("max_abs_moneyness", "max_relative_spread", "min_volume", "min_prior_open_interest"):
        if not np.isfinite(settings[key]) or settings[key] < 0:
            raise ValueError(f"candidates.{key} must be finite and nonnegative.")
    strategies = settings["strategies"]
    if strategies != "all" and (
        not isinstance(strategies, list) or not strategies or len(set(strategies)) != len(strategies)
        or not set(strategies).issubset(STRATEGIES)
    ):
        raise ValueError("Choose 'all' or a list of distinct supported strategy names.")
    recipes = settings["recipes"]
    if not recipes or len({recipe["name"] for recipe in recipes}) != len(recipes):
        raise ValueError("Supply at least one uniquely named candidate recipe.")
    for recipe in recipes:
        low, high = recipe["dte_range"]
        target = recipe["target_dte"]
        if any(type(value) is not int for value in (low, high, target)) or not 1 <= low <= target <= high <= ceiling:
            raise ValueError(f"Recipe {recipe['name']} must lie within the downloaded maturity range.")
    return list(STRATEGIES) if strategies == "all" else strategies


def _holding_schedule(calendar, settings, period, ceiling):
    calendar = calendar.sort_values("signal_date").reset_index(drop=True)
    sessions = pd.DatetimeIndex(calendar.signal_date)
    if not sessions.is_unique or sessions.empty:
        raise ValueError("Candidates need a trading calendar with unique sessions.")
    scheduled = calendar.rename(columns={"earliest_entry_date": "planned_entry_date"})
    if settings["signal_frequency"] == "weekly":
        scheduled = scheduled.groupby(scheduled.signal_date.dt.to_period("W-FRI")).tail(1)
    low, high = map(pd.Timestamp, settings["signal_period"] or period)
    if low > high or low < pd.Timestamp(period[0]) or high > pd.Timestamp(period[1]):
        raise ValueError("The candidate signal period must be ordered and within normalized coverage.")
    scheduled = scheduled.loc[scheduled.signal_date.between(low, high)].dropna(subset=["planned_entry_date"]).copy()
    if not scheduled.planned_entry_date.gt(scheduled.signal_date).all():
        raise ValueError("Every planned entry must follow the signal.")
    entry = sessions.get_indexer(scheduled.planned_entry_date)
    if (entry < 0).any():
        raise ValueError("A planned entry date is outside the trading calendar.")
    if scheduled.empty:
        raise ValueError("The signal period contains no sessions with a later entry date.")

    # The exchange calendar gives a safe global bound without inspecting the chain.
    latest_possible = scheduled.signal_date + pd.Timedelta(days=ceiling - max(1, settings["expiry_buffer_days"]))
    last = sessions.searchsorted(latest_possible, side="right") - 1
    scheduled["entry_index"] = entry
    scheduled["max_possible_horizon"] = np.maximum(last - entry, 0)
    horizons = settings["holding_sessions"]
    horizons = (list(range(1, int(scheduled.max_possible_horizon.max()) + 1)) if horizons == "all"
                else sorted(horizons))
    holding = scheduled[["signal_date", "planned_entry_date", "entry_index", "max_possible_horizon"]].merge(
        pd.DataFrame({"holding_sessions": pd.Series(horizons, dtype="int16")}), how="cross")
    holding = holding.loc[holding.holding_sessions.le(holding.max_possible_horizon)].copy()
    if holding.empty:
        raise ValueError("The requested holding periods do not fit any signal in the normalized calendar.")
    holding["planned_exit_date"] = sessions.take(holding.entry_index + holding.holding_sessions)
    scheduled = scheduled.loc[scheduled.signal_date.isin(holding.signal_date)]
    return sessions, scheduled, holding.drop(columns=["entry_index", "max_possible_horizon"]), horizons


# Read signal-day quotes and apply the observable liquidity screens. Open interest must
# come from an earlier session so candidate selection uses information known at the time.
def _month_chain(source, month, schedule, settings, month_meta):
    directory = source / "daily_option_panel" / month
    paths = [directory / name for name in month_meta["files"] if name.startswith("bucket_")]
    if not paths:
        return pd.DataFrame(columns=[column if column != "date" else "signal_date" for column in CHAIN_FIELDS])
    if any(not path.is_file() or path.stat().st_size != month_meta["files"][path.name] for path in paths):
        raise ValueError(f"Normalized quote files differ from the completed manifest for {month}.")
    low = min(recipe["dte_range"][0] for recipe in settings["recipes"])
    high = max(recipe["dte_range"][1] for recipe in settings["recipes"])
    frame = pd.read_parquet(paths, columns=CHAIN_FIELDS, filters=[
        ("date", "in", schedule.signal_date.tolist()),
        ("option_feature_eligible", "==", True), ("bid", ">", 0),
        ("relative_spread", "<=", settings["max_relative_spread"]),
        ("volume", ">=", settings["min_volume"]), ("prior_open_interest", ">=", settings["min_prior_open_interest"]),
        ("dte_days", ">=", low), ("dte_days", "<=", high),
        ("moneyness", ">=", -settings["max_abs_moneyness"]),
        ("moneyness", "<=", settings["max_abs_moneyness"]),
    ]).rename(columns={"date": "signal_date"})
    finite = ["bid", "ask", "relative_spread", "volume", "prior_open_interest", "strike", "moneyness"]
    clean = np.isfinite(frame[finite]).all(axis=1) & frame[finite].notna().all(axis=1)
    eligible = clean & frame.moneyness.abs().le(settings["max_abs_moneyness"]) & frame.strike.gt(0)
    eligible &= frame.open_interest_date.lt(frame.signal_date) & frame.multiplier.eq(100)
    frame = frame.loc[eligible & frame.option_type.isin(["C", "P"])].copy()
    if frame.duplicated(["signal_date", "contract_id"]).any():
        raise ValueError(f"Duplicate option contract keys in {month}.")
    frame["strike_tick"] = (frame.strike * 1000).round().astype("int64")
    return frame.sort_values([*EXPIRY_KEYS, "option_type", "strike_tick", "relative_spread", "contract_id"]).reset_index(drop=True)


def _stock_at_signal(source, schedule):
    dates = schedule.signal_date.tolist()
    keys = ["security_id", "issuer_id", "date"]
    stock = pd.read_parquet(
        source / "daily_stocks.parquet", columns=[*keys, "stock_price", "bid", "ask", "volume"],
        filters=[("date", "in", dates)],
    ).rename(columns={"date": "signal_date", "bid": "stock_bid", "ask": "stock_ask", "volume": "share_volume"})
    if stock.duplicated(CANDIDATE_SIGNAL_KEYS).any():
        raise ValueError("Stock signal-day quotes must be unique.")
    return stock


# Construct representative geometries using listed series and deterministic strike neighbors.
def _paired_series(chain):
    series = chain.sort_values(["relative_spread", "contract_id"]).drop_duplicates(
        [*EXPIRY_KEYS, "option_type", "strike_tick"])
    return series.sort_values([*EXPIRY_KEYS, "option_type", "strike_tick"]).copy()


def _same_expiry_geometries(series, requested, steps):
    singles = (("call", "C"), ("put", "P"))
    slots = [*EXPIRY_KEYS, "option_type"]
    grouped = series.groupby(slots, sort=False)["row"]
    higher = grouped.shift(-steps)
    lower = grouped.shift(steps)
    for right, code in singles:
        subset = series.loc[series.option_type.eq(code)]
        if right in requested:
            yield right, subset[["row"]].to_numpy(dtype=np.int64)
        if f"{right}_vertical" in requested:
            pairs = subset[["row"]].assign(upper=higher.loc[subset.index]).dropna()
            yield f"{right}_vertical", pairs.to_numpy(dtype=np.int64)
        if f"{right}_butterfly" in requested:
            pairs = subset[[*EXPIRY_KEYS, "row", "strike_tick"]].assign(lower=lower.loc[subset.index]).dropna()
            strike_map = series.set_index("row")["strike_tick"]
            pairs["wing_strike"] = 2 * pairs.strike_tick - pairs.lower.map(strike_map)
            top = subset[[*EXPIRY_KEYS, "strike_tick", "row"]].rename(
                columns={"strike_tick": "wing_strike", "row": "upper"})
            triples = pairs.merge(top, on=[*EXPIRY_KEYS, "wing_strike"], validate="many_to_one")
            yield f"{right}_butterfly", triples[["lower", "row", "upper"]].to_numpy(dtype=np.int64)

    if "straddle" in requested:
        keys = [*EXPIRY_KEYS, "strike_tick"]
        calls = series.loc[series.option_type.eq("C"), [*keys, "row"]]
        puts = series.loc[series.option_type.eq("P"), [*keys, "row"]]
        pairs = calls.merge(puts, on=keys, suffixes=("_call", "_put"), validate="one_to_one")
        yield "straddle", pairs[["row_call", "row_put"]].to_numpy(dtype=np.int64)

    if requested & {"strangle", "iron_condor"}:
        wing_fields = [*EXPIRY_KEYS, "row", "strike_tick"]
        puts = series.loc[series.option_type.eq("P") & series.moneyness.lt(0), wing_fields].assign(outer_put=lower)
        calls = series.loc[series.option_type.eq("C") & series.moneyness.gt(0), wing_fields].assign(outer_call=higher)
        puts = puts.drop_duplicates(EXPIRY_KEYS, keep="last")
        calls = calls.drop_duplicates(EXPIRY_KEYS, keep="first")
        pairs = puts.merge(calls, on=EXPIRY_KEYS, suffixes=("_put", "_call"), validate="one_to_one")
        if "strangle" in requested:
            yield "strangle", pairs[["row_put", "row_call"]].to_numpy(dtype=np.int64)
        if "iron_condor" in requested:
            legs = pairs[["outer_put", "row_put", "row_call", "outer_call"]].dropna()
            yield "iron_condor", legs.to_numpy(dtype=np.int64)


def _time_geometries(series, requested, gap_days):
    group = [*CANDIDATE_SIGNAL_KEYS, "option_type"]
    gap = pd.Timedelta(days=gap_days)
    for right, code in (("call", "C"), ("put", "P")):
        if not any(name.startswith(f"{right}_calendar") or name.startswith(f"{right}_diagonal")
                   for name in requested):
            continue
        quotes = series.loc[series.option_type.eq(code)].copy()
        if quotes.empty:
            continue
        quotes["minimum_back_expiry"] = quotes.expiry + gap
        if f"{right}_calendar" in requested:
            keys = [*group, "strike_tick"]
            back = quotes[[*keys, "expiry", "row"]].rename(columns={"expiry": "back_expiry", "row": "back_row"})
            pairs = pd.merge_asof(
                quotes[[*keys, "minimum_back_expiry", "row"]].sort_values("minimum_back_expiry"),
                back.sort_values("back_expiry"), by=keys, left_on="minimum_back_expiry",
                right_on="back_expiry", direction="forward",
            ).dropna(subset=["back_row"])
            yield f"{right}_calendar", pairs[["row", "back_row"]].to_numpy(dtype=np.int64)

        directions = [(side, match) for side, match in (("up", "forward"), ("down", "backward"))
                      if f"{right}_diagonal_{side}" in requested]
        if directions:
            expiries = quotes[[*group, "expiry"]].drop_duplicates().rename(columns={"expiry": "back_expiry"})
            # Select the nearest later expiry first, then a strictly different strike.
            front = pd.merge_asof(
                quotes[[*group, "strike_tick", "minimum_back_expiry", "row"]].sort_values("minimum_back_expiry"),
                expiries.sort_values("back_expiry"), by=group, left_on="minimum_back_expiry",
                right_on="back_expiry", direction="forward",
            ).dropna(subset=["back_expiry"])
            back = quotes[[*group, "strike_tick", "expiry", "row"]].rename(
                columns={"expiry": "back_expiry", "row": "back_row"})
            for side, match in directions:
                pairs = pd.merge_asof(front.sort_values("strike_tick"), back.sort_values("strike_tick"),
                                      by=[*group, "back_expiry"], on="strike_tick",
                                      allow_exact_matches=False, direction=match).dropna(subset=["back_row"])
                yield f"{right}_diagonal_{side}", pairs[["row", "back_row"]].to_numpy(dtype=np.int64)


# Rank the packages on signal-day quotes and keep only those that add a preferred horizon.
def _rank_geometry(chain, geometry, schedule, sessions, settings, quantities):
    signal = chain.iloc[geometry[:, 0]][CANDIDATE_SIGNAL_KEYS].reset_index(drop=True)
    signal["geometry"] = np.arange(len(geometry))
    expiries = chain.expiry.to_numpy(dtype="datetime64[ns]")[geometry]
    safe_end = pd.DatetimeIndex(expiries.min(axis=1)) - pd.Timedelta(days=max(1, settings["expiry_buffer_days"]))
    signal["planned_entry_date"] = signal.signal_date.map(schedule.planned_entry_date)
    entries = signal.signal_date.map(schedule.entry_index).to_numpy(dtype=np.int64)
    exit_index = sessions.searchsorted(safe_end, side="right") - 1
    signal["max_holding_sessions"] = np.maximum(exit_index - entries, 0)
    signal["last_safe_exit_date"] = sessions.take(np.maximum(exit_index, 0))
    signal["expiry"] = expiries.min(axis=1)
    dte = chain.dte_days.to_numpy(dtype=np.int16)[geometry]
    signal["dte_days"] = dte.min(axis=1)
    signal["last_dte"] = dte.max(axis=1)
    signal["atm_gap"] = np.abs(chain.moneyness.to_numpy(dtype=float)[geometry]).mean(axis=1)
    bid = chain.bid.to_numpy(dtype=float)[geometry]
    ask = chain.ask.to_numpy(dtype=float)[geometry]
    weights = np.abs(quantities)
    signal["signal_spread"] = ((ask - bid) @ weights) / (((ask + bid) / 2) @ weights)
    return signal


def _preferred_packages(ranked, recipes, horizons):
    if not len(horizons):
        return pd.DataFrame(columns=[*ranked.columns, "recipe", "first_preferred_horizon", "last_preferred_horizon"])
    choices = []
    for recipe in recipes:
        low, high = recipe["dte_range"]
        eligible = ranked.loc[ranked.dte_days.ge(low) & ranked.last_dte.le(high)
                              & ranked.max_holding_sessions.ge(horizons[0])].copy()
        if eligible.empty:
            continue
        eligible["dte_gap"] = (eligible.dte_days - recipe["target_dte"]).abs()
        eligible = eligible.sort_values([*CANDIDATE_SIGNAL_KEYS, "atm_gap", "dte_gap", "signal_spread", "expiry", "geometry"])
        capacity = eligible.max_holding_sessions.to_numpy()
        eligible["last_preferred_horizon"] = horizons[np.searchsorted(horizons, capacity, side="right") - 1]
        best = eligible.groupby(CANDIDATE_SIGNAL_KEYS, sort=False).last_preferred_horizon.cummax()
        prior = best.groupby([eligible[key] for key in CANDIDATE_SIGNAL_KEYS], sort=False).shift(fill_value=0)
        keep = eligible.loc[eligible.last_preferred_horizon.gt(prior)].copy()
        keep["first_preferred_horizon"] = horizons[np.searchsorted(horizons, prior.loc[keep.index], side="right")]
        choices.append(keep.assign(recipe=recipe["name"]))
    return (pd.concat(choices, ignore_index=True) if choices
            else pd.DataFrame(columns=[*ranked.columns, "recipe", "first_preferred_horizon", "last_preferred_horizon"]))


def _candidate_packages(chain, geometry, preferred, name, quantities, shares):
    if shares:
        stock = chain.iloc[geometry[preferred.geometry.to_numpy(), 0]]
        valid = stock.stock_bid.gt(0) & stock.stock_ask.ge(stock.stock_bid)
        valid &= np.isfinite(stock.stock_bid) & np.isfinite(stock.stock_ask)
        preferred = preferred.loc[valid.fillna(False).to_numpy()]
    selected = preferred.drop_duplicates("geometry").copy()
    if selected.empty:
        return None
    leg_rows = geometry[selected.geometry.to_numpy()]
    anchor = chain.iloc[leg_rows[:, 0]].reset_index(drop=True)
    selected = selected.reset_index(drop=True)
    contract_ids = chain.contract_id.to_numpy(dtype=np.int64)[leg_rows]
    signature = anchor.signal_date.dt.strftime("%Y%m%d") + "-" + anchor.security_id.astype(str) + "-" + name
    for index, quantity in enumerate(quantities):
        ids = pd.Series(contract_ids[:, index], index=signature.index).astype(str)
        signature = signature + "-" + ids + "x" + str(quantity)
    selected["candidate_id"] = signature
    selected["trade_type"] = name
    selected["strike"] = anchor.strike
    selected["moneyness"] = anchor.moneyness
    selected["option_leg_count"] = len(quantities)
    selected["leg_count"] = len(quantities) + int(shares != 0)
    selected["stock_shares"] = shares
    selected["is_call"] = name in ("long_call", "short_call")
    selected["is_put"] = name in ("long_put", "short_put", "cash_secured_put")
    selected["requires_option_assignment"] = any(quantity < 0 for quantity in quantities)
    selected["requires_stock_borrow"] = shares < 0
    selected["requires_margin_model"] = (
        shares < 0 or (selected.requires_option_assignment & (name not in {"covered_call", "collar", "cash_secured_put"}))
    )
    bid = chain.bid.to_numpy(dtype=float)[leg_rows]
    ask = chain.ask.to_numpy(dtype=float)[leg_rows]
    multiplier = chain.multiplier.to_numpy(dtype=float)[leg_rows]
    weights = multiplier * np.asarray(quantities)
    price = np.where(weights > 0, ask, bid)
    selected["signal_option_cashflow"] = -(price * weights).sum(axis=1)
    selected["signal_stock_cashflow"] = (
        -(anchor.stock_ask if shares > 0 else anchor.stock_bid) * shares if shares else 0.0
    )
    selected["signal_net_cashflow"] = selected.signal_option_cashflow + selected.signal_stock_cashflow
    selected["gross_option_premium"] = (price * np.abs(weights)).sum(axis=1)
    selected["premium_over_stock_price"] = -selected.signal_option_cashflow / (100 * anchor.stock_price)
    selected["cash_collateral"] = anchor.strike * multiplier[:, 0] if name == "cash_secured_put" else 0.0
    for feature in LEG_AVERAGES:
        values = chain[feature].to_numpy(dtype=float, na_value=np.nan)[leg_rows]
        known = np.isfinite(values)
        count = known.sum(axis=1)
        selected[f"leg_mean_{feature}"] = np.divide(
            np.where(known, values, 0).sum(axis=1), count, out=np.full(len(count), np.nan), where=count > 0,
        )
    for greek in GREEKS:
        values = chain[greek].to_numpy(dtype=float, na_value=np.nan)[leg_rows]
        selected[f"net_{greek}"] = (values * weights).sum(axis=1) + (shares if greek == "delta" else 0)

    option_legs = chain.iloc[leg_rows.ravel()].reset_index(drop=True).copy()
    option_legs["candidate_id"] = np.repeat(signature.to_numpy(), len(quantities))
    option_legs["leg_number"] = np.tile(np.arange(1, len(quantities) + 1), len(selected))
    option_legs["instrument_type"] = "option"
    option_legs["instrument_id"] = option_legs.contract_id.map("option:{}".format)
    option_legs["signed_quantity"] = np.tile(quantities, len(selected))
    schema = _candidate_schema(LEG_COLUMNS)
    legs = pa.Table.from_pandas(option_legs[LEG_COLUMNS], schema=schema, preserve_index=False)
    if shares:
        stock_leg = anchor[CANDIDATE_SIGNAL_KEYS].copy()
        stock_leg["candidate_id"] = signature
        stock_leg["leg_number"] = len(quantities) + 1
        stock_leg["instrument_type"] = "stock"
        stock_leg["instrument_id"] = stock_leg.security_id.map("stock:{}".format)
        stock_leg["signed_quantity"] = shares
        stock_leg["multiplier"] = 1
        stock_leg[["bid", "ask", "volume"]] = anchor[["stock_bid", "stock_ask", "share_volume"]].to_numpy()
        stock_arrays = [pa.array(stock_leg[field.name], type=field.type, from_pandas=True)
                        if field.name in stock_leg else pa.nulls(len(stock_leg), type=field.type)
                        for field in schema]
        stock_table = pa.Table.from_arrays(stock_arrays, schema=schema)
        legs = pa.concat_tables([legs, stock_table])
    choices = preferred.merge(selected[["geometry", "candidate_id", "trade_type"]], on="geometry",
                              validate="many_to_one")[CHOICE_COLUMNS]
    return selected[CANDIDATE_COLUMNS], legs, choices


def _package_batches(chain, stocks, schedule, sessions, settings, selected_names, horizons):
    if chain.empty:
        return
    chain = chain.merge(stocks[[*CANDIDATE_SIGNAL_KEYS, *STOCK_QUOTE_FIELDS]], on=CANDIDATE_SIGNAL_KEYS,
                        how="inner", validate="many_to_one")
    chain = chain.loc[chain.stock_price.gt(0) & np.isfinite(chain.stock_price)].reset_index(drop=True)
    if chain.empty:
        return
    chain["row"] = np.arange(len(chain))
    series = _paired_series(chain)
    names = set(selected_names)
    families = {family for family, variants in TRADE_SPECS.items() if names.intersection(variants)}
    schedule = schedule.set_index("signal_date")
    generators = (_same_expiry_geometries(series, families, settings["spread_strike_steps"]),
                  _time_geometries(series, families, settings["min_expiry_gap_days"]))
    for generator in generators:
        for family, geometry in generator:
            if not len(geometry):
                continue
            variants = TRADE_SPECS[family]
            quantities, _ = next(iter(variants.values()))
            ranked = _rank_geometry(chain, geometry, schedule, sessions, settings, quantities)
            preferred = _preferred_packages(ranked, settings["recipes"], horizons)
            if preferred.empty:
                continue
            for name, (quantities, shares) in variants.items():
                if name in names:
                    batch = _candidate_packages(chain, geometry, preferred, name, quantities, shares)
                    if batch is not None:
                        yield name, batch


def _candidate_schema(columns):
    names = {"candidate_id", "trade_type", "instrument_type", "instrument_id", "option_type", "recipe"}
    dates = {"signal_date", "planned_entry_date", "expiry", "last_safe_exit_date", "open_interest_date"}
    identifiers = {"security_id", "issuer_id", "contract_id"}
    integers = {"max_holding_sessions", "leg_count", "option_leg_count", "stock_shares", "dte_days",
                "leg_number", "signed_quantity", "multiplier", "first_preferred_horizon", "last_preferred_horizon"}
    boolean = {"is_call", "is_put", "requires_option_assignment", "requires_stock_borrow", "requires_margin_model"}
    types = {
        **dict.fromkeys(names, pa.string()), **dict.fromkeys(dates, pa.timestamp("ns")),
        **dict.fromkeys(identifiers, pa.int64()), **dict.fromkeys(integers, pa.int16()),
        **dict.fromkeys(boolean, pa.bool_()),
    }
    return pa.schema([(column, types.get(column, pa.float64())) for column in columns])


# Candidate packages, signed legs, and recipe choices must describe the same build. Validate
# each file against the published month before treating the three tables as reusable.
def _month_candidate_state(directory):
    state = artifacts["read_checkpoint"](directory / "_complete.json")
    if state is None or not isinstance(state.get("counts_by_strategy"), dict):
        return None
    try:
        for name in ("candidates", "legs", "choices"):
            path = directory / f"{name}.parquet"
            expected = state["files"][name]
            if path.stat().st_size != expected["bytes"] or pq.read_metadata(path).num_rows != expected["rows"]:
                return None
    except (FileNotFoundError, pa.ArrowInvalid, KeyError, TypeError):
        return None
    return state


def _publish_candidate_month(directory, batches):
    staging = directory.parent / f".{directory.name}-{uuid4().hex[:8]}"
    staging.mkdir()
    work = staging / "out"
    work.mkdir()
    previous = staging / "previous"
    counts = {}
    tables = {"candidates": CANDIDATE_COLUMNS, "legs": LEG_COLUMNS, "choices": CHOICE_COLUMNS}
    schemas = {name: _candidate_schema(columns) for name, columns in tables.items()}
    try:
        with ExitStack() as stack:
            writers = {name: stack.enter_context(pq.ParquetWriter(
                work / f"{name}.parquet", schema, compression="zstd")) for name, schema in schemas.items()}
            for strategy, frames in batches:
                for name, frame in zip(tables, frames):
                    arrow = (frame if isinstance(frame, pa.Table)
                             else pa.Table.from_pandas(frame, schema=schemas[name], preserve_index=False))
                    writers[name].write_table(arrow)
                counts[strategy] = counts.get(strategy, 0) + len(frames[0])
        state = {
            "counts_by_strategy": counts,
            "files": {name: {"rows": pq.read_metadata(work / f"{name}.parquet").num_rows,
                             "bytes": (work / f"{name}.parquet").stat().st_size} for name in tables},
        }
        artifacts["write_json"](work / "_complete.json", state)
        artifacts["publish_partition"](work, directory)
        return state
    finally:
        if (not work.exists() or not previous.exists()) and staging.resolve().parent == directory.parent.resolve():
            rmtree(staging)


def candidate_windows(choices, holding_schedule):
    """Expand the recipe choices for a filtered set of horizons or signal dates."""
    rows = choices.merge(holding_schedule, on="signal_date", how="inner", validate="many_to_many")
    keep = rows.holding_sessions.between(rows.first_preferred_horizon, rows.last_preferred_horizon)
    return rows.loc[keep].drop(columns=["first_preferred_horizon", "last_preferred_horizon"])


def _run_candidates(root, source, output, normalization_path, normalized, settings, names, ceiling):
    scope = {"schema_version": 1, "input_sha256": sha256(normalization_path.read_bytes()).hexdigest(),
             "settings": settings}
    plan_path = output / "plan.json"
    if plan_path.is_file():
        if json.loads(plan_path.read_text(encoding="utf-8")) != scope:
            raise ValueError("This candidate folder belongs to another scope. Set a new candidates.dataset_name.")
    else:
        if any(output.glob("??????/_complete.json")):
            raise ValueError("Existing candidate partitions require their matching plan.json.")
        artifacts["write_json"](plan_path, scope)
    calendar = pd.read_parquet(source / "signal_calendar.parquet")
    sessions, signals, holding, horizons = _holding_schedule(calendar, settings, normalized["sample_period"], ceiling)
    schedule_path = output / "holding_schedule.parquet"
    if not schedule_path.is_file():
        with artifacts["atomic_output"](schedule_path) as pending:
            holding.to_parquet(pending, index=False, compression="zstd")
    horizon_values = np.asarray(horizons, dtype=np.int64)
    months = list(signals.groupby(signals.signal_date.dt.strftime("%Y%m"), sort=True))
    results = {label: _month_candidate_state(output / label) for label, _ in months}
    manifest_path = output / "candidates.json"
    if manifest_path.is_file() and all(results.values()):
        logger.info("Reusing %s completed candidate months.", len(results))
        return manifest_path
    manifest_path.unlink(missing_ok=True)
    logger.info("Building candidates for %s signal sessions. %s of %s months are complete.",
                format(len(signals), ","), sum(value is not None for value in results.values()), len(months))

    for label, schedule in months:
        if results[label] is not None:
            continue
        quotes = _month_chain(source, label, schedule, settings, normalized["option_months"][label])
        stocks = _stock_at_signal(source, schedule) if not quotes.empty else pd.DataFrame()
        batches = _package_batches(quotes, stocks, schedule, sessions, settings, names, horizon_values)
        results[label] = _publish_candidate_month(output / label, batches)
        count = results[label]["files"]["candidates"]["rows"]
        logger.debug("Built %s option packages for %s.", format(count, ","), label)

    strategy_counts = {name: sum(result["counts_by_strategy"].get(name, 0) for result in results.values())
                       for name in names}
    manifest = {
        **scope, "run_id": normalized["run_id"], "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "normalization_manifest": normalization_path.relative_to(root).as_posix(),
        "signal_period": [signals.signal_date.min().date().isoformat(), signals.signal_date.max().date().isoformat()],
        "holding_schedule": schedule_path.name, "holding_sessions": horizons, "months": results,
        "rows": {name: sum(result["files"][name]["rows"] for result in results.values())
                 for name in ("candidates", "legs", "choices")},
        "counts_by_strategy": strategy_counts,
        "strategies": {name: {"option_quantities": STRATEGIES[name][0], "stock_shares": STRATEGIES[name][1]}
                       for name in names},
        "parquet_bytes": schedule_path.stat().st_size + sum(
            part["bytes"] for result in results.values() for part in result["files"].values()),
    }
    artifacts["write_json"](manifest_path, manifest)
    return manifest_path


def build_candidates(project_root, data_settings, normalization_settings, settings):
    """Build Step 04 from the configured normalized daily extract."""
    root = Path(project_root).resolve()
    run = data_settings["run_id"]
    dataset = normalization_settings.get("dataset_name", "daily")
    name = settings["dataset_name"]
    if any(not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", value) for value in (run, dataset, name)):
        raise ValueError("Use lowercase letters, digits, underscores, or hyphens in dataset and run names.")
    source = (root / "data/processed" / run / dataset).resolve()
    output = (source / name).resolve()
    if not source.is_relative_to(root / "data/processed") or output.parent != source:
        raise ValueError("Candidate output must be inside its normalized dataset directory.")
    path = source / "normalization.json"
    if not path.is_file():
        raise FileNotFoundError("Finish Step 03 for the configured extract before building candidates.")
    normalized = json.loads(path.read_text(encoding="utf-8"))
    if normalized["run_id"] != run or normalized["frequency"] != "daily":
        raise ValueError("Candidate construction requires the configured daily normalized dataset.")
    extract = json.loads((root / normalized["extraction_manifest"]).read_text(encoding="utf-8"))
    ceiling = extract["option_history_days"]
    names = _candidate_settings(settings, ceiling)
    if output.exists() and not (output / "plan.json").is_file() and any(output.iterdir()):
        raise ValueError("Choose a candidate dataset name for a new output folder.")
    output.mkdir(exist_ok=True)
    with FileLock(output / ".candidates.lock", timeout=0):
        return _run_candidates(root, source, output, path, normalized, settings, names, ceiling)
