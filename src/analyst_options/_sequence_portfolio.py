"""Run the defined-risk and stock-overlay portfolio comparisons inside Step 7."""

import json
from logging import getLogger
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import torch


logger = getLogger("analyst_options.portfolio")


CURRENT_GUARD = "current_guard"
DEFINED_RISK_GUARD = "defined_risk_guard"
GUARDS = (CURRENT_GUARD, DEFINED_RISK_GUARD)
SOURCE_ARM = "snapshot_guarded_market"


OPTIONS = "defined_risk_only"
MARKET = "market_same_days"
IV = "iv_same_days"
AGREEMENT = "iv_eps_agreement"
ROLLING_IV = "iv_rolling_threshold"
ROLLING_MARKET = "market_on_rolling_iv_dates"
ROLLING_NET_IV = "net_iv_on_rolling_iv_dates"
STOCK_ARMS = (MARKET, IV, AGREEMENT, ROLLING_IV, ROLLING_MARKET, ROLLING_NET_IV)
STOCK_PREFIX = "step09-stock-"  # Keep historical stock candidate IDs stable.
EPS = "matched_analyst_revision_7d_over_price"
KEYS = ["signal_date", "security_id", "issuer_id"]
MARKET_FIELDS = ["return_5d", "return_20d", "realized_volatility", "spx_realized_volatility_20d",
                 "vix_level", "days_to_estimated_earnings"]
IV_FIELDS = ["put_minus_call_iv", "put_minus_call_iv_change_5d"]


class StockRules(NamedTuple):
    holding_sessions: int
    budget: int
    slots: int

    @property
    def label(self):
        return f"stock_{self.holding_sessions}d_{self.budget}usd_{self.slots}slots"


# Reconstruct features in the saved label order. The seeded model fit depends on this order,
# so fill the matrix by row position even though the inputs are stored by month.
def _restore_sample(inputs, sequence, label_path, split, training_size):
    fields = [
        "candidate_id", "signal_date", "holding_sessions", "trade_type", "signal_capital",
        "committed_capital", "affordable_fill", "extended_exit_status", "extended_sessions_committed",
        "extended_pnl", "extended_target",
    ]
    filters = [("split", "=", split)]
    if split == "train":
        filters.append(("sample_rank", "<=", training_size))
    audit = pd.read_parquet(label_path, columns=fields, filters=filters)
    if audit.empty:
        raise ValueError(f"Missing archived Step 7 {split} examples.")
    keys = inputs.sessions.get_indexer(audit.signal_date)
    funded = audit.affordable_fill
    resolved = funded & audit.extended_exit_status.ne("unresolved")
    targets = np.column_stack([
        audit.extended_target, funded, resolved,
        (audit.extended_pnl / audit.signal_capital).where(resolved, 0.),
        (audit.committed_capital / audit.signal_capital).where(funded & ~resolved, 0.),
        audit.extended_sessions_committed.clip(lower=1), audit.holding_sessions, keys, audit.signal_capital,
    ]).astype(np.float32)
    if (keys < 0).any() or not np.isfinite(targets).all():
        raise ValueError(f"Invalid calendar dates or archived targets in Step 7's {split} labels.")

    matrix = np.empty((len(audit), len(inputs.features) + len(inputs.strategies)), dtype=np.float32)
    stock_fields = [*sequence.SEQUENCE_KEYS, *inputs.groups["stock"], *inputs.groups["option"]]
    package_fields = ["candidate_id", *sequence.SEQUENCE_KEYS, *inputs.package_fields]
    months = audit.signal_date.dt.to_period("M")
    loaded_year = None
    for month, positions in audit.groupby(months, sort=False).indices.items():
        if month.year != loaded_year:
            features = pd.read_parquet(inputs.source / "daily_features" / f"{month.year}.parquet", columns=stock_fields)
            loaded_year = month.year
        rows = audit.iloc[positions][["candidate_id", "signal_date", "holding_sessions", "trade_type", "signal_capital"]]
        ids = rows.candidate_id.unique().tolist()
        path = inputs.candidate_root / month.strftime("%Y%m") / "candidates.parquet"
        packages = pd.read_parquet(path, columns=package_fields, filters=[("candidate_id", "in", ids)])
        if set(packages.candidate_id) != set(ids):
            raise ValueError(f"The Step 4 packages in {month} do not match the Step 7 labels.")
        rows = (rows.merge(packages, on=["candidate_id", "signal_date"], how="left", validate="many_to_one")
                .merge(features, on=sequence.SEQUENCE_KEYS, how="left", validate="many_to_one")
                .merge(inputs.market, on="signal_date", how="left", validate="many_to_one"))
        if rows.security_id.isna().any():
            raise ValueError(f"Missing archived package on its original signal date in {month}.")
        matrix[positions] = sequence._sequence_matrix(inputs, rows)
    logger.debug("Restored %s %s examples for the portfolio model.", format(len(audit), ","), split)
    return matrix, keys, targets


def _fit_snapshot(inputs, sequence, run, manifest, device):
    ranking = manifest["ranking"]
    model_name, score, guarded = ranking["ranking_arms"][SOURCE_ARM]
    training_size = ranking["selected_ranking_sample_size"]
    expected = sequence._ranking_trial_name("snapshot", "value", "market", training_size)
    if (model_name, score, guarded) != (expected, "capital_time", True):
        raise ValueError("The source Step 7 model is not the expected market-only guarded snapshot.")
    labels = run / "ranking/training_labels.parquet"
    training = _restore_sample(inputs, sequence, labels, "train", training_size)
    validation = _restore_sample(inputs, sequence, labels, "validation", training_size)
    history = SimpleNamespace(lookback=inputs.settings["lookback_sessions"])
    logger.info("Refitting the saved %s portfolio model on %s.", model_name, device)
    model, calibration, trace = sequence._fit_ranker(
        inputs, history, device, inputs.settings, training, validation, None,
        architecture="snapshot", use_ibes=False, rank_weight=0.,
    )
    fields = ["epoch", "checkpoint_loss", "validation_mse", "selected"]
    original = pd.read_csv(run / "ranking/fit_validation.csv")
    check = pd.DataFrame(trace)[fields].merge(
        original.loc[original.method.eq(model_name), fields], on="epoch", how="outer",
        validate="one_to_one", suffixes=("_refit", "_source"),
    )
    return model, calibration, check, model_name


# Score one month at a time so multiple account policies can share the same candidate stream.
def _ranked_months(inputs, sequence, model, calibration, period, source_max_horizon, label):
    settings = inputs.settings
    final = inputs.sessions.searchsorted(period[1], side="right") - 1
    cutoff = final - source_max_horizon - inputs.retry - 1
    dates = inputs.decisions[:0] if cutoff < 0 else inputs.decisions[
        (inputs.decisions >= period[0]) & (inputs.decisions <= inputs.sessions[cutoff])]
    if dates.empty:
        raise ValueError(f"{label} has no complete signal windows at the source Step 7 horizon limit.")
    calendar = inputs.sessions[(inputs.sessions >= period[0]) & (inputs.sessions <= period[1])]
    days_by_month = {month: days for month, days in pd.Series(dates, index=dates.to_period("M")).groupby(level=0)}
    candidate_filter = sequence._ranking_candidate_filter(inputs, settings)
    extension = sequence.ExtendedExits(inputs)
    for month in calendar.to_period("M").unique():
        by_date = {}
        coverage = None
        if month in days_by_month:
            tag = month.strftime("%Y%m")
            days = pd.DatetimeIndex(days_by_month[month])
            rows, _ = inputs._month(tag, days, period[1], fitting=False, candidate_filter=candidate_filter)
            if not rows.empty:
                matrix = sequence._sequence_matrix(inputs, rows)
                raw = model._predictions(model._transform(matrix), inputs.sessions.get_indexer(rows.signal_date))
                forecast = model.objective.forecasts(raw, rows.holding_sessions.to_numpy(dtype=np.float32), calibration)
                liquid = sequence._passes_leg_liquidity(inputs, tag, rows, settings)
                score = forecast["capital_time"]
                allowed = (liquid & np.isfinite(score) & (score > 0.)
                           & (forecast["p_fill"] >= settings["min_fill_probability"])
                           & (forecast["p_resolve_if_filled"] >= settings["min_exit_probability"]))
                bounded = rows.trade_type.isin(sequence.BOUNDED_STRATEGIES)
                counts = (rows[sequence.SCENARIO_KEYS].assign(scored=1, liquid=liquid, current_guard=allowed,
                                                            defined_risk_guard=allowed & bounded)
                          .groupby(sequence.SCENARIO_KEYS, as_index=False).sum())
                coverage = counts.assign(month=tag)
                ranked = rows.loc[allowed].assign(score=score[allowed], bounded=bounded.loc[allowed]).sort_values(
                    ["score", "candidate_id", "holding_sessions"], ascending=[False, True, True],
                )
                if not ranked.empty:
                    extension.prepare(ranked, period[1])
                    ranked = sequence._policy_relabel(ranked, extension, inputs.position_limit)
                    extension.updates.clear()
                    fields = [*sequence.SEQUENCE_ORDER_FIELDS, "score", "bounded"]
                    by_date = dict(tuple(ranked[fields].groupby("signal_date", sort=False)))
        yield month, calendar[calendar.to_period("M") == month], by_date, coverage


# Score each month once for both portfolio studies. The overlay control reuses the bounded
# options account so its comparison starts from the identical option ledger.
def _replay_portfolios(inputs, sequence, model, calibration, period, source_max, hurdles, modes, scenarios, stock_orders, label):
    accounts = sequence._ranking_accounts(inputs)
    windows = tuple(map(str, inputs.horizons))
    if len(windows) > 1 or "variable" in modes:
        windows = ("variable", *windows)
    limits = dict(max_position_fraction=inputs.settings["max_position_fraction"],
                  max_reserved_fraction=inputs.settings["max_reserved_fraction"])
    guard_books = {(guard, mode, account): sequence.SequenceBook(inputs, *capacity, **limits)
                   for guard in GUARDS for mode in windows for account, capacity in accounts.items()}
    overlays = {_account_name(method, rules): (method, rules) for rules in scenarios for method in STOCK_ARMS}
    overlay_books = {(name, mode, "portfolio"): sequence.SequenceBook(inputs, *accounts["portfolio"], **limits)
                     for mode in modes for name in overlays}
    coverage = []
    for month, dates, by_date, counts in _ranked_months(inputs, sequence, model, calibration, period, source_max, label):
        if counts is not None:
            coverage.append(counts)
        for day in dates:
            for book in guard_books.values():
                book.advance(day)
            ranked = by_date.get(day)
            portfolio_options = {}
            if ranked is not None:
                for account, hurdle in hurdles.items():
                    if hurdle is None:
                        continue
                    eligible = ranked.loc[ranked.score.gt(hurdle / 10000.)]
                    for guard in GUARDS:
                        rows = eligible if guard == CURRENT_GUARD else eligible.loc[eligible.bounded]
                        if "variable" in windows:
                            guard_books[guard, "variable", account].queue(rows)
                        if guard == DEFINED_RISK_GUARD and account == "portfolio" and "variable" in modes and not rows.empty:
                            portfolio_options["variable"] = rows
                        for horizon, group in rows.groupby("holding_sessions", sort=False):
                            mode = str(horizon)
                            guard_books[guard, mode, account].queue(group)
                            if guard == DEFINED_RISK_GUARD and account == "portfolio" and mode in modes:
                                portfolio_options[mode] = group
            for (name, mode, _), book in overlay_books.items():
                method, rules = overlays[name]
                _advance(book, day, rules)
                if mode in portfolio_options:
                    book.queue(portfolio_options[mode])
                stock = stock_orders.get((rules.holding_sessions, rules.budget, method), {}).get(day)
                if stock is not None and not stock.empty:
                    _queue_stocks(book, stock, rules)
        logger.debug("Portfolio %s replayed %s.", label, month)
    if any(book.positions or book.pending for books in (guard_books, overlay_books) for book in books.values()):
        raise ValueError(f"Step 7 portfolio {label} ended with unfinished positions or orders.")
    overlay_books.update({(OPTIONS, mode, "portfolio"): guard_books[DEFINED_RISK_GUARD, mode, "portfolio"] for mode in modes})
    fields = [*sequence.SCENARIO_KEYS, "scored", "liquid", *GUARDS, "month"]
    return guard_books, overlay_books, pd.concat(coverage, ignore_index=True) if coverage else pd.DataFrame(columns=fields)


def _scenarios(settings, inputs):
    modes = settings["option_holding_sessions"]
    if (not isinstance(modes, list) or not modes
            or any(not (mode == "variable" or type(mode) is int and mode in inputs.horizons)
                   for mode in modes) or len(set(modes)) != len(modes)):
        raise ValueError("Use distinct option holding periods in the risk comparison or 'variable'.")
    limits = {"stock_holding_sessions": len(inputs.sessions) - inputs.retry - 2,
              "stock_position_budgets": min(inputs.position_limit, inputs.benchmark["initial_cash"]),
              "stock_position_limits": inputs.benchmark["max_open_positions"]}
    grid = []
    for key, limit in limits.items():
        values = settings[key]
        if (not isinstance(values, list) or not values or any(type(v) is not int or not 0 < v <= limit for v in values)
                or len(set(values)) != len(values)):
            raise ValueError(f"sequence.portfolio.stock_overlay.{key} needs distinct positive integers up to {limit}.")
        grid.append(sorted(values))
    quantile = settings["stock_score_quantile"]
    minimum = settings["min_validation_stock_fills"]
    drawdown = settings["max_validation_drawdown_increase"]
    if (not 0. < quantile < 1. or type(minimum) is not int or minimum < 1 or not 0. <= drawdown < 1.):
        raise ValueError("Use a stock score quantile in (0, 1), positive minimum fills, and drawdown tolerance in [0, 1).")
    for key, default in (("rolling_lookback_sessions", 126), ("rolling_min_alerts", 100)):
        value = settings.get(key, default)
        if type(value) is not int or value < 1:
            raise ValueError(f"sequence.portfolio.stock_overlay.{key} must be a positive integer.")
    return list(map(str, modes)), [StockRules(hold, budget, slots)
                                  for hold in grid[0] for budget in grid[1] for slots in grid[2]]


# Build one observable earnings alert per issuer and fiscal quarter.
def _earnings_alerts(inputs, first, last):
    shared_market = ["spx_realized_volatility_20d", "vix_level"]
    fields = [*KEYS, "fiscal_period", "stock_price", "atm_iv", EPS, IV_FIELDS[0],
              *[name for name in MARKET_FIELDS if name not in shared_market]]
    files = [path for path in sorted((inputs.source / "daily_features").glob("*.parquet"))
             if first.year - 1 <= int(path.stem) <= last.year]
    if not files:
        raise FileNotFoundError("No completed Step 3 daily features for the stock overlay.")
    daily = pd.concat([pd.read_parquet(path, columns=fields) for path in files], ignore_index=True)
    daily = daily.sort_values(["security_id", "signal_date"])
    by_security = daily.groupby("security_id", sort=False)
    prior = by_security[["signal_date", IV_FIELDS[0]]].shift(5)
    index = inputs.sessions.get_indexer(daily.signal_date)
    prior_index = inputs.sessions.get_indexer(prior.signal_date)
    lag_valid = (prior_index >= 0) & (index - prior_index == 5)
    daily[IV_FIELDS[1]] = (daily[IV_FIELDS[0]] - prior[IV_FIELDS[0]]).where(lag_valid)
    alerts = (daily.loc[daily.days_to_estimated_earnings.between(8, 14) & daily.fiscal_period.notna()
                        & daily.atm_iv.gt(0.) & daily.stock_price.gt(0.)]
              .sort_values(["signal_date", "security_id"]).drop_duplicates(["issuer_id", "fiscal_period"]))
    alerts = alerts.loc[alerts.signal_date.between(first, last) & alerts.signal_date.isin(inputs.decisions)]
    alerts = alerts.merge(inputs.market[["signal_date", *shared_market]], on="signal_date", validate="many_to_one")
    complete = np.isfinite(alerts[IV_FIELDS].to_numpy(dtype=float, na_value=np.nan)).all(axis=1)
    alerts = alerts.loc[complete].copy()
    alerts["entry_index"] = inputs.sessions.get_indexer(alerts.signal_date) + 1
    return alerts


def _training_labels(inputs, raw_market, stock_start, alerts, holds):
    train_end = inputs.periods["train"][1]
    end = inputs.sessions.searchsorted(train_end, side="right") - 1
    dates = inputs.sessions[:end + 1]
    train = alerts.loc[alerts.signal_date.between(stock_start, train_end)].copy()
    if train.empty:
        raise ValueError("No complete pre-earnings stock signals in the configured training period.")
    returns = pd.read_parquet(inputs.source / "daily_stocks.parquet",
                              columns=["date", "security_id", "return_ex_distributions"], filters=[
                                  ("date", ">=", stock_start), ("date", "<=", train_end),
                                  ("security_id", "in", train.security_id.unique().tolist())])
    matrix = returns.pivot(index="date", columns="security_id", values="return_ex_distributions").reindex(dates)
    series = matrix.to_numpy(dtype=float, na_value=np.nan)
    good = np.isfinite(series) & (series > -1.)
    growth = np.log1p(np.where(good, series, 0.)).cumsum(axis=0)
    missing = (~good).cumsum(axis=0, dtype=np.int32)
    close = inputs.normalized.get("market_sources", {}).get("spx", {}).get("close_column", "SPX")
    market = pd.read_csv(raw_market, usecols=["DATE", close])
    market["DATE"] = pd.to_datetime(market.DATE, format="%m/%d/%Y")
    index_close = market.set_index("DATE")[close].reindex(dates).to_numpy(dtype=float)
    labels = {}
    securities = matrix.columns.get_indexer(train.security_id)
    for hold in holds:
        entry = train.entry_index.to_numpy()
        valid = (entry + hold <= end) & (securities >= 0)
        rows = train.loc[valid].copy()
        first, last, security = entry[valid], entry[valid] + hold, securities[valid]
        usable = (missing[last, security] == missing[first, security]) & (index_close[first] > 0.)
        rows = rows.loc[usable].copy()
        first, last, security = first[usable], last[usable], security[usable]
        rows["target"] = np.expm1(growth[last, security] - growth[first, security]) - (
            index_close[last] / index_close[first] - 1.)
        labels[hold] = rows.loc[np.isfinite(rows.target)]
    return labels


def _rolling_iv_floor(scored, sessions, base_floor, lookback, min_alerts):
    """Match the recent agreement count in the IV tail, using only prior sessions."""
    positions = sessions.get_indexer(scored.signal_date)
    order = np.argsort(positions, kind="stable")
    ordered_positions = positions[order]
    iv = scored.iv_score.to_numpy()[order]
    agreement_count = np.r_[0, scored.agreement.to_numpy(dtype=bool)[order].cumsum()]
    floors = np.full(len(scored), np.inf)
    _, starts = np.unique(ordered_positions, return_index=True)
    stops = np.r_[starts[1:], len(scored)]
    for start, stop in zip(starts, stops):
        day = ordered_positions[start]
        low = np.searchsorted(ordered_positions, day - lookback)
        count = int(agreement_count[start] - agreement_count[low])
        if start - low >= min_alerts and count:
            history = iv[low:start]
            floors[order[start:stop]] = max(base_floor, float(np.partition(history, -count)[-count]))
    return floors


def _forecasts(inputs, market_file, windows, settings, holds):
    train_start = max(inputs.periods["train"][0], pd.Timestamp(settings["stock_training_start"]))
    if pd.isna(train_start) or train_start > inputs.periods["train"][1]:
        raise ValueError("sequence.portfolio.stock_overlay.stock_training_start must precede the Step 8 training end.")
    last = max(period[1] for period in windows.values())
    alerts = _earnings_alerts(inputs, train_start, last)
    train_sets = _training_labels(inputs, market_file, train_start, alerts, holds)
    first_fold = min(period[0] for name, period in windows.items() if name.startswith("fold_"))
    calibration = alerts.signal_date.ge(inputs.periods["validation"][0]) & alerts.signal_date.lt(first_fold)
    lookback = settings.get("rolling_lookback_sessions", 126)
    min_alerts = settings.get("rolling_min_alerts", 100)
    scores, audit = {}, []
    for hold, train in train_sets.items():
        if train.empty:
            raise ValueError(f"No complete stock overlay training labels for {hold} sessions.")
        scored = alerts.copy()
        y = train.target.to_numpy()
        y = np.clip(y, *np.quantile(y, [.01, .99]))
        for name, features in (("market_score", MARKET_FIELDS), ("iv_score", [*MARKET_FIELDS, *IV_FIELDS])):
            x = train[features].replace([np.inf, -np.inf], np.nan)
            test = scored[features].replace([np.inf, -np.inf], np.nan)
            with threadpool_limits(limits=1):
                model = make_pipeline(SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
                                      StandardScaler(), Ridge(alpha=100.)).fit(x, y)
                scored[name] = model.predict(test)
        reference = scored.loc[calibration, "iv_score"]
        calibration_source = "pre_fold_validation"
        if reference.empty:
            reference = scored.loc[scored.signal_date.le(inputs.periods["train"][1]), "iv_score"]
            calibration_source = "training_scores"
        floor = float(reference.abs().quantile(settings["stock_score_quantile"]))
        scored["agreement"] = scored.iv_score.ge(floor) & scored.iv_score.gt(0.) & scored[EPS].gt(0.)
        scored["rolling_iv_floor"] = _rolling_iv_floor(scored, inputs.sessions, floor, lookback, min_alerts)
        scores[hold] = scored
        audit.append({"stock_holding_sessions": hold, "training_rows": len(train), "training_start": train_start,
                      "training_end": inputs.periods["train"][1], "calibration_source": calibration_source,
                      "calibration_rows": len(reference), "iv_score_floor": floor,
                      "rolling_lookback_sessions": lookback, "rolling_min_alerts": min_alerts})
    return scores, pd.DataFrame(audit)


# Size from the signal quote and match the stock control arms before computing any fills.
def _stock_candidates(rows, market, inputs, budget):
    quotes = [market[1][day].reset_index() for day in rows.signal_date.unique() if day in market[1]]
    if not quotes:
        return rows.iloc[:0]
    quotes = pd.concat(quotes, ignore_index=True).rename(columns={"date": "signal_date"})
    rows = rows.merge(quotes, on=KEYS, validate="one_to_one")
    rows = rows.loc[rows.bid.gt(0.) & rows.ask.ge(rows.bid) & rows.price_is_quote_average.eq(False)].copy()
    fee = inputs.execution["stock_fee_per_share"]
    spread = rows.ask - rows.bid
    slippage = inputs.execution["stock_spread_slippage"]
    price = rows.ask + slippage * spread + fee
    roundtrip_fraction = ((1. + 2. * slippage) * spread + 2. * fee) / rows.ask
    rows["net_iv_score"] = rows.iv_score - roundtrip_fraction
    shares = np.floor(budget / price)
    allowed = shares.between(1, np.iinfo(np.int16).max)
    if inputs.execution["stock_volume_share"] is not None:
        allowed &= shares.le(np.floor(rows.volume * inputs.execution["stock_volume_share"]))
    rows = rows.loc[allowed].copy()
    qty = shares.loc[rows.index].astype(int)
    keys = rows.signal_date.dt.strftime("%Y%m%d") + "-" + rows.security_id.astype(str) + f"-{budget}"
    return rows.assign(candidate_id=STOCK_PREFIX + keys, trade_type="long_stock", stock_shares=qty,
                       signal_capital=price.loc[rows.index] * qty, exit_fee_buffer=qty * fee,
                       cash_collateral=0., leg_count=1, expiry=pd.NaT,
                       planned_entry_date=inputs.sessions[rows.entry_index.to_numpy(dtype=int)])


def _stock_legs(packages):
    return packages[["candidate_id"]].assign(leg_number=1, instrument_type="stock", contract_id=-1,
                                            option_type="", signed_quantity=packages.stock_shares,
                                            strike=np.nan, expiry=pd.NaT, multiplier=1)


def _rank_stocks(rows, score):
    return rows.loc[rows[score].gt(0.)].sort_values([score, "candidate_id"], ascending=[False, True])


def _match_stock_opportunities(rows, dates, score):
    counts = dates.groupby("signal_date").size()
    ranked = _rank_stocks(rows.loc[rows.signal_date.isin(counts.index)], score)
    return ranked.loc[ranked.groupby("signal_date").cumcount() < ranked.signal_date.map(counts)]


def _stock_rankings(rows):
    agreement = _rank_stocks(rows.loc[rows.agreement], "iv_score")
    rolling = _rank_stocks(rows.loc[rows.iv_score.ge(rows.rolling_iv_floor)], "iv_score")
    return {
        AGREEMENT: agreement,
        MARKET: _match_stock_opportunities(rows, agreement, "market_score"),
        IV: _match_stock_opportunities(rows, agreement, "iv_score"),
        ROLLING_IV: rolling,
        ROLLING_MARKET: _match_stock_opportunities(rows, rolling, "market_score"),
        ROLLING_NET_IV: _match_stock_opportunities(rows, rolling, "net_iv_score"),
    }


def _stock_orders(inputs, sequence, scores, period, scenarios, events):
    tools = inputs.execution_tools
    days = inputs.sessions
    low, high = days.searchsorted(period[0]), days.searchsorted(period[1], side="right") - 1
    active = {hold: rows.loc[rows.signal_date.between(*period) & (rows.entry_index + hold + inputs.retry <= high)]
              for hold, rows in scores.items()}
    ids = sorted(set().union(*(rows.security_id.unique() for rows in active.values())))
    fields = tools["EXEC_CANDIDATE_FIELDS"]
    if not ids:
        return {}, pd.DataFrame(columns=fields), ({}, {})
    market = tools["_load_execution_market"](inputs.source, inputs.normalized, days, low, high, [], ids)
    by_scenario, packages = {}, []
    for hold, budget in sorted({(rules.holding_sessions, rules.budget) for rules in scenarios}):
        if active[hold].empty:
            continue
        rows = _stock_candidates(active[hold], market, inputs, budget)
        if rows.empty:
            continue
        ranked = _stock_rankings(rows)
        chosen = pd.concat(ranked.values()).drop_duplicates("candidate_id")
        if chosen.empty:
            continue
        parts = []
        for _, signals in chosen.groupby("signal_date", sort=False):
            candidates = signals[fields]
            choices = candidates[["candidate_id"]].assign(first_preferred_horizon=hold, last_preferred_horizon=hold)
            exit_date = days[signals.entry_index.iloc[0] + hold]
            parts.extend(tools["_replay_one_signal"](candidates, choices, _stock_legs(candidates), market,
                                                     days, {hold: exit_date}, events, inputs.execution))
        labels = pd.concat(parts, ignore_index=True)
        if len(labels) != len(chosen) or not labels.outcome_through_date.le(period[1]).all():
            raise ValueError("Stock overlay labels do not reconcile within the replay period.")
        labels["pnl"] = labels.net_pnl.where(labels.exit_status.ne("unresolved"), -labels.committed_capital)
        labels["pnl"] = labels.pnl.where(labels.entry_status.eq("filled"), 0.)
        outcome_fields = [field for field in sequence.SEQUENCE_ORDER_FIELDS if field not in rows.columns]
        for method, picks in ranked.items():
            orders = picks.merge(labels[["candidate_id", *outcome_fields]], on="candidate_id", validate="one_to_one")
            by_scenario[hold, budget, method] = dict(tuple(orders[sequence.SEQUENCE_ORDER_FIELDS].groupby("signal_date")))
        packages.append(chosen[fields])
    registry = pd.concat(packages, ignore_index=True).drop_duplicates("candidate_id") if packages else pd.DataFrame(columns=fields)
    return by_scenario, registry, market


# Submit options first. Both asset classes use the same cash, reserve, issuer, and order limits.
def _queue_stocks(book, ranked, rules):
    open_stock = sum(order.candidate_id.startswith(STOCK_PREFIX) for _, order in book.positions.values())
    slots = min(rules.slots - open_stock, book.order_limit - len(book.pending),
                book.capacity - len(book.positions) - len(book.pending))
    cash = book.available_cash() - sum(order.signal_capital + order.exit_fee_buffer for order in book.pending)
    if slots <= 0 or cash <= 0.:
        return
    cap = min(book.position_cap(), rules.budget)
    seen = set(book.positions) | {order.issuer_id for order in book.pending}
    for order in ranked.itertuples(index=False):
        needed = order.signal_capital + order.exit_fee_buffer
        if order.issuer_id in seen or needed > cash + 1e-9 or order.signal_capital > cap + 1e-9:
            continue
        book.pending.append(order)
        cash -= needed
        seen.add(order.issuer_id)
        slots -= 1
        if not slots:
            break


def _advance(book, day, rules):
    if rules is not None:
        for index, order in enumerate(book.pending):
            if (order.candidate_id.startswith(STOCK_PREFIX) and order.entry_status == "filled"
                    and order.committed_capital > rules.budget + 1e-9):
                book.pending[index] = order._replace(entry_status="stock_capital_limit")
    book.advance(day)


def _account_name(method, rules):
    return f"{method}__{rules.label}"


# Value funded positions on the same daily liquidation quotes.
def _package_loader(sequence, registry, stock_market):
    def load(inputs, month, records, through):
        stock = records.candidate_id.str.startswith(STOCK_PREFIX)
        if not stock.any():
            return sequence._archive_packages_and_market(inputs, month, records, through)
        packages = registry.loc[registry.candidate_id.isin(records.loc[stock, "candidate_id"])]
        legs = _stock_legs(packages)
        if stock.all():
            return packages, legs, stock_market
        option_packages, option_legs, (options, quotes) = sequence._archive_packages_and_market(
            inputs, month, records.loc[~stock], through)
        first = records.entry_fill_date.min()
        for day, rows in stock_market[1].items():
            if first <= day <= through:
                archived = quotes.get(day)
                quotes[day] = rows if archived is None else pd.concat([archived, rows.loc[~rows.index.isin(archived.index)]])
        packages = pd.concat([option_packages, packages], ignore_index=True)
        legs = pd.concat([option_legs, legs], ignore_index=True)
        return packages, legs, (options, quotes)

    return load


# Show how much comes from new stock trades and how much comes from changed option fills.
def _account_comparison(summary, trades, modes, scenarios):
    fills = trades.loc[trades.entry_status.eq("filled")]
    records = []
    metrics = ["net_pnl", "net_return", "max_marked_drawdown", "annualized_sharpe", "pnl_excluding_top_5"]
    for mode in modes:
        accounts = summary.loc[summary.horizon.eq(mode)].set_index("method")
        baseline = accounts.loc[OPTIONS]
        mode_fills = fills.loc[fills.horizon.eq(mode)]
        control = mode_fills.loc[mode_fills.method.eq(OPTIONS)]
        base_options = set(zip(control.candidate_id, control.holding_sessions))
        for rules in scenarios:
            market, iv, agreement, rolling, rolling_market = (
                accounts.loc[_account_name(arm, rules)] for arm in (MARKET, IV, AGREEMENT, ROLLING_IV, ROLLING_MARKET)
            )
            for method in STOCK_ARMS:
                name = _account_name(method, rules)
                account = accounts.loc[name]
                funded = mode_fills.loc[mode_fills.method.eq(name)]
                stock = funded.candidate_id.str.startswith(STOCK_PREFIX).fillna(False).astype(bool)
                stocks, options = funded.loc[stock], funded.loc[~stock]
                option_keys = set(zip(options.candidate_id, options.holding_sessions))
                stock_pnl = float(stocks.pnl.sum())
                option_change = float(options.pnl.sum() - baseline.net_pnl)
                if not np.isclose(stock_pnl + option_change, account.net_pnl - baseline.net_pnl, atol=1e-6, rtol=0.):
                    raise ValueError("Stock overlay P&L and changed option P&L do not reconcile to the total.")
                records.append({
                    "option_holding_sessions": mode, "scenario": rules.label, "stock_method": method,
                    "stock_holding_sessions": rules.holding_sessions, "stock_position_budget": rules.budget,
                    "stock_position_limit": rules.slots, "stock_fills": len(stocks), "option_fills": len(options),
                    "stock_net_pnl": stock_pnl, "option_pnl_change": option_change,
                    "option_fills_missing_vs_defined_risk": len(base_options - option_keys),
                    "option_fills_new_vs_defined_risk": len(option_keys - base_options),
                    "pnl_change_vs_defined_risk": account.net_pnl - baseline.net_pnl,
                    "pnl_change_vs_market": account.net_pnl - market.net_pnl,
                    "pnl_change_vs_iv": account.net_pnl - iv.net_pnl,
                    "pnl_change_vs_agreement": account.net_pnl - agreement.net_pnl,
                    "pnl_change_vs_rolling_iv": account.net_pnl - rolling.net_pnl,
                    "pnl_change_vs_rolling_market": account.net_pnl - rolling_market.net_pnl,
                    "drawdown_increase_vs_defined_risk": baseline.max_marked_drawdown - account.max_marked_drawdown,
                    **{metric: account[metric] for metric in metrics},
                })
    return pd.DataFrame(records)


# Report both guards side by side and verify the historical Step 7 baseline.
def _comparison(summary):
    keys = ["horizon", "policy"]
    values = ["fills", "unresolved", "net_pnl", "net_return", "max_marked_drawdown", "annualized_sharpe",
              "pnl_excluding_top_5", "pnl_excluding_top_issuer", "worst_fill_pnl"]
    current = summary.loc[summary.method.eq(CURRENT_GUARD), [*keys, *values]]
    bounded = summary.loc[summary.method.eq(DEFINED_RISK_GUARD), [*keys, *values]]
    pairs = current.merge(bounded, on=keys, validate="one_to_one", suffixes=("_current", "_defined_risk"))
    for field in values:
        pairs[f"{field}_change"] = pairs[f"{field}_defined_risk"] - pairs[f"{field}_current"]
    return pairs


def _guard_reports(output, inputs, sequence, reports, coverage, block_weeks, primary):
    trades, equity, summary, annual = reports
    keys = sequence.ACCOUNT_KEYS
    worst = (trades.loc[trades.entry_status.eq("filled")].groupby(keys, as_index=False).pnl.min()
             .rename(columns={"pnl": "worst_fill_pnl"}))
    summary = summary.merge(worst, on=keys, how="left", validate="one_to_one")
    pairs = _comparison(summary)
    effects = sequence._paired_sequence_results(
        inputs, equity.assign(realized_equity=equity.marked_equity),
        [(DEFINED_RISK_GUARD, CURRENT_GUARD)], block_weeks,
    )
    output.mkdir(parents=True)
    for name, frame in (
        ("summary", summary), ("comparison", pairs), ("annual_returns", annual),
        ("paired_effects", effects), ("strategy_contributions", sequence._strategy_contributions(trades)),
        ("candidate_coverage", coverage),
    ):
        frame.to_csv(output / f"{name}.csv", index=False)
    if primary is not None:
        pairs.loc[pairs.horizon.eq(str(primary))].to_csv(output / "primary_comparison.csv", index=False)
    trades.to_parquet(output / "trades.parquet", index=False)
    equity.to_parquet(output / "daily_equity.parquet", index=False)
    return summary, pairs


def _baseline_check(run, summary, same_horizons):
    source = pd.read_csv(run / "historical_test/ranking/summary.csv", dtype={"horizon": str})
    keys = ["horizon", "policy"]
    values = ["orders", "fills", "unresolved", "net_pnl", "max_marked_drawdown"]
    current = summary.loc[summary.method.eq(CURRENT_GUARD), [*keys, *values]]
    if not same_horizons:
        current = current.loc[current.horizon.ne("variable")]
    source = source.loc[source.method.eq(SOURCE_ARM), [*keys, *values]]
    checks = current.merge(source, on=keys, how="left", validate="one_to_one", suffixes=("_refit", "_source"))
    checks["matches"] = np.logical_and.reduce([
        np.isclose(checks[f"{field}_refit"], checks[f"{field}_source"], rtol=0., atol=1e-6)
        for field in values
    ])
    return checks


def _overlay_reports(inputs, sequence, reports, modes, scenarios, block_weeks, destination):
    trades, equity, summary, annual = reports
    comparison = _account_comparison(summary, trades, modes, scenarios)
    effects = []
    for rules in scenarios:
        market, iv, agree, rolling, rolling_market, rolling_net = (_account_name(method, rules) for method in STOCK_ARMS)
        pairs = [(name, OPTIONS) for name in (market, iv, agree, rolling, rolling_market, rolling_net)]
        pairs.extend([(agree, market), (agree, iv), (rolling, iv), (rolling, rolling_market),
                      (rolling_net, agree), (rolling_net, iv), (rolling_net, rolling), (rolling_net, rolling_market)])
        options = equity.loc[equity.method.isin([OPTIONS, market, iv, agree, rolling, rolling_market, rolling_net])]
        effect = sequence._paired_sequence_results(
            inputs, options.assign(realized_equity=options.marked_equity), pairs, block_weeks)
        effects.append(effect.assign(scenario=rules.label))
    destination.mkdir(parents=True)
    for name, frame in (("summary", summary), ("comparison", comparison), ("annual_returns", annual),
                        ("paired_effects", pd.concat(effects, ignore_index=True))):
        frame.to_csv(destination / f"{name}.csv", index=False)
    trades.to_parquet(destination / "trades.parquet", index=False)
    equity.to_parquet(destination / "daily_equity.parquet", index=False)
    return summary, comparison


# Mark each unique package once across the risk and overlay comparisons. The report writer
# can then split the shared valuation by account without reading the same quotes twice.
def _portfolio_reports(inputs, sequence, books, package_loader):
    trades, equity, summary, annual = sequence._sequence_reports(inputs, books)
    equity, _ = sequence._policy_mark_equity(inputs, trades, equity, package_loader=package_loader)
    summary, annual = sequence._marked_policy_reports(inputs, summary, annual, equity)
    summary = sequence._robust_summary(summary, trades, equity, inputs.benchmark["initial_cash"])
    ledger = (trades, equity, summary, annual)
    return (tuple(frame.loc[frame.method.isin(GUARDS)] for frame in ledger),
            tuple(frame.loc[~frame.method.isin(GUARDS)] for frame in ledger))


def _validation_selection(folds, modes, settings):
    keys = ["option_holding_sessions", "scenario", "stock_method"]
    candidates = folds.loc[folds.stock_method.isin([AGREEMENT, ROLLING_NET_IV])]
    stability = (candidates.groupby(keys, as_index=False)
                 .agg(folds=("fold", "size"), stock_fills=("stock_fills", "sum"),
                      median_pnl_change_vs_defined_risk=("pnl_change_vs_defined_risk", "median"),
                      median_pnl_change_vs_market=("pnl_change_vs_market", "median"),
                      median_pnl_change_vs_iv=("pnl_change_vs_iv", "median"),
                      positive_folds_vs_defined_risk=("pnl_change_vs_defined_risk", lambda v: int(v.gt(0.).sum())),
                      positive_folds_vs_market=("pnl_change_vs_market", lambda v: int(v.gt(0.).sum())),
                      positive_folds_vs_iv=("pnl_change_vs_iv", lambda v: int(v.gt(0.).sum())),
                      worst_drawdown_increase=("drawdown_increase_vs_defined_risk", "max")))
    agreement = stability.stock_method.eq(AGREEMENT)
    stability["qualification_reference"] = np.where(agreement, MARKET, IV)
    positive_folds = stability.positive_folds_vs_market.where(agreement, stability.positive_folds_vs_iv)
    stability["qualifies"] = (stability.stock_fills.ge(settings["min_validation_stock_fills"])
                              & stability.positive_folds_vs_defined_risk.gt(stability.folds / 2)
                              & positive_folds.gt(stability.folds / 2)
                              & stability.worst_drawdown_increase.le(settings["max_validation_drawdown_increase"]))
    eligible = stability.loc[stability.qualifies].sort_values(
        ["median_pnl_change_vs_defined_risk", "median_pnl_change_vs_iv", "worst_drawdown_increase", "scenario", "stock_method"],
        ascending=[False, False, True, True, True])
    choices = eligible.drop_duplicates("option_holding_sessions")[keys]
    choice_index = pd.MultiIndex.from_frame(choices)
    stability["selected"] = pd.MultiIndex.from_frame(stability[keys]).isin(choice_index)
    selected = (pd.DataFrame({"option_holding_sessions": modes})
                .merge(choices, on="option_holding_sessions", how="left", validate="one_to_one").fillna(OPTIONS))
    return selected, stability


def _selected_summary(summary, selection):
    records = []
    for row in selection.itertuples(index=False):
        names = [OPTIONS]
        choice = OPTIONS
        if row.stock_method != OPTIONS:
            names.extend(f"{method}__{row.scenario}" for method in STOCK_ARMS)
            choice = f"{row.stock_method}__{row.scenario}"
        group = summary.loc[summary.horizon.eq(row.option_holding_sessions) & summary.method.isin(names)]
        records.append(group.assign(validation_choice=choice, validation_scenario=row.scenario))
    return pd.concat(records, ignore_index=True)


def _scope(settings, horizons):
    scope = settings["holding_sessions"]
    if scope == "all":
        scope = horizons
    elif (not isinstance(scope, list) or not scope or any(type(hold) is not int for hold in scope)
          or len(set(scope)) != len(scope) or not set(scope) <= set(horizons)):
        raise ValueError("sequence.portfolio.defined_risk.holding_sessions needs 'all' or distinct source holding periods.")
    primary = settings["primary_holding_sessions"]
    if primary is not None and (type(primary) is not int or primary < 1):
        raise ValueError("sequence.portfolio.defined_risk.primary_holding_sessions needs a positive integer or null.")
    return sorted(scope), primary if primary in scope else None


def _report_path(output, study, name):
    base = output / study
    return base / (f"validation/{name}" if name.startswith("fold_") else name)


def _standout_accounts(guards, overlays, selected, primary, *, historical):
    selected = selected.loc[selected.method.eq(selected.validation_choice)]
    records = [selected.assign(report="validation_selected")]
    if primary is not None:
        matched = guards.loc[guards.horizon.eq(str(primary)) & guards.policy.eq("portfolio")]
        records.append(matched.assign(report="primary_option_controls"))
    if historical:
        candidates = overlays.loc[overlays.method.ne(OPTIONS)].sort_values(["net_pnl", "method"], ascending=[False, True])
        records.append(candidates.drop_duplicates("horizon").assign(report="highest_pnl_in_period"))
    return pd.concat(records, ignore_index=True)


def _reference_reproduction(source, inputs, device, settings, standouts, selection, period, report):
    reference_path = Path(__file__).with_name("_sequence_portfolio_reference.json")
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    if (source.name != reference["ranking_source"] or inputs.provenance != reference["inputs_sha256"]
            or device != reference["device"] or [date.date().isoformat() for date in period] != reference["period"]):
        return None
    guard = settings["defined_risk"]
    overlay = settings["stock_overlay"]
    modes = set(map(str, overlay["option_holding_sessions"]))
    primary, scope = guard["primary_holding_sessions"], guard["holding_sessions"]
    if (primary != reference["defined_risk"]["primary_holding_sessions"] or (scope != "all" and primary not in scope)
            or ("variable" in modes and guard != reference["defined_risk"])):
        return None
    grid = ("option_holding_sessions", "stock_holding_sessions", "stock_position_budgets", "stock_position_limits")
    original = reference["stock_overlay"]
    if (any(not set(overlay[key]) <= set(original[key]) for key in grid)
            or any(overlay.get(key) != value for key, value in original.items() if key not in grid)):
        return None
    keys = ["report", "horizon", "policy", "method"]
    values = ["fills", "net_pnl", "max_marked_drawdown", "annualized_sharpe"]
    expected = pd.DataFrame(reference["accounts"])
    expected = expected.loc[expected.report.eq("primary_option_controls") | expected.horizon.isin(modes)]
    scenarios = {StockRules(hold, budget, slots).label for hold in overlay["stock_holding_sessions"]
                 for budget in overlay["stock_position_budgets"] for slots in overlay["stock_position_limits"]}
    needed = {method.partition("__")[2] for method in expected.method if "__" in method}
    if not needed <= scenarios:
        return None
    check = expected.merge(standouts[[*keys, *values]], on=keys, how="left", validate="one_to_one",
                           suffixes=("_reference", "_replay"))
    check["matches"] = np.logical_and.reduce([
        np.isclose(check[f"{field}_reference"], check[f"{field}_replay"], rtol=0., atol=1e-6) for field in values
    ])
    check.to_csv(report / "reference_reproduction.csv", index=False)
    expected_selection = {row["option_holding_sessions"]: row for row in reference["validation_selection"]
                          if row["option_holding_sessions"] in modes}
    actual_selection = {row["option_holding_sessions"]: row for row in selection.to_dict(orient="records")}
    matches = bool(check.matches.all() and actual_selection == expected_selection)
    if matches:
        logger.info("Reproduced all %s historical reference accounts.", len(check))
    else:
        logger.warning("Historical reference differs. See reference_reproduction.csv and the validation selection.")
    return matches


def run_portfolio_comparison(root, data, normalization, candidates, execution, benchmark, settings, source, manifest,
                             output, execution_tools, sequence):
    """Use one restored market model for the defined-risk and stock-overlay studies."""
    ranking = manifest.get("ranking", {})
    original = manifest["settings"]
    if (SOURCE_ARM not in ranking.get("ranking_arms", {})
            or any(original["ranking"].get(key) is not False for key in ("guard_bounded_only", "liquid_candidates_only"))):
        raise ValueError("The portfolio needs a completed ranking fit with both ranking candidate filters disabled.")
    source_horizons = manifest["holding_sessions"]
    horizons, primary = _scope(settings["defined_risk"], source_horizons)
    effective = {**original, **original["execution_study"], **original["ranking"], "holding_sessions": horizons}
    periods = {**manifest["benchmark_settings"], "final_test_period": benchmark["final_test_period"]}
    inputs = sequence.SequenceInputs(root, data, normalization, candidates, execution, periods, effective, execution_tools)
    if inputs.provenance != manifest["inputs_sha256"]:
        raise ValueError("The ranking fit and the current completed data differ. Set sequence.portfolio.source_run to null to refit.")
    overlay = settings["stock_overlay"]
    modes, scenarios = _scenarios(overlay, inputs)
    windows = {name: tuple(pd.DatetimeIndex(period)) for name, period in ranking["validation_windows"].items()
               if name.startswith("fold_")}
    if not windows:
        raise ValueError("The portfolio needs the ranking fit's chronological validation folds.")
    windows.update((name, inputs.periods[name]) for name in ("historical_test", "final_test") if name in inputs.periods)
    market_file = root / "data" / "raw" / data["run_id"] / "market" / "spx.csv"
    scores, diagnostics = _forecasts(inputs, market_file, windows, overlay, sorted({rule.holding_sessions for rule in scenarios}))
    events = execution_tools["_execution_events"](inputs.source, inputs.sessions)
    inputs.analyst, inputs.features = [], inputs.snapshot
    torch.set_num_threads(periods["neural_threads"])
    device = manifest["device"]
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
        logger.warning("CUDA is unavailable. Refitting the ranking source on CPU.")
    output.mkdir(parents=True)
    diagnostics.to_csv(output / "stock_model_fit.csv", index=False)
    model, calibration, checkpoint, model_name = _fit_snapshot(inputs, sequence, source, manifest, device)
    checkpoint.to_csv(output / "checkpoint_check.csv", index=False)
    weeks = manifest["bootstrap_block_weeks"]
    hurdles = ranking["ranking_hurdles_bps"]
    overlay_folds, guard_folds = [], []
    selection = None
    baseline_matches = None
    reproduction = None
    for name, period in windows.items():
        is_fold = name.startswith("fold_")
        if not is_fold and selection is None:
            folds = pd.concat(overlay_folds, ignore_index=True)
            selection, stability = _validation_selection(folds, modes, overlay)
            destination = output / "stock_overlay/validation"
            folds.to_csv(destination / "fold_comparison.csv", index=False)
            stability.to_csv(destination / "stability.csv", index=False)
            selection.to_csv(destination / "selection.csv", index=False)
            _save_guard_folds(output / "defined_risk/validation", guard_folds)
        logger.info("Replaying the portfolio for %s (%s through %s).", name, period[0].date(), period[1].date())
        orders, registry, market = _stock_orders(inputs, sequence, scores, period, scenarios, events)
        guard_books, overlay_books, coverage = _replay_portfolios(inputs, sequence, model, calibration, period,
            max(source_horizons), hurdles, modes, scenarios, orders, name)
        guard_dir = _report_path(output, "defined_risk", name)
        overlay_dir = _report_path(output, "stock_overlay", name)
        guards, overlays = _portfolio_reports(inputs, sequence, {**guard_books, **overlay_books},
                                              _package_loader(sequence, registry, market))
        del guard_books, overlay_books
        guard_summary, guard_comparison = _guard_reports(guard_dir, inputs, sequence, guards, coverage, weeks, primary)
        overlay_summary, overlay_comparison = _overlay_reports(inputs, sequence, overlays, modes, scenarios, weeks, overlay_dir)
        if is_fold:
            guard_folds.append(guard_comparison.assign(fold=name, start=period[0], end=period[1]))
            overlay_folds.append(overlay_comparison.assign(fold=name, start=period[0], end=period[1]))
            continue
        selected = _selected_summary(overlay_summary, selection)
        selected.to_csv(overlay_dir / "validation_selected.csv", index=False)
        overview = output / name
        overview.mkdir()
        standouts = _standout_accounts(guard_summary, overlay_summary, selected, primary, historical=name == "historical_test")
        standouts.to_csv(overview / "standouts.csv", index=False)
        if name == "historical_test":
            baseline = _baseline_check(source, guard_summary, sorted(source_horizons) == horizons)
            baseline.to_csv(guard_dir / "baseline_check.csv", index=False)
            baseline_matches = bool(not baseline.empty and baseline.matches.all())
            reproduction = _reference_reproduction(source, inputs, device, settings, standouts, selection, period, overview)
    return {"ranking_source": source.name, "settings": settings, "model": model_name, "device": device,
            "holding_sessions": horizons, "primary_holding_sessions": primary, "selection_hurdles_bps": hurdles,
            "bounded_strategy_allowlist": sorted(sequence.BOUNDED_STRATEGIES), "historical_baselines_match": baseline_matches,
            "historical_reference_matches": reproduction, "validation_selection": selection.to_dict(orient="records"),
            "periods": {name: [date.date().isoformat() for date in window] for name, window in windows.items()}}


def _save_guard_folds(destination, comparisons):
    folds = pd.concat(comparisons, ignore_index=True)
    folds.to_csv(destination / "fold_comparison.csv", index=False)
    stability = (folds.groupby(["horizon", "policy"], as_index=False)
                 .agg(folds=("fold", "size"), median_pnl_change=("net_pnl_change", "median"),
                      worst_pnl_change=("net_pnl_change", "min"),
                      positive_pnl_folds=("net_pnl_change", lambda pnl: pnl.gt(0.).sum()),
                      minimum_defined_risk_fills=("fills_defined_risk", "min")))
    stability.to_csv(destination / "stability.csv", index=False)
