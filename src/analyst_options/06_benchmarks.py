"""Fit and replay comparable trade selectors on dated, completed execution outcomes."""

from datetime import datetime, timezone
from hashlib import sha256
import json
from logging import getLogger
from pathlib import Path
import re
from runpy import run_path
from uuid import uuid4

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import torch
from torch import nn


logger = getLogger("analyst_options.benchmarks")
write_json = run_path(str(Path(__file__).with_name("_artifacts.py")))["write_json"]


BENCHMARK_KEYS = ["signal_date", "security_id", "issuer_id"]
LABEL_KEYS = ["candidate_id", "holding_sessions"]
LONG_PACKAGES = {"long_call", "long_put", "long_straddle", "long_strangle"}
MODEL_NAMES = ("ridge", "gradient_boosting", "market_neural", "analyst_market_neural", "stock_ridge")
RULE_NAMES = ("analyst_revision", "analyst_agreement", "tightest_spread")
METHOD_NAMES = (*RULE_NAMES, *MODEL_NAMES)
OUTCOME_COLS = [
    *LABEL_KEYS, "entry_status", "exit_status", "planned_entry_date", "entry_fill_date", "exit_date",
    "outcome_through_date", "committed_capital", "net_pnl",
]


# Align benchmark decisions to the completed execution windows. A signal enters a split only
# when its outcome can be observed within that split's final session.
def _benchmark_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _benchmark_digest(path):
    return sha256(path.read_bytes()).hexdigest()


def _benchmark_periods(settings, calendar_coverage):
    periods = {}
    last = None
    for name in ("train", "validation", "historical_test", "final_test"):
        period = settings[f"{name}_period"]
        if name == "final_test" and period is None:
            continue
        dates = pd.DatetimeIndex(period)
        if len(dates) != 2 or dates.isna().any() or dates[0] > dates[1]:
            raise ValueError(f"Supply two ordered dates for {name}_period.")
        if dates[0] < calendar_coverage[0] or dates[1] > calendar_coverage[1]:
            raise ValueError(f"{name}_period falls outside the common normalized data coverage.")
        if last is not None and dates[0] <= last:
            raise ValueError("Training, validation, historical test, and final test must be chronological and disjoint.")
        periods[name] = tuple(dates)
        last = dates[1]
    return periods


class BenchmarkInputs:
    """Read matched point-in-time features and option labels a signal month at a time."""

    def __init__(self, root, data, normalization, candidates, execution, settings):
        self.settings = settings
        self.strategies = settings["strategies"]
        self.recipes = settings["recipes"]
        for name in (data["run_id"], normalization.get("dataset_name", "daily"), candidates["dataset_name"],
                     execution["dataset_name"], settings["dataset_name"]):
            if not isinstance(name, str) or not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", name):
                raise ValueError("Use lowercase run and dataset names with letters, digits, underscores, or hyphens.")
        if (not isinstance(self.strategies, list) or not self.strategies
                or len(set(self.strategies)) != len(self.strategies) or not set(self.strategies) <= LONG_PACKAGES):
            raise ValueError("Benchmark strategies must be long calls, puts, straddles, or strangles.")
        if settings["signal_frequency"] not in {"daily", "weekly"}:
            raise ValueError("Use daily or weekly benchmark signals.")
        for name in ("fit_sample_per_signal_horizon", "max_open_positions", "max_orders_per_signal",
                     "boosting_iterations", "neural_epochs", "neural_threads", "bootstrap_replicates"):
            if type(settings[name]) is not int or settings[name] < 1:
                raise ValueError(f"benchmark.{name} must be a positive integer.")
        if not 0 < settings["max_position_capital"] <= settings["initial_cash"] < np.inf:
            raise ValueError("Set positive finite initial cash and a position cap no greater than initial cash.")
        if not 0 < settings["ridge_alpha"] < np.inf:
            raise ValueError("Set a positive finite ridge penalty.")

        self.source = root / "data" / "processed" / data["run_id"] / normalization.get("dataset_name", "daily")
        self.candidate_root = self.source / candidates["dataset_name"]
        normalized_path = self.source / "normalization.json"
        candidate_path = self.candidate_root / "candidates.json"
        self.outcome_root = self.candidate_root / execution["dataset_name"]
        outcome_path = self.outcome_root / "outcomes.json"
        if not outcome_path.is_file():
            raise FileNotFoundError("Run Step 05 with 'app.py outcomes' before running benchmarks.")
        self.normalized = _benchmark_json(normalized_path)
        self.candidates = _benchmark_json(candidate_path)
        self.provenance = {"normalization": _benchmark_digest(normalized_path),
                           "candidates": _benchmark_digest(candidate_path)}
        if (self.normalized["run_id"] != data["run_id"]
                or self.candidates["input_sha256"] != self.provenance["normalization"]):
            raise ValueError("The completed candidates do not match the current normalized data.")
        if not self.recipes or not set(self.recipes) <= {recipe["name"] for recipe in self.candidates["settings"]["recipes"]}:
            raise ValueError("Select maturity recipes from the completed Step 04 manifest.")
        available = self.candidates["holding_sessions"]
        horizons = settings["holding_sessions"]
        if horizons != "all" and (not isinstance(horizons, list) or any(type(day) is not int for day in horizons)):
            raise ValueError("Benchmark holding_sessions must be 'all' or a list of trading-session counts.")
        self.horizons = sorted(available if horizons == "all" else horizons)
        if (not self.horizons or len(set(self.horizons)) != len(self.horizons) or
                any(type(horizon) is not int or horizon not in available for horizon in self.horizons)
                or settings["primary_holding_sessions"] not in self.horizons):
            raise ValueError("Use distinct Step 04 holding periods and a primary horizon in that set.")
        self.outcomes = _benchmark_json(outcome_path)
        self.execution = self.outcomes["settings"]
        if (self.outcomes["normalization_sha256"] != self.provenance["normalization"]
                or self.outcomes["candidate_sha256"] != self.provenance["candidates"]):
            raise ValueError("The Step 05 outcomes do not match the completed Steps 03 and 04.")
        missing = sorted(set(self.horizons) - set(self.outcomes["holding_sessions"]))
        if missing:
            raise ValueError(f"Step 05 is missing holding periods {missing}. Build outcomes for those periods.")
        strategies = self.execution["strategies"]
        if strategies != "all" and not set(self.strategies) <= set(strategies):
            raise ValueError("The Step 05 archive is missing benchmark strategies.")
        self.provenance["outcomes"] = _benchmark_digest(outcome_path)

        coverage = pd.DatetimeIndex(self.normalized["sample_period"])
        self.periods = _benchmark_periods(settings, coverage)
        calendar = pd.read_parquet(self.source / "signal_calendar.parquet", columns=["signal_date"])
        self.sessions = pd.DatetimeIndex(calendar.signal_date)
        if not self.sessions.is_monotonic_increasing or not self.sessions.is_unique:
            raise ValueError("The signal calendar must contain unique, ordered sessions.")
        self.signal_dates = self.sessions
        if settings["signal_frequency"] == "weekly":
            dated = pd.Series(self.sessions)
            self.signal_dates = pd.DatetimeIndex(dated.groupby(dated.dt.to_period("W-FRI")).max())
        self.retry = self.execution["exit_retry_sessions"]
        self.groups = self.normalized["pilot_predictors"]
        self.shared_fields = self.groups["stock"] + self.groups["option"] + self.groups["market"]
        self.option_fields = [*self.shared_fields, *self.groups["candidate"], "holding_sessions",
                              *[f"strategy_{name}" for name in self.strategies]]
        self.analyst_fields = [*self.option_fields, *self.groups["analyst"]]
        self.stock_fields = [*self.shared_fields, *self.groups["analyst"], "holding_sessions"]
        self.market_features = pd.read_parquet(self.source / "market_features.parquet",
                                               columns=["signal_date", *self.groups["market"]])
        self.stock = BenchmarkStockMarket(self.source, self.sessions, self.execution)

    def eligible_dates(self, period, horizons):
        start, end = period
        final = self.sessions.searchsorted(end, side="right") - 1
        last_signal_index = final - max(horizons) - self.retry - 1
        if last_signal_index < 0:
            return self.signal_dates[:0]
        return self.signal_dates[(self.signal_dates >= start) & (self.signal_dates <= self.sessions[last_signal_index])]

    def months(self, period, horizons, sample=False):
        dates = self.eligible_dates(period, horizons)
        for month in dates.to_period("M").unique():
            selected = dates[dates.to_period("M") == month]
            options, stocks = self._month(month.strftime("%Y%m"), selected, horizons, sample)
            for frame in (options, stocks):
                if not frame.empty and not frame.outcome_through_date.le(period[1]).all():
                    raise ValueError(f"An outcome in {month} crosses the period boundary.")
            yield options, stocks

    def _month(self, month, dates, horizons, sample):
        if month not in self.candidates["months"]:
            raise FileNotFoundError(f"No completed candidates for signal month {month}.")
        directory = self.candidate_root / month
        filters = [("signal_date", "in", dates.tolist()), ("trade_type", "in", self.strategies)]
        choices = pd.read_parquet(directory / "choices.parquet", columns=[
            "candidate_id", "first_preferred_horizon", "last_preferred_horizon"],
            filters=[*filters, ("recipe", "in", self.recipes)])
        pairs = [choices.loc[choices.first_preferred_horizon.le(horizon) & choices.last_preferred_horizon.ge(horizon),
                             ["candidate_id"]].drop_duplicates().assign(holding_sessions=horizon)
                 for horizon in horizons]
        candidates = pd.read_parquet(directory / "candidates.parquet",
                                     columns=["candidate_id", *BENCHMARK_KEYS, "trade_type", "signal_spread",
                                              "gross_option_premium", "option_leg_count", *self.groups["candidate"]],
                                     filters=[*filters, ("gross_option_premium", "<=", self.settings["max_position_capital"])])
        spread = candidates.signal_spread
        width = candidates.gross_option_premium * spread / (1 + spread / 2)
        candidates["signal_capital"] = (candidates.gross_option_premium + width * self.execution["option_spread_slippage"]
                                        + candidates.option_leg_count * self.execution["option_fee_per_contract"])
        # A low-priced sale can cost more in commission than it brings in.
        candidates["exit_fee_buffer"] = candidates.option_leg_count * max(
            self.execution["option_fee_per_contract"], self.execution["expiry_fee_per_contract"])
        candidates = candidates.loc[candidates.signal_capital.gt(0)
                                    & candidates.signal_capital.le(self.settings["max_position_capital"])]
        options = pd.concat(pairs, ignore_index=True).merge(candidates, on="candidate_id", validate="many_to_one")
        if options.empty:
            return pd.DataFrame(), pd.DataFrame()
        stock_candidates = options[[*BENCHMARK_KEYS, "holding_sessions"]].drop_duplicates()
        if sample:
            options, stock_candidates = self._sample(options), self._sample(stock_candidates)
        path = self.outcome_root / f"{month}.parquet"
        completed = self.outcomes["months"].get(month)
        if completed is None or not path.is_file() or path.stat().st_size != completed["bytes"]:
            raise FileNotFoundError(f"Missing or incomplete Step 05 results in {self.outcome_root.name}/{month}.")
        outcome_filters = [*filters, ("holding_sessions", "in", options.holding_sessions.unique().tolist())]
        if sample:
            outcome_filters.append(("candidate_id", "in", options.candidate_id.unique().tolist()))
        labels = pd.read_parquet(path, columns=OUTCOME_COLS, filters=outcome_filters)
        options = options.merge(labels, on=LABEL_KEYS, how="left", validate="one_to_one", indicator=True)
        if not options["_merge"].eq("both").all():
            raise ValueError(f"Candidate/horizon pairs in {month} are missing execution labels.")
        options = options.drop(columns="_merge")
        for name in self.strategies:
            options[f"strategy_{name}"] = options.trade_type.eq(name).astype("int8")
        options["shares"] = 0
        options["pnl"] = np.where(options.entry_status.eq("filled"),
                                  options.net_pnl.fillna(-options.committed_capital), 0.)
        within_budget = options.committed_capital.le(self.settings["max_position_capital"] + 1e-9)
        options["target"] = options.pnl.where(within_budget, 0.) / options.signal_capital
        stocks = self.stock.labels(stock_candidates, self.settings["max_position_capital"])
        features = pd.read_parquet(self.source / "daily_features" / f"{month[:4]}.parquet",
                                   columns=[*BENCHMARK_KEYS, *self.groups["stock"], *self.groups["option"],
                                            *self.groups["analyst"]],
                                   filters=[("signal_date", "in", dates.tolist())])
        return tuple(frame.merge(features, on=BENCHMARK_KEYS, how="left", validate="many_to_one")
                     .merge(self.market_features, on="signal_date", how="left", validate="many_to_one")
                     if not frame.empty else frame for frame in (options, stocks))

    def _sample(self, frame):
        columns = ["signal_date", "holding_sessions", "security_id"]
        if "candidate_id" in frame:
            columns.append("candidate_id")
        return (frame.sort_values(columns).sample(frac=1, random_state=self.settings["seed"])
                .groupby(["signal_date", "holding_sessions"], sort=False)
                .head(self.settings["fit_sample_per_signal_horizon"]))


# Use CRSP total returns to carry stocks across splits and ordinary distributions.
class BenchmarkStockMarket:
    """Build long-stock labels with the same decision dates, time budgets, and quote checks."""

    def __init__(self, source, sessions, execution):
        self.sessions = sessions
        self.execution = execution
        fields = ["date", "security_id", "bid", "ask", "stock_price", "price_is_quote_average",
                  "volume", "stock_return"]
        rows = pd.read_parquet(source / "daily_stocks.parquet", columns=fields,
                               filters=[("date", ">=", sessions[0]), ("date", "<=", sessions[-1])])
        self.securities = pd.Index(sorted(rows.security_id.unique()))
        quotes = rows.set_index(["date", "security_id"])

        def matrix(field):
            return (quotes[field].unstack().reindex(index=sessions, columns=self.securities)
                    .to_numpy(dtype=float, na_value=np.nan))

        bid, ask, self.close = (matrix(field) for field in ("bid", "ask", "stock_price"))
        spread = ask - bid
        extra = spread * execution["stock_spread_slippage"]
        self.buy, self.sell = ask + extra, bid - extra
        valid = (np.isfinite(bid) & np.isfinite(ask) & (bid >= 0) & (spread >= 0)
                 & (ask > 0) & (self.close > 0) & np.isfinite(self.close)
                 & (matrix("price_is_quote_average") == 0))
        self.buy[~valid] = np.nan
        self.sell[~valid | (self.sell <= 0)] = np.nan
        if execution["stock_volume_share"] is None:
            self.capacity = np.full(self.close.shape, np.inf)
        else:
            self.capacity = np.floor(matrix("volume") * execution["stock_volume_share"])
        returns = matrix("stock_return")
        invalid = ~np.isfinite(returns) | (returns <= -1.)
        self.segment = np.cumsum(invalid, axis=0, dtype=np.int32)
        self.log_growth = np.cumsum(np.log1p(np.where(invalid, 0., returns)), axis=0)
        self.fee = execution["stock_fee_per_share"]

    def _liquidation(self, entered, marked, security, shares):
        """Return net proceeds and implied share counts after splits and distributions."""
        entry_close = self.close[entered, security]
        mark_close = self.close[marked, security]
        bid = self.sell[marked, security]
        continuous = self.segment[marked, security] == self.segment[entered, security]
        valid = (continuous & np.isfinite(entry_close) & (entry_close > 0)
                 & np.isfinite(mark_close) & (mark_close > 0) & np.isfinite(bid))
        growth = np.exp(self.log_growth[marked, security] - self.log_growth[entered, security])
        adjusted_value = growth * np.where(valid, entry_close, np.nan) * np.asarray(shares)
        proceeds = np.divide(adjusted_value * np.maximum(bid - self.fee, 0), mark_close,
                             out=np.full_like(adjusted_value, np.nan), where=valid)
        units = np.divide(adjusted_value, mark_close, out=np.full_like(adjusted_value, np.nan), where=valid)
        return proceeds, units

    def value(self, entered, marked, security, shares):
        proceeds, _ = self._liquidation(entered, marked, security, shares)
        return proceeds

    def labels(self, keys, budget):
        frame = keys.reset_index(drop=True).copy()
        security = self.securities.get_indexer(frame.security_id)
        if (security < 0).any():
            raise ValueError("An option candidate is missing its stock security history.")
        signal = self.sessions.get_indexer(frame.signal_date)
        next_day = signal + 1
        quoted = self.buy[signal, security] + self.fee
        shares = np.floor(np.divide(budget, quoted, out=np.zeros(len(frame)), where=quoted > 0)).astype("int64")
        usable = shares > 0
        if not usable.any():
            return pd.DataFrame()
        frame = frame.loc[usable].reset_index(drop=True)
        security, next_day, shares, quoted = (column[usable] for column in (security, next_day, shares, quoted))
        horizon = frame.holding_sessions.to_numpy(dtype=int)
        actual = shares * (self.buy[next_day, security] + self.fee)
        filled = np.isfinite(actual) & (shares <= self.capacity[next_day, security])
        exit_day = next_day + horizon
        last = exit_day + self.execution["exit_retry_sessions"]
        proceeds = np.full(len(frame), np.nan)
        closed = np.zeros(len(frame), dtype=bool)
        resolved_day = last.copy()
        for delay in range(self.execution["exit_retry_sessions"] + 1):
            day = exit_day + delay
            value, units = self._liquidation(next_day, day, security, shares)
            take = filled & ~closed & np.isfinite(value) & (units <= self.capacity[day, security])
            proceeds[take], resolved_day[take], closed[take] = value[take], day[take], True
        frame["candidate_id"] = "stock-" + frame.security_id.astype(str) + "-" + frame.signal_date.dt.strftime("%Y%m%d")
        frame["trade_type"], frame["shares"] = "long_stock", shares
        frame["signal_capital"] = shares * quoted
        frame["exit_fee_buffer"] = 0.  # The stock baseline floors liquidation proceeds at zero.
        frame["planned_entry_date"] = self.sessions[next_day]
        frame["entry_fill_date"] = frame.planned_entry_date.where(filled)
        frame["exit_date"] = pd.Series(self.sessions[resolved_day]).where(closed)
        frame["outcome_through_date"] = self.sessions[np.where(filled, resolved_day, next_day)]
        frame["committed_capital"] = np.where(filled, actual, np.nan)
        frame["entry_status"] = np.where(filled, "filled", "stock_quote_or_volume")
        frame["exit_status"] = np.select([closed, filled], ["filled", "unresolved"], default="entry_canceled")
        frame["pnl"] = np.where(filled, np.nan_to_num(proceeds, nan=0.) - actual, 0.)
        frame["target"] = frame.pnl.where(frame.committed_capital.le(budget + 1e-9), 0.) / frame.signal_capital
        return frame


# Fit the same target and use the same scoring formula across the learned methods.
def _feature_matrix(frame, fields):
    values = frame[fields].to_numpy(dtype=np.float32, na_value=np.nan, copy=True)
    values[~np.isfinite(values)] = np.nan
    return values


class BenchmarkNeural:
    """Fit a small tabular network with training-only preprocessing."""

    def __init__(self, settings):
        self.settings = settings

    def fit(self, matrix, target):
        torch.manual_seed(self.settings["seed"])
        self.scaler = make_pipeline(SimpleImputer(add_indicator=True, keep_empty_features=True), StandardScaler())
        x = torch.from_numpy(np.clip(self.scaler.fit_transform(matrix), -10., 10.))
        self.mean = float(target.mean())
        self.scale = max(float(target.std()), 1e-8)
        y = torch.as_tensor((target - self.mean) / self.scale, dtype=torch.float32)
        self.network = nn.Sequential(nn.Linear(x.shape[1], 64), nn.ReLU(), nn.Dropout(.10),
                                     nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))
        optimizer = torch.optim.AdamW(self.network.parameters(), lr=.001, weight_decay=.0001)
        loss = nn.MSELoss()
        self.network.train()
        for _ in range(self.settings["neural_epochs"]):
            for indices in torch.randperm(len(x)).split(1024):
                optimizer.zero_grad(set_to_none=True)
                loss(self.network(x[indices]).flatten(), y[indices]).backward()
                optimizer.step()
        self.network.eval()
        return self

    def predict(self, matrix):
        x = torch.from_numpy(np.clip(self.scaler.transform(matrix), -10., 10.))
        with torch.inference_mode():
            return self.network(x).flatten().numpy() * self.scale + self.mean


def _fit_benchmark_models(inputs, options, stocks):
    if options.empty or stocks.empty:
        raise ValueError("Insufficient option or stock training rows after enforcing timing and eligibility.")
    settings = inputs.settings
    pool = {
        "ridge": (options, inputs.analyst_fields, make_pipeline(
            SimpleImputer(add_indicator=True, keep_empty_features=True), StandardScaler(),
            Ridge(alpha=settings["ridge_alpha"]))),
        "gradient_boosting": (options, inputs.analyst_fields, HistGradientBoostingRegressor(
            max_iter=settings["boosting_iterations"], max_leaf_nodes=15,
            l2_regularization=1., early_stopping=False, random_state=settings["seed"])),
        "market_neural": (options, inputs.option_fields, BenchmarkNeural(settings)),
        "analyst_market_neural": (options, inputs.analyst_fields, BenchmarkNeural(settings)),
        "stock_ridge": (stocks, inputs.stock_fields, make_pipeline(
            SimpleImputer(add_indicator=True, keep_empty_features=True), StandardScaler(),
            Ridge(alpha=settings["ridge_alpha"]))),
    }
    with threadpool_limits(limits=settings["neural_threads"]):
        return {name: (model.fit(_feature_matrix(rows, fields), rows.target.to_numpy(dtype=np.float64)), fields)
                for name, (rows, fields, model) in pool.items()}


def _score_benchmark_month(inputs, models, options, stocks):
    keep = ["candidate_id", *BENCHMARK_KEYS, "holding_sessions", "trade_type", "shares", "signal_capital",
            "exit_fee_buffer", "entry_status", "exit_status", "planned_entry_date", "entry_fill_date", "exit_date",
            "outcome_through_date", "committed_capital", "pnl"]
    option_scores, stock_scores = (frame[keep].copy() if not frame.empty else pd.DataFrame()
                                   for frame in (options, stocks))
    if not options.empty:
        # Upgrades favor long calls and downgrades favor long puts. Agreement discounts mixed revisions.
        direction = options.trade_type.map({"long_call": 1., "long_put": -1.}).fillna(0.)
        revision = direction * options.revision_over_price
        agreement = (direction * (options.revision_up_share - options.revision_down_share)).clip(0., 1.)
        option_scores["analyst_revision"] = (revision.where(revision > 0) / options.holding_sessions)
        option_scores["analyst_agreement"] = (revision.where((revision > 0) & (agreement > 0)) * agreement
                                               / options.holding_sessions)
        option_scores["tightest_spread"] = -options.signal_spread
    with threadpool_limits(limits=inputs.settings["neural_threads"]):
        for name, (model, fields) in models.items():
            data, scores = (stocks, stock_scores) if name == "stock_ridge" else (options, option_scores)
            if not data.empty:
                # Compare expected P&L per signal-day capital dollar and planned trading session.
                scores[name] = model.predict(_feature_matrix(data, fields)) / data.holding_sessions
    return option_scores, stock_scores


# Accept orders at the next session and keep opening capital reserved until an observed exit.
class BenchmarkBook:
    """Replay one fully funded selection rule on the common exchange calendar."""

    def __init__(self, settings, capacity, order_limit):
        self.cash = float(settings["initial_cash"])
        self.position_limit = settings["max_position_capital"]
        self.capacity, self.order_limit = capacity, order_limit
        self.active, self.orders = {}, []
        self.trades, self.daily = [], []

    @property
    def available_cash(self):
        """Return cash available for new entries after reserving open positions' closing fees."""
        return self.cash - sum(position[3] for position in self.active.values())

    def advance(self, date):
        for trade in self.orders:
            if trade.planned_entry_date != date:
                raise ValueError("A queued trade does not match the next session in the replay.")
            status = trade.entry_status
            if status == "filled":
                if (trade.committed_capital > self.position_limit + 1e-9
                        or trade.committed_capital + trade.exit_fee_buffer > self.available_cash + 1e-9):
                    status = "capital_limit"
            filled = status == "filled"
            capital = float(trade.committed_capital) if filled else 0.
            pnl = float(trade.pnl) if filled else 0.
            through = trade.exit_date if pd.notna(trade.exit_date) else trade.outcome_through_date
            if filled:
                if (trade.issuer_id in self.active or capital <= 0 or not np.isfinite(capital + pnl)
                        or capital + pnl < -trade.exit_fee_buffer - 1e-9
                        or trade.entry_fill_date != date or pd.isna(through) or through < date):
                    raise ValueError(f"Invalid benchmark fill {trade.candidate_id} on {date.date()}: "
                                     f"issuer={trade.issuer_id}, entry={trade.entry_fill_date}, exit={through}, "
                                     f"debit={capital:.4f}, P&L={pnl:.4f}, fee buffer={trade.exit_fee_buffer:.4f}.")
                self.cash -= capital
                self.active[trade.issuer_id] = (through, capital, pnl, trade.exit_fee_buffer)
            self.trades.append({
                "candidate_id": trade.candidate_id, "signal_date": trade.signal_date, "security_id": trade.security_id,
                "issuer_id": trade.issuer_id, "trade_type": trade.trade_type, "shares": trade.shares,
                "holding_sessions": trade.holding_sessions, "entry_date": date, "end_date": through if filled else date,
                "entry_status": status, "exit_status": trade.exit_status if filled else "entry_canceled",
                "pnl": pnl, "capital": capital, "return_on_committed_capital": pnl / capital if filled else np.nan,
            })
        self.orders = []
        closed = [issuer for issuer, (through, _, _, _) in self.active.items() if through == date]
        for issuer in closed:
            _, capital, pnl, _ = self.active.pop(issuer)
            self.cash += capital + pnl
        reserved = sum(value[1] for value in self.active.values())
        self.daily.append((date, self.cash, reserved, self.cash + reserved, len(self.active)))

    def select(self, ranked):
        free_slots = min(self.capacity - len(self.active), self.order_limit)
        remaining = self.available_cash
        if not free_slots or remaining <= 0 or ranked.empty:
            return
        seen = set(self.active)
        feasible = ranked.loc[ranked.signal_capital.le(min(remaining, self.position_limit))]
        for trade in feasible.itertuples(index=False):
            required = trade.signal_capital + trade.exit_fee_buffer
            if trade.issuer_id not in seen and required <= remaining + 1e-9:
                self.orders.append(trade)
                remaining -= required
                seen.add(trade.issuer_id)
                if len(self.orders) == free_slots:
                    break


def _replay_benchmarks(inputs, models, period, horizons, thresholds, include_portfolio):
    """Feed all books the same dated scores and realize each order independently."""
    settings = inputs.settings
    decisions = inputs.eligible_dates(period, horizons)
    if not len(decisions):
        raise ValueError(f"No complete benchmark signal windows between {period[0].date()} and {period[1].date()}.")
    modes = [(str(horizon), horizon) for horizon in horizons]
    if len(horizons) > 1:
        modes.append(("variable", None))
    policies = {"one_position": (1, 1)}
    if include_portfolio:
        policies["portfolio"] = (settings["max_open_positions"], settings["max_orders_per_signal"])
    books = {(method, gate, mode, policy): BenchmarkBook(settings, *limits)
             for method, gates in thresholds.items() for gate in gates for mode, _ in modes
             for policy, limits in policies.items()}
    if include_portfolio:
        for policy, limits in policies.items():
            books[("cash", "always", "cash", policy)] = BenchmarkBook(settings, *limits)

    trading_sessions = inputs.sessions[(inputs.sessions >= period[0]) & (inputs.sessions <= period[1])]
    month_inputs = iter(inputs.months(period, horizons))
    decision_months = set(decisions.to_period("M"))
    coverage = []
    for month in trading_sessions.to_period("M").unique():
        daily_options, daily_stocks = {}, {}
        if month in decision_months:
            options, stocks = next(month_inputs)
            for asset, frame in (("option", options), ("stock", stocks)):
                if not frame.empty:
                    counts = frame.groupby(["signal_date", "holding_sessions"], as_index=False).size()
                    coverage.append(counts.assign(asset=asset))
            options, stocks = _score_benchmark_month(inputs, models, options, stocks)
            if not options.empty:
                daily_options = dict(tuple(options.groupby("signal_date", sort=False)))
            if not stocks.empty:
                daily_stocks = dict(tuple(stocks.groupby("signal_date", sort=False)))
        for day in trading_sessions[trading_sessions.to_period("M") == month]:
            for book in books.values():
                book.advance(day)
            for method, gates in thresholds.items():
                frame = (daily_stocks if method == "stock_ridge" else daily_options).get(day)
                if frame is None:
                    continue
                ranked = frame.loc[np.isfinite(frame[method])].sort_values(
                    [method, "candidate_id", "holding_sessions"], ascending=[False, True, True])
                for gate in gates:
                    eligible = ranked if gate == "always" else ranked.loc[ranked[method].gt(0)]
                    for mode, horizon in modes:
                        selected = eligible if horizon is None else eligible.loc[eligible.holding_sessions.eq(horizon)]
                        for policy in policies:
                            books[method, gate, mode, policy].select(selected)
    if any(book.active or book.orders for book in books.values()):
        raise ValueError("The benchmark ended with an unfinished order or position.")
    return books, decisions, coverage


def _training_rows(inputs):
    parts = [part for split in ("train", "validation")
             for part in inputs.months(inputs.periods[split], inputs.horizons, sample=True)]
    if not parts:
        raise ValueError("The configured training and validation periods contain no complete label windows.")
    return tuple(pd.concat([part[index] for part in parts], ignore_index=True) for index in (0, 1))


def _known_training_rows(inputs, rows, cutoff):
    days = inputs.sessions.searchsorted(rows.signal_date)
    last = inputs.sessions.searchsorted(cutoff, side="right") - 1
    eligible = days + 1 + rows.holding_sessions + inputs.retry <= last
    return rows.loc[eligible & rows.outcome_through_date.le(cutoff)]


def _validate_benchmarks(inputs, option_train, stock_train):
    """Choose each model's entry gate using expanding validation years and the primary hold."""
    start, end = inputs.periods["validation"]
    thresholds = {name: ["always"] for name in RULE_NAMES}
    thresholds.update({name: ["always", "positive"] for name in MODEL_NAMES})
    records = []
    for year in range(start.year, end.year + 1):
        low = max(start, pd.Timestamp(year, 1, 1))
        high = min(end, pd.Timestamp(year, 12, 31))
        cutoff = inputs.periods["train"][1] if year == start.year else low - pd.Timedelta(days=1)
        models = _fit_benchmark_models(inputs, _known_training_rows(inputs, option_train, cutoff),
                                      _known_training_rows(inputs, stock_train, cutoff))
        books, dates, _ = _replay_benchmarks(inputs, models, (low, high),
                                             [inputs.settings["primary_holding_sessions"]], thresholds,
                                             include_portfolio=False)
        records.extend({"year": year, "method": method, "gate": gate, "decisions": len(dates),
                        "pnl": book.cash - inputs.settings["initial_cash"]}
                       for (method, gate, _, _), book in books.items())
        logger.debug("Validated benchmark selectors in %s across %s decisions.", year, format(len(dates), ","))
    results = pd.DataFrame(records)
    performance = results.groupby(["method", "gate"], as_index=False).pnl.sum()
    # Prefer waiting for positive estimates on a tie.
    selected = (performance.sort_values(["pnl", "gate"], ascending=False)
                .drop_duplicates("method").set_index("method").gate.to_dict())
    selected["analyst_market_neural"] = selected["market_neural"]
    results["selected"] = results.apply(lambda row: row.gate == selected[row.method], axis=1)
    return {name: [selected[name]] for name in METHOD_NAMES}, results


# Mark open packages at an estimated liquidation value; carry the latest price if the quote is missing.
def _benchmark_legs(inputs, positions):
    options = positions.loc[positions.shares.eq(0)].copy()
    options["month"] = options.signal_date.dt.strftime("%Y%m")
    parts = []
    for month, orders in options.groupby("month", sort=False):
        ids = orders.candidate_id.unique().tolist()
        path = inputs.candidate_root / month / "legs.parquet"
        parts.append(pd.read_parquet(path, columns=["candidate_id", "contract_id", "multiplier", "signed_quantity",
                                                   "option_type", "strike", "expiry"],
                                     filters=[("candidate_id", "in", ids)]))
    if not parts:
        return pd.DataFrame()
    legs = pd.concat(parts, ignore_index=True)
    if (set(legs.candidate_id) != set(options.candidate_id) or not legs.signed_quantity.gt(0).all()):
        raise ValueError("A filled long option package is missing its candidate legs.")
    return legs


def _option_benchmark_values(inputs, active, legs, month):
    required = active.merge(legs, on="candidate_id", validate="many_to_many")
    paths = [inputs.source / "daily_option_panel" / month / name
             for name in inputs.normalized["option_months"].get(month, {}).get("files", {})
             if name.startswith("bucket_")]
    if not paths:
        raise FileNotFoundError(f"Missing normalized option marks in {month}.")
    quotes = pd.read_parquet(paths, columns=["date", "contract_id", "bid", "ask", "quote_valid", "multiplier",
                                               "option_type", "strike", "expiry"],
                             filters=[("contract_id", "in", required.contract_id.unique().tolist())])
    marked = required.merge(quotes, on=["date", "contract_id"], how="left", suffixes=("", "_observed"),
                            validate="many_to_one")
    valid = (marked.quote_valid.eq(True) & marked.multiplier.eq(marked.multiplier_observed)
             & marked.option_type.eq(marked.option_type_observed) & marked.strike.eq(marked.strike_observed)
             & marked.expiry.eq(marked.expiry_observed)
             & marked.ask.ge(marked.bid) & marked.bid.ge(0) & np.isfinite(marked.ask))
    bid = marked.bid - inputs.execution["option_spread_slippage"] * (marked.ask - marked.bid)
    marked["value"] = (marked.signed_quantity * (bid.clip(lower=0) * marked.multiplier
                       - inputs.execution["option_fee_per_contract"])).where(valid)
    values = marked.groupby(["position_id", "date"]).value.agg(["sum", "count", "size"])
    return values["sum"].clip(lower=0).where(values["count"].eq(values["size"])).rename("mark")


def _mark_benchmark_equity(inputs, trades, equity):
    equity["equity"] = equity.realized_equity
    equity["stale_marks"] = 0
    if trades.empty or not trades.capital.gt(0).any():
        return equity
    filled = trades.loc[trades.capital.gt(0)].copy()
    keys = [*LABEL_KEYS, "shares"]
    positions = filled.drop_duplicates(keys).reset_index(drop=True).rename_axis("position_id").reset_index()
    filled = filled.merge(positions[[*keys, "position_id"]], on=keys, validate="many_to_one")
    legs = _benchmark_legs(inputs, positions)
    prior_value = positions.set_index("position_id").capital.copy()
    sessions = inputs.sessions
    equity = equity.set_index(["book_id", "date"])
    for month in equity.index.get_level_values("date").to_period("M").unique().sort_values():
        month_dates = sessions[sessions.to_period("M") == month]
        open_rows = positions.loc[positions.entry_date.le(month_dates[-1]) & positions.end_date.gt(month_dates[0])]
        if open_rows.empty:
            continue
        start = sessions.searchsorted(open_rows.entry_date.clip(lower=month_dates[0]))
        end = sessions.searchsorted(open_rows.end_date.clip(upper=month_dates[-1]), side="left")
        end += open_rows.end_date.gt(month_dates[-1]).to_numpy()
        lengths = end - start
        if lengths.sum() == 0:
            continue
        offsets = np.arange(lengths.sum()) - np.repeat(np.cumsum(lengths) - lengths, lengths)
        repeated = open_rows.iloc[np.repeat(np.arange(len(open_rows)), lengths)].copy()
        repeated["date"] = sessions.take(np.repeat(start, lengths) + offsets)
        marks = []
        options = repeated.loc[repeated.shares.eq(0), ["position_id", "date", "candidate_id"]]
        if not options.empty:
            marks.append(_option_benchmark_values(inputs, options, legs, month.strftime("%Y%m")))
        stocks = repeated.loc[repeated.shares.gt(0)].copy()
        if not stocks.empty:
            stocks["mark"] = inputs.stock.value(sessions.get_indexer(stocks.entry_date),
                                                sessions.get_indexer(stocks.date),
                                                inputs.stock.securities.get_indexer(stocks.security_id), stocks.shares)
            marks.append(stocks.set_index(["position_id", "date"]).mark)
        repeated = repeated.merge(pd.concat(marks).reset_index(), on=["position_id", "date"], validate="one_to_one")
        repeated = repeated.sort_values(["position_id", "date"])
        repeated["stale_marks"] = repeated.mark.isna().astype(int)
        repeated["mark"] = (repeated.groupby("position_id").mark.ffill()
                            .fillna(repeated.position_id.map(prior_value)))
        last = repeated.groupby("position_id").mark.last()
        prior_value.loc[last.index] = last
        repeated["adjustment"] = repeated.mark - repeated.capital
        daily = (repeated[["position_id", "date", "adjustment", "stale_marks"]]
                 .merge(filled[["position_id", "book_id"]], on="position_id", validate="many_to_many")
                 .groupby(["book_id", "date"])[["adjustment", "stale_marks"]].sum())
        equity.loc[daily.index, "equity"] += daily.adjustment
        equity.loc[daily.index, "stale_marks"] = daily.stale_marks
    return equity.reset_index()


# Summarize both trade replays and use paired weekly differences to measure added value.
def _benchmark_tables(inputs, split, books, decisions):
    trade_parts, equity_parts = [], []
    for book_id, ((method, gate, horizon, policy), book) in enumerate(books.items()):
        scope = {"book_id": book_id, "split": split, "method": method, "gate": gate,
                 "horizon": horizon, "policy": policy}
        if book.trades:
            trade_parts.append(pd.DataFrame(book.trades).assign(**scope))
        equity = pd.DataFrame(book.daily, columns=["date", "cash", "capital_reserved", "realized_equity",
                                                  "open_positions"])
        equity_parts.append(equity.assign(**scope))
    trades = pd.concat(trade_parts, ignore_index=True) if trade_parts else pd.DataFrame()
    equity = _mark_benchmark_equity(inputs, trades, pd.concat(equity_parts, ignore_index=True))
    initial = inputs.settings["initial_cash"]
    summary, annual = [], []
    for book_id, days in equity.groupby("book_id", sort=False):
        book_trades = trades.loc[trades.book_id.eq(book_id)] if not trades.empty else pd.DataFrame()
        fills = book_trades.loc[book_trades.capital.gt(0)] if not book_trades.empty else pd.DataFrame()
        peak = days.equity.cummax().clip(lower=initial)
        pnl = days.equity.iloc[-1] - initial
        weeks = days.date.dt.to_period("W-FRI").nunique()
        deployed = float(fills.capital.sum()) if len(fills) else 0.
        scope = days.iloc[0][["split", "method", "gate", "horizon", "policy"]].to_dict()
        summary.append({
            **scope, "scheduled_decisions": len(decisions), "orders": len(book_trades), "fills": len(fills),
            "unresolved": int(fills.exit_status.eq("unresolved").sum()) if len(fills) else 0,
            "wins": int(fills.pnl.gt(0).sum()) if len(fills) else 0,
            "capital_deployed": deployed, "return_on_capital_deployed": pnl / deployed if deployed else np.nan,
            "mean_filled_trade_return": fills.return_on_committed_capital.mean() if len(fills) else np.nan,
            "net_pnl": pnl, "net_pnl_per_decision": pnl / len(decisions), "net_pnl_per_week": pnl / weeks,
            "return": pnl / initial, "max_drawdown": (days.equity / peak - 1.).min(),
            "average_capital_reserved": days.capital_reserved.mean(),
            "position_days_with_stale_marks": int(days.stale_marks.sum()),
        })
        opening = initial
        for year, year_days in days.groupby(days.date.dt.year):
            ending = year_days.equity.iloc[-1]
            annual.append({**scope, "year": year, "start_equity": opening, "end_equity": ending,
                           "net_pnl": ending - opening, "return": ending / opening - 1.})
            opening = ending
    return trades, equity, pd.DataFrame(summary), pd.DataFrame(annual)


def _paired_benchmark_effects(inputs, equity):
    initial = inputs.settings["initial_cash"]
    marked = (equity.assign(week=equity.date.dt.to_period("W-FRI"))
              .groupby(["method", "horizon", "policy", "week"], sort=True).equity.last())
    records = []
    block = max(4, int(np.ceil((max(inputs.horizons) + inputs.retry + 1) / 5)))
    rng = np.random.default_rng(inputs.settings["seed"])
    for (horizon, policy), rows in marked.groupby(level=["horizon", "policy"]):
        weekly = rows.unstack("method").droplevel(["horizon", "policy"]).sort_index()
        if "tightest_spread" not in weekly:
            continue
        changes = weekly.diff()
        changes.iloc[0] = weekly.iloc[0] - initial
        count = len(changes)
        block_length = min(block, count)
        starts = rng.integers(0, count, size=(inputs.settings["bootstrap_replicates"],
                                            int(np.ceil(count / block_length)), 1))
        indices = ((starts + np.arange(block_length)) % count).reshape(len(starts), -1)[:, :count]
        for method in sorted(set(changes) - {"tightest_spread"}):
            references = ["tightest_spread"]
            if method == "analyst_market_neural":
                references.append("market_neural")
            for reference in references:
                difference = (changes[method] - changes[reference]).to_numpy()
                lo, hi = (np.quantile(difference[indices].mean(axis=1), [.025, .975])
                          if count >= 2 * block else (np.nan, np.nan))
                records.append({"split": equity.split.iloc[0], "horizon": horizon, "policy": policy,
                                "method": method, "reference": reference, "weeks": count,
                                "block_weeks": block_length, "incremental_net_pnl_per_week": difference.mean(),
                                "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(records)


def run_benchmarks(project_root, data, normalization, candidates, execution, settings):
    """Fit Step 06 on chronological windows and save validation and held-out reports."""
    root = Path(project_root).resolve()
    inputs = BenchmarkInputs(root, data, normalization, candidates, execution, settings)
    torch.set_num_threads(settings["neural_threads"])
    logger.info("Fitting and validating the benchmark selectors.")
    option_train, stock_train = _training_rows(inputs)
    thresholds, validation = _validate_benchmarks(inputs, option_train, stock_train)
    cutoff = inputs.periods["validation"][1]
    models = _fit_benchmark_models(inputs, _known_training_rows(inputs, option_train, cutoff),
                                  _known_training_rows(inputs, stock_train, cutoff))
    del option_train, stock_train

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output = root / "outputs" / "shared" / "benchmarks" / data["run_id"] / settings["dataset_name"]
    output = output / f"{stamp}_{uuid4().hex[:8]}"
    output.mkdir(parents=True, exist_ok=False)
    validation.to_csv(output / "validation.csv", index=False)
    for split in ("historical_test", "final_test"):
        if split not in inputs.periods:
            continue
        logger.info("Replaying the benchmark selectors for %s.", split)
        books, dates, coverage = _replay_benchmarks(inputs, models, inputs.periods[split], inputs.horizons,
                                                    thresholds, include_portfolio=True)
        trades, equity, summary, annual = _benchmark_tables(inputs, split, books, dates)
        results = output / split
        results.mkdir()
        trades.to_parquet(results / "trades.parquet", index=False)
        equity.to_parquet(results / "daily_equity.parquet", index=False)
        (pd.concat(coverage, ignore_index=True) if coverage else pd.DataFrame()).to_parquet(
            results / "candidate_coverage.parquet", index=False)
        summary.to_csv(results / "summary.csv", index=False)
        annual.to_csv(results / "annual_returns.csv", index=False)
        _paired_benchmark_effects(inputs, equity).to_csv(results / "paired_effects.csv", index=False)
    manifest = {
        "schema_version": 1, "settings": settings, "execution": inputs.execution, "inputs_sha256": inputs.provenance,
        "periods": {name: [date.date().isoformat() for date in period] for name, period in inputs.periods.items()},
        "holding_sessions": inputs.horizons, "selected_entry_gates": thresholds,
    }
    path = output / "benchmark.json"
    write_json(path, manifest)
    return path
