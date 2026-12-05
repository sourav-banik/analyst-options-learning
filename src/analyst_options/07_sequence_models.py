"""Fit sequence rankings and replay capital, option-risk, and stock-overlay policies."""

from copy import deepcopy
from datetime import datetime, timezone
from hashlib import sha256
import json
from logging import getLogger
from pathlib import Path
import re
from runpy import run_path
from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
from torch.nn import functional as F


logger = getLogger("analyst_options.sequence")
write_json = run_path(str(Path(__file__).with_name("_artifacts.py")))["write_json"]


SEQUENCE_KEYS = ["signal_date", "security_id", "issuer_id"]
SCENARIO_KEYS = ["trade_type", "holding_sessions"]
SEQUENCE_ORDER_FIELDS = [
    "candidate_id", *SEQUENCE_KEYS, *SCENARIO_KEYS, "signal_capital", "exit_fee_buffer",
    "planned_entry_date", "entry_fill_date", "exit_date", "outcome_through_date", "entry_status",
    "exit_status", "committed_capital", "pnl",
]
SEQUENCE_MARKET = ("return_1d", "realized_volatility", "stock_volume_ratio_20d", "atm_iv", "skew_iv",
                   "term_structure_iv", "atm_iv_change_1d", "put_volume_share")
SEQUENCE_ANALYST = ("revision_over_price", "matched_analyst_revision_7d_over_price", "revision_up_share",
                    "revision_down_share", "analyst_updating_share_7d", "days_since_latest_update",
                    "analyst_count", "dispersion_over_price")
POLICY_KEYS = ["candidate_id", "holding_sessions"]
ACCOUNT_KEYS = ["method", "horizon", "policy"]
MARK_FIELDS = [*POLICY_KEYS, "date", "marked_pnl", "stale_quote", "at_entry_cost", "volume_blocked"]
RETRY_REASONS = {"volume_limit", "invalid_quote", "missing_quote", "retry_window_exhausted"}

RANKING_ARMS = {
    "planned": ("value", "planned", False),
    "capital_time": ("value", "capital_time", False),
    "guarded": ("value", "capital_time", True),
    "rank_only": ("rank", "capital_time", False),
    "ranked": ("rank", "capital_time", True),
}
RANKING_FEATURE_GROUPS = ("market", "ibes")
RANKING_ARCHITECTURES = ("tcn", "snapshot")
BOUNDED_STRATEGIES = {
    "long_call", "long_put", "long_straddle", "long_strangle", "cash_secured_put",
    "bull_call_spread", "bear_call_spread", "bull_put_spread", "bear_put_spread",
    "long_call_butterfly", "short_call_butterfly", "long_put_butterfly", "short_put_butterfly",
    "long_iron_condor", "short_iron_condor",
}
# The first five target columns are the Step 07 execution targets.
DURATION, PLANNED, SIGNAL, SIGNAL_CAPITAL = range(5, 9)


# Match candidate packages to saved fills. Price the signal with the same collateral model as Step 05.
class SequenceInputs:
    """Read one signal month at a time and sample each strategy and horizon reproducibly."""

    def __init__(self, root, data, normalization, candidates, execution, benchmark, settings, execution_tools):
        self.settings, self.benchmark = settings, benchmark
        self.execution_tools = execution_tools
        for name in (data["run_id"], normalization.get("dataset_name", "daily"), candidates["dataset_name"],
                     execution["dataset_name"], settings["dataset_name"]):
            if not isinstance(name, str) or not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", name):
                raise ValueError("Use lowercase run and dataset names with letters, digits, underscores, or hyphens.")
        for name in ("lookback_sessions", "train_per_strategy_horizon_month", "epochs", "patience",
                     "batch_size", "temporal_channels"):
            if type(settings[name]) is not int or settings[name] < 1:
                raise ValueError(f"sequence.{name} must be a positive integer.")
        limit = settings["evaluation_per_strategy_horizon_day"]
        if limit is not None and (type(limit) is not int or limit < 1):
            raise ValueError("The evaluation sample limit must be positive or null to score all candidates.")
        self.position_limit = settings["max_position_capital"]
        if not 0 < self.position_limit <= benchmark["initial_cash"] < np.inf:
            raise ValueError("The Step 07 position cap must be positive and within the initial cash balance.")
        if benchmark["signal_frequency"] not in {"daily", "weekly"}:
            raise ValueError("Use daily or weekly benchmark signals.")
        for name in ("max_open_positions", "max_orders_per_signal", "neural_threads", "bootstrap_replicates"):
            if type(benchmark[name]) is not int or benchmark[name] < 1:
                raise ValueError(f"benchmark.{name} must be a positive integer.")
        self.source = root / "data" / "processed" / data["run_id"] / normalization.get("dataset_name", "daily")
        self.candidate_root = self.source / candidates["dataset_name"]
        self.outcome_root = self.candidate_root / execution["dataset_name"]
        paths = {"normalization": self.source / "normalization.json",
                 "candidates": self.candidate_root / "candidates.json",
                 "outcomes": self.outcome_root / "outcomes.json"}
        if not paths["outcomes"].is_file():
            raise FileNotFoundError("Complete Step 05 with 'app.py outcomes' before running Step 07.")
        raw = {name: path.read_bytes() for name, path in paths.items()}
        self.provenance = {name: sha256(content).hexdigest() for name, content in raw.items()}
        self.normalized, self.candidates, self.outcomes = (json.loads(raw[key]) for key in paths)
        if (self.normalized["run_id"] != data["run_id"]
                or self.candidates["input_sha256"] != self.provenance["normalization"]
                or self.outcomes["normalization_sha256"] != self.provenance["normalization"]
                or self.outcomes["candidate_sha256"] != self.provenance["candidates"]):
            raise ValueError("Steps 03, 04, and 05 must come from the same completed dataset.")
        self.execution = self.outcomes["settings"]
        self.retry = self.execution["exit_retry_sessions"]
        self.strategies = self._scope(settings["strategies"], self.candidates["strategies"], "strategies")
        if self.execution["strategies"] != "all" and not set(self.strategies) <= set(self.execution["strategies"]):
            raise ValueError("Run Step 05 for every requested Step 07 strategy.")
        self.horizons = self._scope(settings["holding_sessions"], self.candidates["holding_sessions"], "holding_sessions")
        if not set(self.horizons) <= set(self.outcomes["holding_sessions"]):
            raise ValueError("Run Step 05 for every requested Step 07 holding period.")
        self.sessions = pd.DatetimeIndex(pd.read_parquet(self.source / "signal_calendar.parquet",
                                                        columns=["signal_date"]).signal_date)
        if not self.sessions.is_monotonic_increasing or not self.sessions.is_unique:
            raise ValueError("The normalized trading calendar must be unique and ordered.")
        self.periods = self._periods()
        self.decisions = self.sessions
        if benchmark["signal_frequency"] == "weekly":
            dates = pd.Series(self.sessions)
            self.decisions = pd.DatetimeIndex(dates.groupby(dates.dt.to_period("W-FRI")).max())
        self.groups = self.normalized["pilot_predictors"]
        self.package_fields = [*self.groups["candidate"], "net_delta", "net_gamma", "net_vega", "net_theta",
                               "stock_shares", "leg_count"]
        self.snapshot = [*self.groups["stock"], *self.groups["option"], *self.groups["market"],
                         *self.package_fields, "holding_sessions", "signal_capital"]
        self.analyst = self.groups["analyst"]
        self.features = [*self.snapshot, *self.analyst]
        self.market = pd.read_parquet(self.source / "market_features.parquet",
                                      columns=["signal_date", *self.groups["market"]])

    @staticmethod
    def _scope(requested, available, label):
        if requested == "all":
            return sorted(available)
        if (not isinstance(requested, list) or not requested or len(set(requested)) != len(requested)
                or not set(requested) <= set(available)):
            raise ValueError(f"sequence.{label} must be 'all' or a distinct subset of the Step 04 manifest.")
        return sorted(requested)

    def _periods(self):
        periods = {}
        coverage = pd.DatetimeIndex(self.normalized["sample_period"])
        for name in ("train", "validation", "historical_test", "final_test"):
            requested = self.benchmark[f"{name}_period"]
            if requested is None and name == "final_test":
                continue
            dates = pd.DatetimeIndex(requested)
            if (len(dates) != 2 or dates.isna().any() or dates[0] > dates[1]
                    or dates[0] < coverage[0] or dates[1] > coverage[1]
                    or (periods and dates[0] <= list(periods.values())[-1][1])):
                raise ValueError("Use ordered, disjoint benchmark periods within normalized data coverage.")
            periods[name] = tuple(dates)
        return periods

    def eligible_dates(self, period):
        cutoff = self.sessions.searchsorted(period[1], side="right") - 1 - max(self.horizons) - self.retry - 1
        if cutoff < 0:
            return self.decisions[:0]
        return self.decisions[(self.decisions >= period[0]) & (self.decisions <= self.sessions[cutoff])]

    def months(self, period, fitting=False, candidate_filter=None):
        dates = self.eligible_dates(period)
        for month in dates.to_period("M").unique():
            yield self._month(month.strftime("%Y%m"), dates[dates.to_period("M") == month], period[1], fitting,
                              candidate_filter)

    def _signal_budgets(self, directory, candidates, filters, features):
        tools = self.execution_tools
        leg_path = directory / "legs.parquet"
        leg_columns = [
            "candidate_id", "leg_number", "contract_id", "signed_quantity", "multiplier", "strike",
            "expiry", "option_type", "instrument_type", "bid", "ask",
        ]
        legs = pd.read_parquet(leg_path, columns=leg_columns, filters=filters)
        legs = legs.loc[legs.candidate_id.isin(candidates.candidate_id)]
        try:
            grid = tools["_execution_legs"](candidates, legs)
        except tools["PackageLegCountError"]:
            # A date-filtered read can miss stored legs. Try the whole month for a count mismatch
            # and let unrelated integrity errors surface without another read.
            legs = pd.read_parquet(leg_path, columns=leg_columns)
            legs = legs.loc[legs.candidate_id.isin(candidates.candidate_id)]
            try:
                grid = tools["_execution_legs"](candidates, legs)
            except tools["PackageLegCountError"] as error:
                counts = legs.loc[legs.signed_quantity.fillna(0).ne(0), "candidate_id"].value_counts()
                actual = candidates.candidate_id.map(counts).fillna(0).astype(int)
                examples = candidates.loc[actual.ne(candidates.leg_count), ["candidate_id", "leg_count"]].head(5)
                examples = examples.rename(columns={"leg_count": "expected_legs"}).assign(actual_legs=actual)
                raise ValueError(
                    f"Cannot assemble Step 04 packages in {directory.name} from {leg_path}: {error} "
                    f"Leg-count mismatches: {examples.to_dict('records')}."
                ) from error
            logger.debug("Recovered complete candidate packages from the %s legs file.", directory.name)
        row = legs.candidate_id.map(pd.Series(np.arange(len(candidates)), index=candidates.candidate_id)).to_numpy(int)
        col = legs.leg_number.to_numpy(dtype=int) - 1
        quotes = {}
        for side in ("bid", "ask"):
            quotes[side] = np.full(grid["signed_quantity"].shape, np.nan)
            quotes[side][row, col] = legs[side].to_numpy(dtype=float, na_value=np.nan)
        quotes["valid"] = np.isfinite(quotes["bid"]) & np.isfinite(quotes["ask"])
        quotes["found"] = quotes["matched"] = quotes["valid"]
        # Participation is checked on the actual entry date in the saved labels.
        costs = {**self.execution, "option_volume_share": None, "stock_volume_share": None}
        entry = tools["price_execution_packages"](grid, quotes, np.arange(len(candidates)), costs)
        spot = candidates[SEQUENCE_KEYS].merge(features[[*SEQUENCE_KEYS, "stock_price", "price_is_quote_average"]],
                                                on=SEQUENCE_KEYS, how="left", validate="many_to_one")
        close = spot.stock_price.where(spot.price_is_quote_average.eq(False)).to_numpy(dtype=float, na_value=np.nan)
        required, _ = tools["_opening_capital"](candidates, grid, entry, close, costs)
        quantity = np.abs(grid["signed_quantity"])
        option_fee = max(costs["option_fee_per_contract"], costs["expiry_fee_per_contract"])
        candidates["exit_fee_buffer"] = (quantity * np.where(grid["instrument_type"] == "stock",
                                                               costs["stock_fee_per_share"], option_fee)).sum(axis=1)
        candidates["signal_capital"] = required
        valid = ((entry["status"] == "filled") & np.isfinite(required) & (required > 0)
                 & (required <= self.position_limit))
        return candidates.loc[valid]

    def _month(self, month, dates, cutoff, fitting, candidate_filter=None):
        directory = self.candidate_root / month
        if month not in self.candidates["months"] or month not in self.outcomes["months"]:
            raise FileNotFoundError(f"Missing completed Step 04 or Step 05 partition for {month}.")
        predicate = [("signal_date", "in", dates.tolist())]
        filters = [*predicate, ("trade_type", "in", self.strategies)]
        features = pd.read_parquet(self.source / "daily_features" / f"{month[:4]}.parquet",
            columns=[*SEQUENCE_KEYS, *self.groups["stock"], *self.groups["option"], *self.analyst,
                     "price_is_quote_average"], filters=predicate)
        candidates = pd.read_parquet(directory / "candidates.parquet",
            columns=["candidate_id", *SEQUENCE_KEYS, "trade_type", "expiry", "cash_collateral", *self.package_fields],
            filters=filters)
        if candidates.empty:
            return pd.DataFrame(), pd.DataFrame()
        candidates = self._signal_budgets(directory, candidates, predicate, features)
        if candidate_filter is not None and not candidates.empty:
            candidates = candidate_filter(month, candidates, cutoff)
        if candidates.empty:
            return pd.DataFrame(), pd.DataFrame()
        candidates = (candidates.sort_values("candidate_id")
                      .sample(frac=1, random_state=self.benchmark["seed"]).reset_index(drop=True))
        choices = pd.read_parquet(directory / "choices.parquet",
            columns=["candidate_id", "first_preferred_horizon", "last_preferred_horizon"], filters=filters)
        positions = candidates.set_index("candidate_id").index.get_indexer(choices.candidate_id)
        pairs, coverage = [], []
        grouping = ["trade_type"] if fitting else ["signal_date", "trade_type"]
        limit = (self.settings["train_per_strategy_horizon_month"] if fitting else
                 self.settings["evaluation_per_strategy_horizon_day"])
        for horizon in self.horizons:
            matches = (positions >= 0) & choices.first_preferred_horizon.le(horizon) & choices.last_preferred_horizon.ge(horizon)
            rows = candidates.iloc[np.unique(positions[matches])][["candidate_id", *grouping]]
            if rows.empty:
                continue
            sample = rows.groupby(grouping, sort=False).head(limit) if limit is not None else rows
            pairs.append(sample[["candidate_id"]].assign(holding_sessions=horizon))
            if not fitting:
                counts = rows.groupby(grouping).size().rename("eligible").to_frame()
                counts["scored"] = sample.groupby(grouping).size()
                coverage.append(counts.reset_index().assign(holding_sessions=horizon))
        if not pairs:
            return pd.DataFrame(), pd.DataFrame()
        pairs = pd.concat(pairs, ignore_index=True)
        outcome_path = self.outcome_root / f"{month}.parquet"
        if outcome_path.stat().st_size != self.outcomes["months"][month]["bytes"]:
            raise ValueError(f"Step 05 outcome partition {month} does not match its completed checkpoint.")
        labels = pd.read_parquet(outcome_path, columns=[
            "candidate_id", "holding_sessions", "planned_entry_date", "entry_fill_date", "exit_date",
            "outcome_through_date", "entry_status", "exit_status", "committed_capital", "net_pnl"],
            filters=[*filters, ("holding_sessions", "in", pairs.holding_sessions.unique().tolist()),
                     ("candidate_id", "in", pairs.candidate_id.unique().tolist())])
        rows = pairs.merge(labels, on=["candidate_id", "holding_sessions"], how="left",
                           validate="one_to_one", indicator=True)
        if not rows["_merge"].eq("both").all() or not rows.outcome_through_date.le(cutoff).all():
            raise ValueError(f"Selected outcomes are missing or cross the decision split in {month}.")
        rows = (rows.drop(columns="_merge").merge(candidates, on="candidate_id", validate="many_to_one")
                .merge(features, on=SEQUENCE_KEYS, how="left", validate="many_to_one")
                .merge(self.market, on="signal_date", how="left", validate="many_to_one"))
        filled = rows.entry_status.eq("filled")
        rows["pnl"] = rows.net_pnl.fillna(-rows.committed_capital).where(filled, 0.)
        affordable = filled & rows.committed_capital.le(self.position_limit + 1e-9)
        rows["target"] = rows.pnl.where(affordable, 0.) / rows.signal_capital
        return rows, pd.concat(coverage, ignore_index=True) if coverage else pd.DataFrame()


# Cache each stock-day once and form windows that end at the signal session.
class SequenceHistory:
    """Store normalized point-in-time histories with an explicit observation mask."""

    def __init__(self, inputs):
        self.sessions = inputs.sessions
        self.lookback = inputs.settings["lookback_sessions"]
        ids = ["security_id", "issuer_id"]
        membership = pd.read_parquet(inputs.source / "universe_membership.parquet", columns=ids)
        self.members = pd.MultiIndex.from_frame(membership.drop_duplicates().sort_values(ids))
        self.fields = [*SEQUENCE_MARKET, *SEQUENCE_ANALYST]
        self.values = np.full((len(self.sessions), len(self.members), len(self.fields)), np.nan, dtype=np.float32)
        start = max(0, self.sessions.searchsorted(inputs.periods["train"][0]) - self.lookback + 1)
        stop = self.sessions.searchsorted(max(period[1] for period in inputs.periods.values()), side="right")
        dates = self.sessions[start:stop]
        for year in dates.year.unique():
            year_dates = dates[dates.year == year]
            frame = pd.read_parquet(inputs.source / "daily_features" / f"{year}.parquet",
                                    columns=[*SEQUENCE_KEYS, *self.fields],
                                    filters=[("signal_date", ">=", year_dates[0]), ("signal_date", "<=", year_dates[-1])])
            day, member = self.indices(frame)
            if frame.duplicated(SEQUENCE_KEYS).any():
                raise ValueError(f"Duplicate history observations in {year}.")
            values = frame[self.fields].to_numpy(dtype=np.float32, na_value=np.nan, copy=True)
            values[~np.isfinite(values)] = np.nan
            self.values[day, member] = values
        low = self.sessions.searchsorted(inputs.periods["train"][0])
        high = self.sessions.searchsorted(inputs.periods["train"][1], side="right")
        training = self.values[low:high].reshape(-1, len(self.fields))
        total, squares, size = (np.zeros(len(self.fields)) for _ in range(3))
        for begin in range(0, len(training), 65536):
            block = training[begin:begin + 65536].astype(np.float64)
            size += np.isfinite(block).sum(axis=0)
            total += np.nansum(block, axis=0)
            squares += np.nansum(block ** 2, axis=0)
        divisor = np.maximum(size, 1.)
        self.mean = (total / divisor).astype(np.float32)
        variance = np.maximum(squares / divisor - (total / divisor) ** 2, 0.)
        self.scale = np.where(variance > 1e-12, np.sqrt(variance), 1.).astype(np.float32)

    def indices(self, rows):
        days = self.sessions.get_indexer(rows.signal_date)
        members = self.members.get_indexer(pd.MultiIndex.from_frame(rows[["security_id", "issuer_id"]]))
        if (days < 0).any() or (members < 0).any():
            raise ValueError("A sequence row is outside the normalized calendar or dated universe.")
        return days, members

    def keys(self, rows):
        days, members = self.indices(rows)
        return days * len(self.members) + members

    def windows(self, keys, analyst):
        dates, members = np.divmod(keys, len(self.members))
        time = dates[:, None] + np.arange(1 - self.lookback, 1)
        features = len(self.fields) if analyst else len(SEQUENCE_MARKET)
        window = self.values[np.maximum(time, 0), members[:, None], :features]
        known = np.isfinite(window) & (time[:, :, None] >= 0)
        scaled = (window - self.mean[:features]) / self.scale[:features]
        values = np.where(known, scaled.clip(-10., 10.), 0.)
        return np.concatenate((values, known.astype(np.float32)), axis=2)


def _sequence_matrix(inputs, rows):
    values = rows[inputs.features].to_numpy(dtype=np.float32, na_value=np.nan, copy=True)
    values[~np.isfinite(values)] = np.nan
    category = pd.Index(inputs.strategies).get_indexer(rows.trade_type)
    if (category < 0).any():
        raise ValueError("A model row contains a strategy outside the configured scenario set.")
    return np.concatenate((values, np.eye(len(inputs.strategies), dtype=np.float32)[category]), axis=1)


# Compare the same prediction head with a snapshot or a causal sequence encoder.
class TemporalEncoder(nn.Module):
    def __init__(self, features, channels, lookback):
        super().__init__()
        self.projection = nn.Conv1d(features, channels, 1)
        layers = int(np.ceil(np.log2((lookback + 1) / 2)))
        self.blocks = nn.ModuleList(nn.Conv1d(channels, channels, 3, dilation=2 ** level)
                                    for level in range(layers))

    def forward(self, history):
        x = self.projection(history.transpose(1, 2)).relu()
        for block in self.blocks:
            x = (x + block(F.pad(x, (2 * block.dilation[0], 0)))).relu()
        return x[:, :, -1]


class SequenceRegressor:
    """Fit the shared after-cost ranking objective with a snapshot or a TCN."""

    def __init__(self, inputs, history, kind, analyst, device, objective):
        self.inputs, self.history = inputs, history
        self.kind, self.analyst, self.device = kind, analyst, device
        self.objective = objective
        self.outputs = objective.outputs
        self.batch_size = inputs.settings["batch_size"]
        snapshot_count = len(inputs.snapshot)
        analyst_count = len(inputs.analyst) if analyst else 0
        self.fields = [*range(snapshot_count + analyst_count),
                       *range(len(inputs.features), len(inputs.features) + len(inputs.strategies))]
        self.preprocess = make_pipeline(SimpleImputer(add_indicator=True, keep_empty_features=True),
                                        StandardScaler())

    def _transform(self, matrix):
        return self.preprocess.transform(matrix[:, self.fields]).astype(np.float32, copy=False).clip(-10., 10.)

    def _history_features(self, keys):
        tensor = torch.as_tensor(self.history.windows(keys, self.analyst), device=self.device)
        return self.encoder(tensor)

    def _predictions(self, matrix, keys):
        predictions = np.empty((len(matrix), self.outputs), dtype=np.float32)
        with torch.inference_mode():
            order = np.arange(len(matrix))
            if self.kind == "tcn":
                unique, history_row = np.unique(keys, return_inverse=True)
                contexts = np.concatenate([self._history_features(unique[begin:begin + self.batch_size]).cpu().numpy()
                                           for begin in range(0, len(unique), self.batch_size)])
            for begin in range(0, len(order), self.batch_size):
                rows = order[begin:begin + self.batch_size]
                x = torch.as_tensor(matrix[rows], device=self.device)
                if self.kind == "tcn":
                    x = torch.cat((x, torch.as_tensor(contexts[history_row[rows]], device=self.device)), dim=1)
                predictions[rows] = self.head(x).cpu().numpy()
        return predictions

    def fit(self, training, validation, *, batches, training_probe=None):
        matrix, keys, target = training
        val_matrix, val_keys, val_target = validation
        settings = self.inputs.settings
        torch.manual_seed(self.inputs.benchmark["seed"])
        self.preprocess.fit(matrix[:, self.fields])
        x, val_x = self._transform(matrix), self._transform(val_matrix)
        if training_probe is not None:
            probe_matrix, probe_keys, probe_target = training_probe
            probe_x = self._transform(probe_matrix)
        self.objective.fit(target)
        features = 2 * (len(SEQUENCE_MARKET) + (len(SEQUENCE_ANALYST) if self.analyst else 0))
        width = settings["temporal_channels"] if self.kind == "tcn" else 0
        self.encoder = (TemporalEncoder(features, width, self.history.lookback).to(self.device)
                        if self.kind == "tcn" else None)
        self.head = nn.Sequential(nn.Linear(x.shape[1] + width, 64), nn.ReLU(), nn.Dropout(.10),
                                  nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, self.outputs)).to(self.device)
        modules = nn.ModuleDict({"head": self.head})
        if self.encoder is not None:
            modules["encoder"] = self.encoder
        optimizer = torch.optim.AdamW(modules.parameters(), lr=.001, weight_decay=.0001)
        loss = self.objective.loss
        best_loss, best_epoch = np.inf, 0
        trace = []
        for epoch in range(1, settings["epochs"] + 1):
            modules.train()
            for batch in batches():
                row = np.asarray(batch)
                inputs = torch.as_tensor(x[row], device=self.device)
                if self.encoder is not None:
                    unique, back = np.unique(keys[row], return_inverse=True)
                    context = self._history_features(unique)
                    inputs = torch.cat((inputs, context[torch.as_tensor(back, device=self.device)]), dim=1)
                optimizer.zero_grad(set_to_none=True)
                loss(self.head(inputs), torch.as_tensor(target[row], device=self.device)).backward()
                nn.utils.clip_grad_norm_(modules.parameters(), 5.)
                optimizer.step()
            modules.eval()
            raw = self._predictions(val_x, val_keys)
            expected = self.objective.forecasts(raw)["expected_return"]
            error = float(np.mean((expected - val_target[:, 0]) ** 2, dtype=np.float64))
            validation_metrics = self.objective.decision_metrics(raw, val_target)
            selection = validation_metrics.pop("checkpoint_loss")
            metrics = {"validation_mse": error, **{f"validation_{key}": value for key, value in validation_metrics.items()},
                       "checkpoint_loss": selection}
            if training_probe is not None:
                probe_raw = self._predictions(probe_x, probe_keys)
                train_metrics = self.objective.decision_metrics(probe_raw, probe_target)
                train_metrics.pop("checkpoint_loss")
                metrics.update({f"train_{key}": value for key, value in train_metrics.items()})
            if not np.isfinite(error) or not np.isfinite(selection):
                raise ValueError(f"Nonfinite validation error for {self.kind}.")
            trace.append({"epoch": epoch, **metrics})
            if selection < best_loss:
                best_loss, best_epoch, weights = selection, epoch, deepcopy(modules.state_dict())
            if epoch - best_epoch >= settings["patience"]:
                break
        modules.load_state_dict(weights)
        return [dict(row, selected=row["epoch"] == best_epoch) for row in trace]


# Replay realized P&L, reserving collateral for all option structures supported by Step 05.
class SequenceBook:
    def __init__(self, inputs, capacity, order_limit, *, max_position_fraction=None, max_reserved_fraction=None,
                 position_limit=None):
        self.cash = float(inputs.benchmark["initial_cash"])
        self.position_limit = inputs.position_limit if position_limit is None else min(position_limit, inputs.position_limit)
        self.capacity, self.order_limit = capacity, order_limit
        self.max_position_fraction = max_position_fraction
        self.max_reserved_fraction = max_reserved_fraction
        self.positions, self.pending = {}, []
        self.trades, self.daily = [], []

    def available_cash(self):
        room = self.cash
        if self.max_reserved_fraction is not None:
            reserved = sum(order.committed_capital for _, order in self.positions.values())
            room = min(room, self.max_reserved_fraction * max(0., self.cash + reserved) - reserved)
        return room - sum(order.exit_fee_buffer for _, order in self.positions.values())

    def position_cap(self):
        if self.max_position_fraction is None:
            return self.position_limit
        reserved = sum(order.committed_capital for _, order in self.positions.values())
        return min(self.position_limit, self.max_position_fraction * max(0., self.cash + reserved))

    def advance(self, date, resolve_order=None):
        for order in self.pending:
            if order.planned_entry_date != date:
                raise ValueError(f"Entry for {order.candidate_id} is outside its scheduled session.")
            status = order.entry_status
            capital, pnl = 0., 0.
            end = date
            if status == "filled":
                if (not np.isfinite(order.committed_capital) or order.committed_capital <= 0
                        or not np.isfinite(order.pnl) or order.entry_fill_date != date):
                    raise ValueError(f"Invalid Step 05 fill for {order.candidate_id} on {date.date()}.")
                if (order.committed_capital > self.position_cap() + 1e-9
                        or order.committed_capital + order.exit_fee_buffer > self.available_cash() + 1e-9):
                    status = "capital_limit"
                else:
                    if resolve_order is not None and order.exit_status == "unresolved":
                        order = resolve_order(order)
                    end = order.exit_date if pd.notna(order.exit_date) else order.outcome_through_date
                    if pd.isna(end) or end < date or order.issuer_id in self.positions:
                        raise ValueError(f"Invalid exit or overlapping issuer for {order.candidate_id}.")
                    capital, pnl = float(order.committed_capital), float(order.pnl)
                    self.cash -= capital
                    self.positions[order.issuer_id] = end, order
            self.trades.append((order.signal_date, date, end, order.candidate_id, order.issuer_id,
                                order.trade_type, order.holding_sessions, status,
                                order.exit_status if status == "filled" else "entry_canceled", capital, pnl))
        self.pending.clear()
        for issuer, (end, order) in list(self.positions.items()):
            if end == date:
                # Short and mixed-expiry losses can exceed the opening collateral proxy.
                self.cash += order.committed_capital + order.pnl
                del self.positions[issuer]
        reserved = sum(order.committed_capital for _, order in self.positions.values())
        self.daily.append((date, self.cash, reserved, self.cash + reserved, len(self.positions)))

    def queue(self, ranked):
        slots = min(self.order_limit, self.capacity - len(self.positions))
        cash = self.available_cash()
        if slots <= 0 or cash <= 0:
            return
        cap = self.position_cap()
        ranked = ranked.loc[ranked.signal_capital.le(cap + 1e-9)]
        seen = set(self.positions)
        for order in ranked.itertuples(index=False):
            needed = order.signal_capital + order.exit_fee_buffer
            if order.issuer_id not in seen and needed <= cash + 1e-9:
                self.pending.append(order)
                cash -= needed
                seen.add(order.issuer_id)
                if len(self.pending) == slots:
                    break


def _sequence_reports(inputs, books):
    trades, equity, summaries, years = [], [], [], []
    initial = inputs.benchmark["initial_cash"]
    trade_fields = ["signal_date", "entry_date", "end_date", "candidate_id", "issuer_id", "trade_type",
                    "holding_sessions", "entry_status", "exit_status", "capital", "pnl"]
    for (method, horizon, policy), book in books.items():
        scope = {"method": method, "horizon": horizon, "policy": policy}
        orders = pd.DataFrame(book.trades, columns=trade_fields)
        orders["pnl"] = orders.pnl.astype(float)
        fills = orders.loc[orders.entry_status.eq("filled")]
        daily = pd.DataFrame(book.daily, columns=["date", "cash", "reserved", "realized_equity", "open_positions"])
        if not np.isclose(book.cash - initial, orders.pnl.sum(), atol=1e-6, rtol=0):
            raise ValueError(f"Cash and realized P&L do not reconcile for {scope}.")
        if not orders.empty:
            trades.append(orders.assign(**scope))
        equity.append(daily.assign(**scope))
        pnl = book.cash - initial
        peak = daily.realized_equity.cummax().clip(lower=initial)
        summaries.append({**scope, "orders": len(orders), "fills": len(fills), "wins": int(fills.pnl.gt(0).sum()),
                          "unresolved": int(fills.exit_status.eq("unresolved").sum()),
                          "net_pnl": pnl, "net_return": pnl / initial,
                          "pnl_per_week": pnl / daily.date.dt.to_period("W-FRI").nunique(),
                          "pnl_excluding_top_5": pnl - fills.loc[fills.pnl.gt(0), "pnl"].nlargest(5).sum(),
                          "max_realized_drawdown": (daily.realized_equity / peak - 1.).min(),
                          "min_cash": daily.cash.min(), "days_negative_cash": int(daily.cash.lt(-1e-9).sum())})
        opening = initial
        for year, rows in daily.groupby(daily.date.dt.year):
            ending = rows.realized_equity.iloc[-1]
            years.append({**scope, "year": year, "opening_equity": opening, "ending_equity": ending,
                          "net_return": ending / opening - 1. if opening > 0 else np.nan})
            opening = ending
    orders = (pd.concat(trades, ignore_index=True) if trades else
              pd.DataFrame(columns=[*trade_fields, "method", "horizon", "policy"]))
    return orders, pd.concat(equity, ignore_index=True), pd.DataFrame(summaries), pd.DataFrame(years)


def _paired_sequence_results(inputs, equity, pairs, block_weeks=None):
    weekly = (equity.assign(week=equity.date.dt.to_period("W-FRI"))
              .groupby(["horizon", "policy", "week", "method"]).realized_equity.last()
              .unstack("method"))
    records = []
    block = block_weeks if block_weeks is not None else max(4, int(np.ceil((max(inputs.horizons) + inputs.retry + 1) / 5)))
    generator = np.random.default_rng(inputs.benchmark["seed"])
    for (horizon, policy), rows in weekly.groupby(level=["horizon", "policy"]):
        changes = rows.diff()
        changes.iloc[0] = rows.iloc[0] - inputs.benchmark["initial_cash"]
        weeks = len(changes)
        indices = None
        if weeks >= block * 2:
            starts = generator.integers(weeks, size=(inputs.benchmark["bootstrap_replicates"],
                                                     int(np.ceil(weeks / block)), 1))
            indices = ((starts + np.arange(block)) % weeks).reshape(len(starts), -1)[:, :weeks]
        for method, reference in pairs:
            difference = (changes[method] - changes[reference]).to_numpy()
            low, high = np.nan, np.nan
            if indices is not None:
                low, high = np.quantile(difference[indices].mean(axis=1), [.025, .975])
            records.append({"method": method, "reference": reference, "horizon": horizon, "policy": policy,
                            "weeks": weeks, "block_weeks": block, "incremental_pnl_per_week": difference.mean(),
                            "ci_low": low, "ci_high": high})
    return pd.DataFrame(records)


# Identify execution states from the completed trade labels, with the same cap as the replay.
def _execution_targets(frame, position_limit):
    filled = frame.entry_status.eq("filled") & frame.committed_capital.le(position_limit + 1e-9)
    resolved = filled & frame.exit_status.ne("unresolved")
    unresolved = filled & ~resolved
    return np.column_stack([
        frame.target,
        filled,
        resolved,
        frame.pnl.div(frame.signal_capital).where(resolved, 0.),
        frame.committed_capital.div(frame.signal_capital).where(unresolved, 0.),
    ]).astype(np.float32)


class ExecutionObjective:
    """Fit conditional heads and combine them into an unconditional after-cost forecast."""

    outputs = 4

    def __init__(self, return_huber_delta=None):
        self.return_huber_delta = return_huber_delta

    def fit(self, target):
        returns = target[target[:, 2] == 1, 3]
        losses = target[(target[:, 1] == 1) & (target[:, 2] == 0), 4]
        if not len(returns):
            raise ValueError("The execution-aware model needs resolved trades in the training sample.")
        self.all_filled = bool(target[:, 1].all())
        self.all_fills_resolved = not len(losses)
        self.return_mean = float(returns.mean(dtype=np.float64))
        self.return_scale = max(float(returns.std(dtype=np.float64)), 1e-6)
        self.loss_scale = max(float(losses.mean(dtype=np.float64)), 1e-6) if len(losses) else 0.

    def loss(self, raw, target):
        filled = target[:, 1]
        resolved = target[:, 2]
        unresolved = filled - resolved
        entry = F.binary_cross_entropy_with_logits(raw[:, 0], filled)
        close = F.binary_cross_entropy_with_logits(raw[:, 1], resolved, reduction="none")
        return_error = raw[:, 2] - (target[:, 3] - self.return_mean) / self.return_scale
        return_loss = return_error.square()
        if self.return_huber_delta is not None:
            # Match the quadratic scale of squared error near zero.
            return_loss = 2. * F.huber_loss(return_error, torch.zeros_like(return_error), reduction="none",
                                           delta=self.return_huber_delta)
        loss_error = F.softplus(raw[:, 3]) - target[:, 4] / max(self.loss_scale, 1e-6)
        return (entry + (close * filled).sum() / filled.sum().clamp_min(1.)
                + (return_loss * resolved).sum() / resolved.sum().clamp_min(1.)
                + (loss_error.square() * unresolved).sum() / unresolved.sum().clamp_min(1.))

    def forecasts(self, raw):
        """Full-collateral losses are modeled only for filled trades that cannot close."""
        entry = np.ones_like(raw[:, 0]) if self.all_filled else expit(raw[:, 0])
        close = np.ones_like(raw[:, 1]) if self.all_fills_resolved else expit(raw[:, 1])
        value = raw[:, 2] * self.return_scale + self.return_mean
        loss = np.logaddexp(0., raw[:, 3]) * self.loss_scale
        return {"p_fill": entry, "p_resolve_if_filled": close, "return_if_resolved": value,
                "loss_if_unresolved": loss, "expected_return": entry * (close * value - (1. - close) * loss)}


class ExecutionDiagnostics:
    """Measure held-out calibration over the scored candidate pool."""

    def __init__(self, position_limit):
        self.position_limit = position_limit
        self.metrics = []

    def record(self, name, estimates, candidates):
        target = _execution_targets(candidates, self.position_limit)
        for event, label, mask in (("p_fill", target[:, 1], np.ones(len(target), dtype=bool)),
                                   ("p_resolve_if_filled", target[:, 2], target[:, 1] == 1)):
            predicted = estimates[event][mask]
            observed = label[mask]
            bins = np.minimum((predicted * 10).astype(int), 9)
            frame = pd.DataFrame({"holding_sessions": candidates.holding_sessions.to_numpy()[mask],
                                  "bin": bins, "predicted": predicted, "observed": observed,
                                  "squared_error": (predicted - observed) ** 2, "count": 1})
            self.metrics.append(frame.groupby(["holding_sessions", "bin"], as_index=False).sum()
                                .assign(method=name, event=event))

    def report(self):
        columns = ["method", "event", "holding_sessions", "bin", "count", "predicted", "observed", "brier"]
        if not self.metrics:
            return pd.DataFrame(columns=columns)
        rows = (pd.concat(self.metrics, ignore_index=True)
                .groupby(["method", "event", "holding_sessions", "bin"], as_index=False).sum())
        rows["predicted"] /= rows["count"]
        rows["observed"] /= rows["count"]
        rows["brier"] = rows.squared_error / rows["count"]
        return rows[columns]


# Restore archived fills for later exit replay, quote sensitivity, and daily valuation.
def _unresolved_archive_labels(inputs, trades, reasons):
    pending = trades.loc[trades.exit_status.eq("unresolved"),
                         [*POLICY_KEYS, "signal_date"]].drop_duplicates()
    if pending.empty:
        return
    for month, rows in pending.groupby(pending.signal_date.dt.strftime("%Y%m")):
        archive = inputs.outcome_root / f"{month}.parquet"
        labels = pd.read_parquet(archive, columns=[
            *POLICY_KEYS, "entry_fill_date", "outcome_through_date", "committed_capital", "exit_reason"],
            filters=[("candidate_id", "in", rows.candidate_id.unique().tolist()),
                     ("holding_sessions", "in", rows.holding_sessions.unique().tolist()),
                     ("exit_status", "=", "unresolved")])
        run = rows.merge(labels, on=POLICY_KEYS, how="left", validate="one_to_one", indicator=True)
        if not run["_merge"].eq("both").all():
            raise ValueError(f"Selected unresolved trades are missing from the Step 05 archive in {month}.")
        selected = run.loc[run.exit_reason.isin(reasons)]
        if not selected.empty:
            yield month, selected


def _archive_packages_and_market(inputs, month, records, through):
    tools = inputs.execution_tools
    dates = inputs.sessions
    directory = inputs.candidate_root / month
    ids = [("candidate_id", "in", records.candidate_id.unique().tolist())]
    candidates = pd.read_parquet(directory / "candidates.parquet", columns=tools["EXEC_CANDIDATE_FIELDS"], filters=ids)
    legs = pd.read_parquet(directory / "legs.parquet", columns=tools["EXEC_LEG_FIELDS"], filters=ids)
    market = tools["_load_execution_market"](
        inputs.source, inputs.normalized, dates,
        dates.get_loc(records.entry_fill_date.min()), dates.get_loc(through),
        legs.contract_id.dropna().astype("int64").unique().tolist(), candidates.security_id.unique().tolist(),
    )
    return candidates, legs, market


def _archive_entry(inputs, candidates, legs, market, group, entry_date):
    tools = inputs.execution_tools
    packages = candidates.loc[candidates.candidate_id.isin(group.candidate_id)].reset_index(drop=True)
    if set(packages.candidate_id) != set(group.candidate_id):
        raise ValueError("Archived outcome references a missing Step 04 package.")
    legs_for_day = legs.loc[legs.candidate_id.isin(packages.candidate_id)]
    grid = tools["_execution_legs"](packages, legs_for_day)
    positions = np.arange(len(packages))
    quotes = tools["_execution_quotes"](grid, market, entry_date, positions)
    entry = tools["price_execution_packages"](grid, quotes, positions, inputs.execution)
    spot = tools["_stock_mark"](market, entry_date, grid["security_id"])
    capital, basis = tools["_opening_capital"](packages, grid, entry, spot, inputs.execution)
    archived = packages[["candidate_id"]].merge(group[["candidate_id", "committed_capital"]].drop_duplicates(),
                                                 on="candidate_id", validate="one_to_one").committed_capital
    if not np.all(entry["status"] == "filled") or not np.allclose(capital, archived, rtol=0, atol=1e-7):
        raise ValueError(f"Repricing does not reproduce the archived entries on {entry_date.date()}.")
    return packages, grid, positions, quotes, entry, capital, basis


# Reconstruct funded entries and continue the original exit schedule with participation limits in force.
class ExtendedExits:
    def __init__(self, inputs):
        self.inputs = inputs
        self.updates, self.events = {}, None

    def prepare(self, candidates, period_end):
        inputs = self.inputs
        tools = inputs.execution_tools
        dates = inputs.sessions
        pending = candidates.loc[candidates.exit_status.eq("unresolved") & candidates.entry_status.eq("filled")]
        expirations = pending.drop_duplicates("candidate_id").set_index("candidate_id").expiry
        for month, records in _unresolved_archive_labels(inputs, pending, RETRY_REASONS):
            if self.events is None:
                self.events = tools["_execution_events"](inputs.source, dates)
            expiry = records.candidate_id.map(expirations)
            stop = min(expiry.max(), period_end)
            stop_index = int(dates.searchsorted(stop, side="right") - 1)
            packages, legs, market = _archive_packages_and_market(
                inputs, month, records, dates[stop_index])
            for (entry_date, horizon), group in records.groupby(["entry_fill_date", "holding_sessions"]):
                pkg, grid, rows, quote, entry, capital, basis = _archive_entry(
                    inputs, packages, legs, market, group, entry_date)
                entry_day = int(dates.get_loc(entry_date))
                last_date = min(pkg.expiry.max(), period_end)
                last_day = int(dates.searchsorted(last_date, side="right") - 1)
                settings = {**inputs.execution, "exit_retry_sessions": last_day - entry_day - int(horizon)}
                if settings["exit_retry_sessions"] < inputs.retry:
                    raise ValueError("The extended exit window must include all original exit attempts.")
                hard_stop, assignment, dividends = tools["_event_limits"](
                    pkg, grid, quote, market, self.events, dates, entry_day, last_day)
                extended = tools["_replay_exit"](pkg, grid, market, dates, rows, entry_day, horizon, entry, quote,
                                                 capital, basis, hard_stop, assignment, dividends, settings)
                matched = group[["candidate_id", "holding_sessions", "outcome_through_date", "exit_reason",
                                 "committed_capital"]].rename(columns={
                                     "outcome_through_date": "original_end", "exit_reason": "original_reason",
                                 }).merge(extended[["candidate_id", "holding_sessions", "entry_status", "exit_status",
                                                    "exit_reason", "exit_date", "outcome_through_date", "net_pnl"]],
                                          on=["candidate_id", "holding_sessions"], validate="one_to_one")
                if len(matched) != len(group) or (not matched.entry_status.eq("filled").all()
                        or (~matched.exit_status.eq("unresolved") & ~np.isfinite(matched.net_pnl)).any()
                        or matched.outcome_through_date.lt(matched.original_end).any()
                        or (matched.exit_date.notna() & matched.exit_date.le(matched.original_end)).any()
                        or matched.outcome_through_date.gt(period_end).any()):
                    raise ValueError("Extended replay disagrees with the archived entry or original exit window.")
                for row in matched.itertuples(index=False):
                    self.updates[row.candidate_id, row.holding_sessions] = row

    def resolve(self, order):
        updated = self.updates.get((order.candidate_id, order.holding_sessions))
        if updated is None:
            return order
        pnl = updated.net_pnl if pd.notna(updated.net_pnl) else -order.committed_capital
        return order._replace(exit_status=updated.exit_status, exit_date=updated.exit_date,
                              outcome_through_date=updated.outcome_through_date, pnl=pnl)

    def report(self, trades):
        keys = ["candidate_id", "holding_sessions"]
        fields = [*keys, "original_end", "original_reason", "outcome_through_date", "exit_reason", "net_pnl"]
        if not self.updates:
            return pd.DataFrame(columns=[*fields, "method", "scenario", "policy", "exit_status", "pnl",
                                         "committed_capital", "extra_sessions"])
        selected = trades.scenario.isin(["continued_exits", "combined"]) & trades.entry_status.eq("filled")
        positions = trades.loc[selected, [*keys, "method", "scenario", "policy", "exit_status", "pnl", "capital"]].rename(
            columns={"capital": "committed_capital"})
        records = pd.DataFrame(self.updates.values(), columns=next(iter(self.updates.values()))._fields)
        result = positions.merge(records[fields], on=keys, how="inner", validate="many_to_one")
        dates = self.inputs.sessions
        result["extra_sessions"] = (dates.get_indexer(result.outcome_through_date) -
                                    dates.get_indexer(result.original_end))
        return result


# Keep the training examples matched and change only the labels of retryable exits.
def _policy_relabel(frame, extension, position_limit):
    if not extension.updates:
        return frame
    updates = pd.DataFrame(extension.updates.values(), columns=next(iter(extension.updates.values()))._fields)
    fields = ["exit_status", "exit_date", "outcome_through_date", "net_pnl"]
    updated = frame.merge(updates[[*POLICY_KEYS, *fields]].rename(columns={f: f"extended_{f}" for f in fields}),
                          on=POLICY_KEYS, how="left", validate="one_to_one")
    changed = updated.extended_outcome_through_date.notna()
    for field in fields:
        updated[field] = updated[field].where(~changed, updated[f"extended_{field}"])
    updated["pnl"] = updated.pnl.where(~changed, updated.net_pnl.fillna(-updated.committed_capital))
    affordable = updated.entry_status.eq("filled") & updated.committed_capital.le(position_limit + 1e-9)
    updated["target"] = updated.pnl.where(affordable, 0.) / updated.signal_capital
    return updated.drop(columns=[f"extended_{field}" for field in fields])


def _label_durations(inputs, rows):
    filled = rows.entry_status.eq("filled")
    entry = inputs.sessions.get_indexer(rows.entry_fill_date)
    end = rows.exit_date.fillna(rows.outcome_through_date)
    final = inputs.sessions.get_indexer(end)
    if (filled & ((entry < 0) | (final < entry))).any():
        raise ValueError("A filled training outcome has an invalid capital reservation interval.")
    return end, np.where(filled, final - entry, 0)


def _policy_samples(inputs, history, split, *, fitting=True, candidate_filter=None):
    period = inputs.periods[split]
    extension = ExtendedExits(inputs)
    x_parts, key_parts, old_parts, new_parts, audit_parts = [], [], [], [], []
    for original, _ in inputs.months(period, fitting=fitting, candidate_filter=candidate_filter):
        if original.empty:
            continue
        original = original.loc[original.expiry.le(period[1])].reset_index(drop=True)
        if original.empty:
            continue
        extension.prepare(original, period[1])
        amended = _policy_relabel(original, extension, inputs.position_limit)
        extension.updates.clear()
        x_parts.append(_sequence_matrix(inputs, original))
        key_parts.append(history.keys(original))
        old_parts.append(_execution_targets(original, inputs.position_limit))
        new_parts.append(_execution_targets(amended, inputs.position_limit))
        audit = original[[*POLICY_KEYS, "signal_date", "trade_type", "entry_status", "entry_fill_date",
                          "signal_capital", "committed_capital"]].copy()
        audit["affordable_fill"] = (original.entry_status.eq("filled")
                                    & original.committed_capital.le(inputs.position_limit + 1e-9))
        for policy, frame in (("original", original), ("extended", amended)):
            end, elapsed = _label_durations(inputs, frame)
            audit[f"{policy}_end"] = end
            audit[f"{policy}_sessions_committed"] = elapsed
            audit[f"{policy}_exit_status"] = frame.exit_status
            audit[f"{policy}_pnl"] = frame.pnl
            audit[f"{policy}_target"] = frame.target
        audit_parts.append(audit.assign(split=split))
    if not x_parts:
        raise ValueError(f"The {split} period has no packages with complete extended exit windows.")
    matrix, keys, original, amended = (np.concatenate(parts) for parts in
                                       (x_parts, key_parts, old_parts, new_parts))
    if not np.isfinite(original).all() or not np.isfinite(amended).all():
        raise ValueError(f"Nonfinite training targets in the {split} period.")
    return {"original": (matrix, keys, original), "extended": (matrix, keys, amended)}, pd.concat(audit_parts)


# Screen every signed leg using only signal-date liquidity and previously available open interest.
def _passes_leg_liquidity(inputs, month, candidates, settings):
    path = inputs.candidate_root / month / "legs.parquet"
    legs = pd.read_parquet(path, columns=[
        "candidate_id", "signal_date", "instrument_type", "signed_quantity", "bid", "ask", "volume",
        "prior_open_interest", "open_interest_date"],
        filters=[("candidate_id", "in", candidates.candidate_id.unique().tolist()),
                 ("signal_date", "in", candidates.signal_date.unique().tolist())])
    units = legs.signed_quantity.abs()
    option = legs.instrument_type.eq("option")
    stock = legs.instrument_type.eq("stock")
    mid = (legs.bid + legs.ask) / 2
    spread = (legs.ask - legs.bid).div(mid.where(mid.gt(0)))
    quotes = (np.isfinite(legs.bid) & np.isfinite(legs.ask) & legs.bid.gt(0)
              & spread.between(0., settings["max_leg_relative_spread"]))
    valid = quotes & units.gt(0) & (option | stock)
    for asset, mask in (("option", option), ("stock", stock)):
        limit = inputs.execution[f"{asset}_volume_share"]
        if limit is not None:
            capacity = np.floor(legs.volume * limit)
            valid &= (~mask | (np.isfinite(capacity) & capacity.ge(units * settings["min_volume_headroom"])))
    valid_interest = (legs.open_interest_date.lt(legs.signal_date) & np.isfinite(legs.prior_open_interest)
                      & legs.prior_open_interest.ge(units * settings["min_option_open_interest_per_contract"]))
    valid &= ~option | valid_interest
    grouped = legs.assign(passes=valid.fillna(False)).groupby("candidate_id").passes.agg(["all", "size"])
    counts = candidates.candidate_id.map(grouped["size"])
    return counts.eq(candidates.leg_count) & candidates.candidate_id.map(grouped["all"]).eq(True)


# Value each open package at its signed liquidation quote, including accrued costs.
def _mark_entry_group(inputs, packages, legs, market, orders, entry_date, events):
    tools = inputs.execution_tools
    sessions = inputs.sessions
    pkg, grid, _, entry_quote, entry, _, _ = _archive_entry(
        inputs, packages, legs, market, orders, entry_date)
    initial = sessions.get_loc(entry_date)
    deadlines = pkg[["candidate_id"]].merge(orders[["candidate_id", "end_date"]],
                                            on="candidate_id", validate="one_to_one").end_date
    end = sessions.get_indexer(deadlines)
    if (end < initial).any():
        raise ValueError("A marked package ends before its entry or outside the session calendar.")
    last = int(end.max())
    settings = inputs.execution
    relaxed = {**settings, "option_volume_share": None, "stock_volume_share": None}
    _, _, dividends = tools["_event_limits"](pkg, grid, entry_quote, market, events, sessions, initial, last)
    payments = dict(dividends)
    cash_dividends = np.zeros(len(pkg))
    opening = entry["cashflow"] - entry["fees"]
    prior_close = -opening.copy()
    had_mark = np.zeros(len(pkg), dtype=bool)
    short = (grid["signed_quantity"] < 0) & (grid["instrument_type"] == "stock")
    short_notional = np.where(short, -grid["signed_quantity"] * entry["price"], 0.).sum(axis=1)
    for day in range(initial, last):
        positions = np.flatnonzero(end > day)
        if day in payments:
            cash_dividends += payments[day]
        date = sessions[day]
        observed = tools["_execution_quotes"](grid, market, date, positions)
        for term in ("option_security_id", "adjustment_factor", "am_settlement"):
            first, current = entry_quote[term][positions], observed[term]
            observed["matched"] &= ~np.isfinite(first) | ~np.isfinite(current) | (first == current)
        # A mark values the position at quotes. Check participation separately.
        quote = tools["price_execution_packages"](grid, observed, positions, relaxed, closing=True)
        executable = tools["price_execution_packages"](grid, observed, positions, settings, closing=True)
        liquidation = quote["cashflow"] - quote["fees"]
        usable = (quote["status"] == "filled") & np.isfinite(liquidation)
        prior_close[positions[usable]] = liquidation[usable]
        had_mark[positions[usable]] = True
        balance = (opening[positions] + prior_close[positions] + cash_dividends[positions]
                   - short_notional[positions] * settings["stock_borrow_annual_rate"] * (date - entry_date).days / 365.)
        yield pd.DataFrame({
            "candidate_id": pkg.candidate_id.iloc[positions].to_numpy(),
            "date": date, "marked_pnl": balance,
            "stale_quote": ~usable, "at_entry_cost": ~had_mark[positions],
            "volume_blocked": usable & (executable["status"] == "volume_limit"),
        })


def _policy_mark_equity(inputs, trades, equity, *, package_loader=None):
    equity = equity.assign(marked_equity=equity.realized_equity, stale_marks=0, entry_cost_marks=0,
                           volume_blocked_marks=0)
    funded = trades.loc[trades.entry_status.eq("filled")].copy()
    if funded.empty:
        return equity, pd.DataFrame(columns=MARK_FIELDS)
    order_fields = [*POLICY_KEYS, "entry_date", "signal_date", "capital"]
    if funded[order_fields].drop_duplicates().duplicated(POLICY_KEYS).any():
        raise ValueError("Matched accounts have inconsistent entries or capital for the same package.")
    # Accounts and holding windows can share the same entry. Price it through the latest exit.
    orders = (funded.groupby(order_fields, as_index=False).end_date.max()
              .rename(columns={"capital": "committed_capital", "entry_date": "entry_fill_date"}))
    entry_fields = ["candidate_id", "entry_fill_date", "signal_date", "committed_capital"]
    if orders[entry_fields].drop_duplicates().duplicated("candidate_id").any():
        raise ValueError("Holding windows have inconsistent entries or capital for the same package.")
    entries = orders.groupby(entry_fields, as_index=False).end_date.max()
    events = inputs.execution_tools["_execution_events"](inputs.source, inputs.sessions)
    load_packages = _archive_packages_and_market if package_loader is None else package_loader
    parts = []
    for month, month_orders in entries.groupby(entries.signal_date.dt.strftime("%Y%m")):
        pkg, legs, market = load_packages(
            inputs, month, month_orders, month_orders.end_date.max())
        for entry_date, group in month_orders.groupby("entry_fill_date"):
            parts.extend(_mark_entry_group(inputs, pkg, legs, market, group, entry_date, events))
    if not parts:
        if equity.open_positions.gt(0).any():
            raise ValueError("Open positions have no matching daily valuation rows.")
        return equity, pd.DataFrame(columns=MARK_FIELDS)
    marks = pd.concat(parts, ignore_index=True)
    marks = marks.merge(orders[[*POLICY_KEYS, "end_date"]], on="candidate_id", validate="many_to_many")
    marks = marks.loc[marks.date.lt(marks.end_date), MARK_FIELDS]
    if marks.duplicated([*POLICY_KEYS, "date"]).any():
        raise ValueError("Duplicate daily package valuations.")
    by_book = marks.merge(funded[[*POLICY_KEYS, *ACCOUNT_KEYS, "end_date"]], on=POLICY_KEYS, validate="many_to_many")
    by_book = by_book.loc[by_book.date.lt(by_book.end_date)]
    daily = (by_book.groupby([*ACCOUNT_KEYS, "date"], as_index=False)
             .agg(open_marks=("marked_pnl", "size"), mark_adjustment=("marked_pnl", "sum"),
                  stale_marks=("stale_quote", "sum"), entry_cost_marks=("at_entry_cost", "sum"),
                  volume_blocked_marks=("volume_blocked", "sum")))
    equity = equity.drop(columns=["stale_marks", "entry_cost_marks", "volume_blocked_marks"]).merge(
        daily, on=[*ACCOUNT_KEYS, "date"], how="left", validate="one_to_one")
    if not equity.open_marks.fillna(0).eq(equity.open_positions).all():
        raise ValueError("Open position counts and valuation records do not reconcile.")
    equity["marked_equity"] = equity.realized_equity + equity.mark_adjustment.fillna(0.)
    for field in ("stale_marks", "entry_cost_marks", "volume_blocked_marks"):
        equity[field] = equity[field].fillna(0).astype(int)
    return equity.drop(columns=["open_marks", "mark_adjustment"]), marks


# Report both equity bases and compare models within the same replay.
def _marked_policy_reports(inputs, summary, annual, equity):
    initial = inputs.benchmark["initial_cash"]
    risk, by_year = [], []
    for key, daily in equity.groupby(ACCOUNT_KEYS):
        fields = dict(zip(ACCOUNT_KEYS, key))
        if not np.isclose(daily.marked_equity.iloc[-1], daily.realized_equity.iloc[-1], atol=1e-6, rtol=0):
            raise ValueError("Marked and realized equity must agree after the last position closes.")
        peak = daily.marked_equity.cummax().clip(lower=initial)
        risk.append({**fields, "max_marked_drawdown": (daily.marked_equity / peak - 1.).min(),
                     "average_capital_reserved": daily.reserved.mean(),
                     "open_position_days": int(daily.open_positions.sum()),
                     "stale_mark_days": int(daily.stale_marks.sum()),
                     "entry_cost_mark_days": int(daily.entry_cost_marks.sum()),
                     "volume_blocked_mark_days": int(daily.volume_blocked_marks.sum())})
        opening = initial
        for year, days in daily.groupby(daily.date.dt.year):
            ending = days.marked_equity.iloc[-1]
            by_year.append({**fields, "year": year, "ending_marked_equity": ending,
                            "marked_return": ending / opening - 1. if opening > 0 else np.nan})
            opening = ending
    summary = summary.merge(pd.DataFrame(risk), on=ACCOUNT_KEYS, validate="one_to_one")
    annual = annual.merge(pd.DataFrame(by_year), on=[*ACCOUNT_KEYS, "year"], validate="one_to_one")
    return summary, annual


def _liquidity_settings(settings):
    execution = settings["execution_study"]
    if (not 1 <= execution["min_volume_headroom"] < np.inf
            or not 0 <= execution["min_option_open_interest_per_contract"] < np.inf
            or not 0 <= execution["max_leg_relative_spread"] < np.inf):
        raise ValueError("Use finite liquidity thresholds and volume headroom of at least 1.")
    return execution


# Fit continued-exit labels with a duration head, optionally emphasizing same-date trade rankings.
def _rank_batches(dates, size):
    order = np.argsort(dates, kind="stable")
    boundaries = np.flatnonzero(np.diff(dates[order])) + 1
    groups = np.split(order, boundaries)
    batch, count = [], 0
    for index in torch.randperm(len(groups)).tolist():
        for group in np.array_split(groups[index], max(1, int(np.ceil(len(groups[index]) / size)))):
            if count + len(group) > size:
                yield np.concatenate(batch)
                batch, count = [], 0
            batch.append(group)
            count += len(group)
    if batch:
        yield np.concatenate(batch)


class CapitalTimeObjective:
    """Forecast execution and return, then estimate time committed conditional on funding."""

    outputs = 5

    def __init__(self, base, duration_floor, rank_weight, rank_scale):
        self.base = base
        self.duration_floor = duration_floor
        self.rank_weight = rank_weight
        self.rank_scale = rank_scale

    def fit(self, target):
        self.base.fit(target)

    def forecasts(self, raw, planned=None, calibration=None):
        result = self.base.forecasts(raw[:, :4])
        if planned is None:
            return result
        duration = np.maximum(self.duration_floor, planned * np.exp(raw[:, 4].clip(-3., 3.)))
        if calibration is not None:
            for event, calibrator in calibration.items():
                result[event] = _calibrated_probability(calibrator, result[event])
        fill, close = result["p_fill"], result["p_resolve_if_filled"]
        expected = fill * (close * result["return_if_resolved"] - (1. - close) * result["loss_if_unresolved"])
        return {**result, "expected_return": expected, "planned": expected / planned, "capital_time": expected / duration}

    def _torch_score(self, raw, planned):
        fill = torch.ones_like(raw[:, 0]) if self.base.all_filled else raw[:, 0].sigmoid()
        close = torch.ones_like(raw[:, 1]) if self.base.all_fills_resolved else raw[:, 1].sigmoid()
        value = raw[:, 2] * self.base.return_scale + self.base.return_mean
        loss = F.softplus(raw[:, 3]) * self.base.loss_scale
        duration = (planned * raw[:, 4].clamp(-3., 3.).exp()).clamp_min(self.duration_floor)
        return fill * (close * value - (1. - close) * loss) / duration

    def loss(self, raw, target):
        filled = target[:, 1]
        log_duration = torch.log(target[:, DURATION] / target[:, PLANNED])
        duration_error = F.smooth_l1_loss(raw[:, 4], log_duration, reduction="none")
        loss = self.base.loss(raw[:, :4], target) + (duration_error * filled).sum() / filled.sum().clamp_min(1.)
        if self.rank_weight == 0:
            return loss
        actual = target[:, 0] / target[:, DURATION].clamp_min(self.duration_floor)
        predicted = self._torch_score(raw, target[:, PLANNED])
        same_date = target[:, SIGNAL, None] == target[None, :, SIGNAL]
        differences = actual[:, None] - actual[None, :]
        better = same_date & (differences > 0.) & (actual[:, None] > 0.)
        weights = (differences / self.rank_scale).clamp(0., 4.) * better
        rank_loss = F.softplus(-(predicted[:, None] - predicted[None, :]) / self.rank_scale)
        pair_loss = (weights * rank_loss).sum() / weights.sum().clamp_min(1.)
        # Cash has zero payoff and gives the model a reference when every trade on a date loses.
        cash_weights = (actual.abs() / self.rank_scale).clamp(max=4.)
        cash_loss = F.softplus(-actual.sign() * predicted / self.rank_scale)
        cash_loss = (cash_weights * cash_loss).sum() / cash_weights.sum().clamp_min(1.)
        return loss + self.rank_weight * (pair_loss + cash_loss) / 2.

    def decision_metrics(self, raw, target):
        forecast = self.forecasts(raw, target[:, PLANNED])
        scores = forecast["capital_time"]
        dates = target[:, SIGNAL]
        order = np.lexsort((-scores, dates))
        _, starts = np.unique(dates[order], return_index=True)
        chosen = order[starts]
        take = scores[chosen] > 0
        picked = target[chosen]
        realized = np.where(take, picked[:, 0], 0.)
        duration = np.maximum(picked[:, DURATION], self.duration_floor)
        capital_time = float((realized / duration).mean(dtype=np.float64))
        return {
            "mse": float(np.square(forecast["expected_return"] - target[:, 0]).mean(dtype=np.float64)),
            "top_pick_pnl_per_signal": float((realized * picked[:, SIGNAL_CAPITAL]).mean(dtype=np.float64)),
            "top_pick_capital_time_return": capital_time,
            "top_pick_recommendations": int(take.sum()),
            "top_pick_fills": int((take & (picked[:, 1] == 1.)).sum()),
            "signal_dates": len(chosen),
            "checkpoint_loss": -capital_time,
        }


def _probability_logit(predicted):
    probability = np.clip(predicted.astype(np.float64), 1e-6, 1 - 1e-6)
    return (np.log(probability) - np.log1p(-probability)).reshape(-1, 1)


def _fit_ranking_calibrator(predicted, observed):
    if not len(observed):
        raise ValueError("Probability calibration needs funded validation candidates.")
    rate = float(observed.mean())
    if rate in {0., 1.}:
        return rate
    return LogisticRegression().fit(_probability_logit(predicted), observed)


def _calibrated_probability(calibrator, predicted):
    if isinstance(calibrator, float):
        return np.full(len(predicted), calibrator)
    return calibrator.predict_proba(_probability_logit(predicted))[:, 1]


def _ranking_validation_periods(inputs):
    dates = inputs.eligible_dates(inputs.periods["validation"])
    cut = len(dates) // 2
    if not cut:
        raise ValueError("Step 07 needs two chronological validation windows.")
    first = (inputs.periods["validation"][0], dates[cut - 1])
    second = (dates[cut], inputs.periods["validation"][1])
    if any(not len(inputs.eligible_dates(period)) for period in (first, second)):
        raise ValueError("Extend benchmark.validation_period to fit both Step 07 validation windows.")
    return first, second


def _ranking_candidate_filter(inputs, settings):
    def filter_month(month, candidates, cutoff):
        selected = candidates.loc[candidates.expiry.le(cutoff)]
        if settings["liquid_candidates_only"]:
            selected = selected.loc[selected.trade_type.isin(BOUNDED_STRATEGIES)]
            if not selected.empty:
                selected = selected.loc[_passes_leg_liquidity(inputs, month, selected, settings)]
        return selected
    return filter_month


def _ranking_training_sample(inputs, history, split, settings):
    samples, audit = _policy_samples(
        inputs, history, split, fitting=split == "train", candidate_filter=_ranking_candidate_filter(
            inputs, settings))
    matrix, keys, target = samples["extended"]
    elapsed = np.maximum(audit.extended_sessions_committed.to_numpy(), 1)
    dates = inputs.sessions.get_indexer(audit.signal_date)
    if (dates < 0).any():
        raise ValueError("A Step 07 training example is outside the trading calendar.")
    extra = np.column_stack((elapsed, audit.holding_sessions, dates, audit.signal_capital)).astype(np.float32)
    return (matrix, keys, np.concatenate((target, extra), axis=1)), audit


def _ranking_trial_name(architecture, objective, group, size):
    return f"{architecture}_{objective}_{group}_n{size}"


def _fit_ranker(inputs, history, device, settings, training, validation, probe, *,
                architecture, use_ibes, rank_weight, huber_delta=None):
    base = ExecutionObjective(return_huber_delta=huber_delta)
    objective = CapitalTimeObjective(base, settings["duration_floor_sessions"],
                                     rank_weight, settings["rank_scale_bps"] / 10000.)
    model = SequenceRegressor(inputs, history, architecture, use_ibes, device, objective=objective)
    batches = lambda: _rank_batches(training[2][:, SIGNAL], model.batch_size)
    trace = model.fit(training, validation, batches=batches, training_probe=probe)
    matrix, keys, target = validation
    filled = target[:, 1] == 1.
    estimates = objective.forecasts(model._predictions(model._transform(matrix), keys), target[:, PLANNED])
    calibration = {
        "p_fill": _fit_ranking_calibrator(estimates["p_fill"], target[:, 1]),
        "p_resolve_if_filled": _fit_ranking_calibrator(estimates["p_resolve_if_filled"][filled], target[filled, 2]),
    }
    return model, calibration, trace


def _fit_ranking_models(inputs, history, device, settings, robustness, output):
    logger.info("Preparing continued-exit labels for training and validation.")
    train, train_audit = _ranking_training_sample(inputs, history, "train", settings)
    validation, val_audit = _ranking_training_sample(inputs, history, "validation", settings)
    # All sizes use nested subsets of the same deterministic monthly sample.
    month = train_audit.signal_date.dt.to_period("M")
    sample_rank = train_audit.groupby([month, "trade_type", "holding_sessions"]).cumcount().to_numpy() + 1
    train_audit["sample_rank"] = pd.array(sample_rank, dtype="Int32")
    val_audit["sample_rank"] = pd.array([pd.NA] * len(val_audit), dtype="Int32")
    audit = pd.concat([train_audit, val_audit], ignore_index=True)
    audit.to_parquet(output / "training_labels.parquet", index=False)
    del audit, train_audit, val_audit
    sizes = settings["training_sample_sizes"]
    probe = tuple(array[sample_rank <= sizes[0]] for array in train)
    models, calibration, trials, traces = {}, {}, {}, []
    combinations = [(size, architecture, kind, group)
                    for size in sizes for architecture in RANKING_ARCHITECTURES
                    for kind in ("value", "rank") for group in RANKING_FEATURE_GROUPS]
    cap_size = robustness["training_sample_size"]
    cap_kinds = ("rank_huber",) if cap_size in sizes else ("rank", "rank_huber")
    combinations.extend((cap_size, architecture, kind, group) for architecture in RANKING_ARCHITECTURES
                        for kind in cap_kinds for group in RANKING_FEATURE_GROUPS)
    for size, architecture, kind, group in combinations:
        name = _ranking_trial_name(architecture, kind, group, size)
        subset = tuple(array[sample_rank <= size] for array in train)
        trial = {"method": name, "sample_size": size, "training_rows": len(subset[0]),
                 "architecture": architecture, "objective": kind, "features": group}
        weight = 0. if kind == "value" else settings["rank_weight"]
        huber = robustness["huber_delta"] if kind == "rank_huber" else None
        logger.debug("Fitting %s on %s rows (%s).", name, format(len(subset[0]), ","), device)
        models[name], calibration[name], trace = _fit_ranker(
            inputs, history, device, settings, subset, validation, probe,
            architecture=architecture, use_ibes=group == "ibes", rank_weight=weight, huber_delta=huber)
        traces.extend({**trial, **row} for row in trace)
        trials[name] = trial
    pd.DataFrame(traces).to_csv(output / "fit_validation.csv", index=False)
    ranking_trials = [row for row in trials.values() if row["objective"] != "rank_huber" and row["sample_size"] in sizes]
    return models, calibration, pd.DataFrame(ranking_trials)


# Replay each ranking on the same candidates and continued-exit outcomes.
def _ranking_accounts(inputs):
    return {"one_position": (1, 1),
            "portfolio": (inputs.benchmark["max_open_positions"], inputs.benchmark["max_orders_per_signal"])}


def _ranking_replay(inputs, history, models, calibration, period, arms, modes, hurdles, settings, *,
                    measure, capital_caps=None, progress_label="Step 07 ranking"):
    accounts = _ranking_accounts(inputs)
    capital_caps = {} if capital_caps is None else capital_caps
    books = {
        (name, mode, account): SequenceBook(
            inputs, *limits, max_position_fraction=settings["max_position_fraction"] if guarded else None,
            max_reserved_fraction=settings["max_reserved_fraction"] if guarded else None,
            position_limit=capital_caps.get(name))
        for name, (_, _, guarded) in arms.items() for mode in modes for account, limits in accounts.items()
    }
    dates = inputs.eligible_dates(period)
    if dates.empty:
        raise ValueError("The replay period has no complete Step 07 signal windows.")
    selection_months = set(dates.to_period("M"))
    months = iter(inputs.months(period, candidate_filter=_ranking_candidate_filter(inputs, settings)))
    calendar = inputs.sessions[(inputs.sessions >= period[0]) & (inputs.sessions <= period[1])]
    extension = ExtendedExits(inputs)
    diagnostics = ExecutionDiagnostics(inputs.position_limit)
    coverage = []
    guarded_models = {model for model, _, guarded in arms.values() if guarded}
    fixed_modes = set(modes) - {"variable"}
    for month in calendar.to_period("M").unique():
        daily = {}
        if month in selection_months:
            candidates, _ = next(months)
            if not candidates.empty:
                label = month.strftime("%Y%m")
                matrix = _sequence_matrix(inputs, candidates)
                keys = history.keys(candidates)
                extension.prepare(candidates, period[1])
                candidates = _policy_relabel(candidates, extension, inputs.position_limit)
                extension.updates.clear()
                scored = candidates[SEQUENCE_ORDER_FIELDS].copy()
                liquid = (pd.Series(True, index=candidates.index) if settings["liquid_candidates_only"]
                          else _passes_leg_liquidity(inputs, label, candidates, settings))
                liquid_and_bounded = liquid & candidates.trade_type.isin(BOUNDED_STRATEGIES)
                screened = liquid_and_bounded if settings["guard_bounded_only"] else liquid
                for name, model in models.items():
                    raw = model._predictions(model._transform(matrix), keys)
                    planned = candidates.holding_sessions.to_numpy(dtype=np.float32)
                    forecast = model.objective.forecasts(raw, planned, calibration[name])
                    scored[f"{name}_planned"] = forecast["planned"]
                    scored[f"{name}_capital_time"] = forecast["capital_time"]
                    if name in guarded_models:
                        scored[f"{name}_guard"] = (screened
                            & (forecast["p_fill"] >= settings["min_fill_probability"])
                            & (forecast["p_resolve_if_filled"] >= settings["min_exit_probability"]))
                    if measure:
                        diagnostics.record(f"{name}_raw", model.objective.forecasts(raw, planned), candidates)
                        diagnostics.record(f"{name}_calibrated", forecast, candidates)
                counts = (scored.assign(liquid=liquid, liquid_and_bounded=liquid_and_bounded)
                          .groupby(SCENARIO_KEYS, as_index=False).agg(
                              scored=("candidate_id", "size"), liquid=("liquid", "sum"),
                              liquid_and_bounded=("liquid_and_bounded", "sum")))
                coverage.extend(counts.assign(month=label).to_dict("records"))
                daily = dict(tuple(scored.groupby("signal_date", sort=False)))
        for date in calendar[calendar.to_period("M") == month]:
            for book in books.values():
                book.advance(date)
            if date not in daily:
                continue
            frame = daily[date]
            rankings = {}
            for name, (model, score, guarded) in arms.items():
                field = f"{model}_{score}"
                rule = model, score, guarded
                if rule not in rankings:
                    eligible = frame[field].gt(0.) & np.isfinite(frame[field])
                    if guarded:
                        eligible &= frame[f"{model}_guard"]
                    ranked = frame.loc[eligible].sort_values(
                        [field, "candidate_id", "holding_sessions"], ascending=[False, True, True])
                    by_hold = {"variable": ranked} if "variable" in modes and not ranked.empty else {}
                    if fixed_modes:
                        by_hold.update((str(hold), group) for hold, group in ranked.groupby("holding_sessions", sort=False)
                                       if str(hold) in fixed_modes)
                    rankings[rule] = by_hold
                for mode, choices in rankings[rule].items():
                    for account in accounts:
                        hurdle = hurdles.get((name, account), 0.)
                        if np.isfinite(hurdle):
                            books[name, mode, account].queue(choices if hurdle == 0. else choices.loc[choices[field].gt(hurdle)])
        logger.debug("%s replayed %s.", progress_label, month)
    if any(book.positions or book.pending for book in books.values()):
        raise ValueError("The Step 07 replay ended with open orders or positions.")
    coverage_fields = ["month", *SCENARIO_KEYS, "scored", "liquid", "liquid_and_bounded"]
    return books, pd.DataFrame(coverage, columns=coverage_fields), diagnostics


def _ranking_reports(inputs, books):
    trades, equity, summary, annual = _sequence_reports(inputs, books)
    equity, marks = _policy_mark_equity(inputs, trades, equity)
    summary, annual = _marked_policy_reports(inputs, summary, annual, equity)
    return trades, equity, summary, annual, marks


def _select_ranking_sample(inputs, history, models, calibration, trials, period, settings, output):
    arms = {name: (name, "capital_time", False) for name in models}
    modes = ("variable", *map(str, inputs.horizons))
    books, _, _ = _ranking_replay(
        inputs, history, models, calibration, period, arms, modes, {}, settings, measure=False)
    _, _, summary, _, _ = _ranking_reports(inputs, books)
    curve = summary.merge(trials, on="method", validate="many_to_one")
    reference = curve.loc[curve.architecture.eq("tcn") & curve.objective.eq("value")
                          & curve.features.eq("market") & curve.horizon.eq("variable") & curve.policy.eq("portfolio")].copy()
    reference["eligible"] = (reference.fills.ge(settings["validation_minimum_fills"]["portfolio"])
                             & reference.max_marked_drawdown.ge(-settings["validation_max_marked_drawdown"]))
    feasible = reference.loc[reference.eligible].sort_values(
        ["net_pnl", "max_marked_drawdown", "sample_size"], ascending=[False, False, True])
    selected = int(feasible.sample_size.iloc[0]) if not feasible.empty else int(reference.sample_size.min())
    reference["selected"] = reference.sample_size.eq(selected)
    curve["selected_sample_size"] = curve.sample_size.eq(selected)
    curve.to_csv(output / "learning_curve.csv", index=False)
    reference.to_csv(output / "sample_selection.csv", index=False)
    return selected, not feasible.empty


def _select_ranking_hurdles(inputs, history, models, calibration, reference, period, settings):
    grid = settings["validation_hurdles_bps"]
    accounts = _ranking_accounts(inputs)
    arms = {str(value): (reference, "capital_time", True) for value in grid}
    hurdles = {(str(value), account): value / 10000. for value in grid for account in accounts}
    books, _, _ = _ranking_replay(
        inputs, history, {reference: models[reference]}, {reference: calibration[reference]},
        period, arms, ("variable",), hurdles, settings, measure=False)
    _, _, summary, _, _ = _ranking_reports(inputs, books)
    summary["hurdle_bps"] = summary.method.astype(float)
    minimum = summary.policy.map(settings["validation_minimum_fills"])
    summary["eligible"] = (summary.fills.ge(minimum) & summary.net_pnl.gt(0)
                           & summary.max_marked_drawdown.ge(-settings["validation_max_marked_drawdown"]))
    summary["selected"] = False
    selected = {}
    for account in accounts:
        feasible = summary.loc[summary.policy.eq(account) & summary.eligible].sort_values(
            ["net_pnl", "max_marked_drawdown", "hurdle_bps"], ascending=[False, False, False])
        selected[account] = None
        if not feasible.empty:
            index = feasible.index[0]
            summary.loc[index, "selected"] = True
            selected[account] = float(summary.loc[index, "hurdle_bps"])
    return selected, summary.drop(columns="method")


# Save paired comparisons under a separate run folder for easy review.
def _ranking_arm_name(architecture, arm, group):
    return f"{arm}_{group}" if architecture == "tcn" else f"{architecture}_{arm}_{group}"


def _strategy_contributions(trades):
    return (trades.assign(orders=1, fills=trades.entry_status.eq("filled"), wins=trades.pnl.gt(0.),
                          unresolved=trades.exit_status.eq("unresolved"))
            .groupby([*ACCOUNT_KEYS, *SCENARIO_KEYS], as_index=False)
            .agg(orders=("orders", "sum"), fills=("fills", "sum"), wins=("wins", "sum"),
                 unresolved=("unresolved", "sum"), net_pnl=("pnl", "sum")))


def _save_ranking_results(output, inputs, trades, equity, summary, annual, block_weeks):
    pairs = [(_ranking_arm_name(architecture, new, group), _ranking_arm_name(architecture, base, group))
             for architecture in RANKING_ARCHITECTURES for group in RANKING_FEATURE_GROUPS
             for new, base in (("capital_time", "planned"), ("guarded", "capital_time"),
                               ("rank_only", "capital_time"), ("ranked", "guarded"))]
    pairs += [(_ranking_arm_name(architecture, arm, "ibes"), _ranking_arm_name(architecture, arm, "market"))
              for architecture in RANKING_ARCHITECTURES for arm in RANKING_ARMS]
    pairs += [(_ranking_arm_name("tcn", arm, group), _ranking_arm_name("snapshot", arm, group))
              for arm in RANKING_ARMS for group in RANKING_FEATURE_GROUPS]
    effects = []
    for basis, field in (("realized", "realized_equity"), ("marked", "marked_equity")):
        effects.append(_paired_sequence_results(
            inputs, equity.assign(realized_equity=equity[field]), pairs, block_weeks).assign(equity_basis=basis))
    output.mkdir(parents=True)
    for name, frame in (("summary", summary), ("annual_returns", annual), ("paired_effects", pd.concat(effects)),
                        ("strategy_contributions", _strategy_contributions(trades))):
        frame.to_csv(output / f"{name}.csv", index=False)
    for name, frame in (("trades", trades), ("daily_equity", equity)):
        frame.to_parquet(output / f"{name}.parquet", index=False)


def _check_ranking_settings(settings):
    floor = settings["duration_floor_sessions"]
    if type(floor) is not int or floor < 1:
        raise ValueError("sequence.ranking.duration_floor_sessions must be a positive integer.")
    sizes = settings["training_sample_sizes"]
    if (not isinstance(sizes, list) or not sizes or not all(type(size) is int and size > 0 for size in sizes)
            or len(set(sizes)) != len(sizes)):
        raise ValueError("Provide distinct positive monthly training sample sizes for Step 07.")
    for name in ("liquid_candidates_only", "guard_bounded_only"):
        if type(settings[name]) is not bool:
            raise ValueError(f"sequence.ranking.{name} must be true or false.")
    for name in ("max_position_fraction", "max_reserved_fraction", "min_fill_probability",
                 "min_exit_probability", "validation_max_marked_drawdown"):
        if not 0 < settings[name] <= 1:
            raise ValueError(f"sequence.ranking.{name} must be in (0, 1].")
    if settings["max_position_fraction"] > settings["max_reserved_fraction"]:
        raise ValueError("The per-position fraction cannot exceed the account reserve fraction.")
    grid = settings["validation_hurdles_bps"]
    if not grid or len(set(grid)) != len(grid) or not all(0 <= value < np.inf for value in grid):
        raise ValueError("Provide distinct, finite nonnegative trade-ranking hurdles in basis points.")
    if not 0 < settings["rank_weight"] < np.inf or not 0 < settings["rank_scale_bps"] < np.inf:
        raise ValueError("Provide a positive loss weight and scale for rank training.")
    for account in ("one_position", "portfolio"):
        value = settings["validation_minimum_fills"][account]
        if type(value) is not int or value < 1:
            raise ValueError(f"The minimum fill count for {account} must be a positive integer.")


# Reserve disjoint validation intervals after checkpoint and calibration selection.
def _robust_validation_folds(inputs, period, count):
    sessions = inputs.sessions[(inputs.sessions >= period[0]) & (inputs.sessions <= period[1])]
    folds = {}
    for index, chunk in enumerate(np.array_split(np.arange(len(sessions)), count), 1):
        if not len(chunk):
            raise ValueError("The Step 07 validation period has too few sessions for the requested folds.")
        interval = sessions[chunk[0]], sessions[chunk[-1]]
        if not len(inputs.eligible_dates(interval)):
            raise ValueError("A Step 07 validation fold has no complete holding windows. Extend validation or use fewer folds.")
        folds[f"fold_{index}"] = interval
    return folds


def _robust_settings(settings, max_position_capital):
    effective = dict(settings)
    caps = effective["capital_caps"]
    if (not isinstance(caps, list) or len(caps) < 2
            or not all(type(cap) is int and 0 < cap <= max_position_capital for cap in caps)
            or len(set(caps)) != len(caps)):
        raise ValueError("Provide at least two distinct positive whole-dollar caps within max_position_capital.")
    effective["capital_caps"] = sorted(caps)
    size = effective["training_sample_size"]
    if type(size) is not int or size < 1:
        raise ValueError("sequence.robustness.training_sample_size must be a positive integer.")
    count = effective["validation_folds"]
    if type(count) is not int or count < 2:
        raise ValueError("Step 07 needs at least two validation folds.")
    for account in ("one_position", "portfolio"):
        minimum = effective["minimum_fills_per_fold"][account]
        if type(minimum) is not int or minimum < 1:
            raise ValueError(f"Use a positive minimum fill count for {account}.")
    if not 0 < effective["huber_delta"] < np.inf:
        raise ValueError("Step 07 huber_delta must be finite and positive.")
    if not 0 < effective["maximum_fold_drawdown"] <= 1:
        raise ValueError("Step 07 maximum_fold_drawdown must be in (0, 1].")
    return effective


def _robust_arms(model_names, caps):
    arms, metadata = {}, []
    for name, fitted_name in model_names.items():
        architecture, features, loss = name.split("_")
        for cap in caps:
            key = f"{name}_cap_{cap}"
            arms[key] = (fitted_name, "capital_time", False)
            metadata.append({"method": key, "architecture": architecture, "features": features,
                             "return_loss": loss, "capital_cap": cap})
    return arms, pd.DataFrame(metadata)


# Quantify concentration while retaining every trade in the actual replay.
def _robust_summary(summary, trades, equity, initial_cash):
    keys = ACCOUNT_KEYS
    filled = trades.loc[trades.entry_status.eq("filled")]
    winners = filled.loc[filled.pnl.gt(0)].sort_values(["pnl", "candidate_id"], ascending=[False, True])
    one = winners.drop_duplicates(keys)[[*keys, "candidate_id", "pnl"]].rename(
        columns={"candidate_id": "top_trade_id", "pnl": "top_trade_pnl"})
    issuer_pnl = filled.groupby([*keys, "issuer_id"], as_index=False).pnl.sum()
    issuers = issuer_pnl.loc[issuer_pnl.pnl.gt(0)].sort_values(["pnl", "issuer_id"], ascending=[False, True])
    leader = issuers.drop_duplicates(keys).rename(columns={"pnl": "top_issuer_pnl", "issuer_id": "top_issuer_id"})
    maximum = filled.groupby(keys, as_index=False).capital.max().rename(columns={"capital": "max_opening_capital"})
    summary = (summary.merge(one, on=keys, how="left", validate="one_to_one")
               .merge(leader, on=keys, how="left", validate="one_to_one")
               .merge(maximum, on=keys, how="left", validate="one_to_one"))
    for size in ("trade", "issuer"):
        gross = f"top_{size}_pnl"
        summary[gross] = summary[gross].fillna(0.)
        summary[f"pnl_excluding_top_{size}"] = summary.net_pnl - summary[gross]
    summary["max_opening_capital"] = summary.max_opening_capital.fillna(0.)
    summary["top_issuer_id"] = summary.top_issuer_id.astype("Int64")
    risks = []
    for key, rows in equity.groupby(keys):
        marked = rows.sort_values("date").marked_equity.to_numpy()
        start = np.r_[initial_cash, marked[:-1]]
        sharpe = np.nan
        if len(marked) > 1 and (start > 0.).all():
            returns = marked / start - 1.
            volatility = returns.std(ddof=1)
            if volatility > 0:
                sharpe = np.sqrt(252) * returns.mean() / volatility
        risks.append({**dict(zip(keys, key)), "annualized_sharpe": sharpe})
    return summary.merge(pd.DataFrame(risks), on=keys, validate="one_to_one")


def _robust_reports(inputs, books, metadata):
    trades, equity, summary, _, _ = _ranking_reports(inputs, books)
    return _capital_summary(inputs, summary, trades, equity, metadata)


def _capital_summary(inputs, summary, trades, equity, metadata):
    summary = _robust_summary(summary, trades, equity, inputs.benchmark["initial_cash"])
    summary = summary.merge(metadata, on="method", validate="many_to_one")
    if summary.max_opening_capital.gt(summary.capital_cap + 1e-9).any():
        raise ValueError("A filled trade exceeded its opening-capital cap.")
    return summary


# A configuration must qualify in every fold. Carry its choice into the historical and final tests.
def _robust_selection(results, metadata, settings):
    keys = ACCOUNT_KEYS
    realized = results.groupby(keys, as_index=False).agg(
        folds=("fold", "size"), median_return=("net_return", "median"), worst_fold_return=("net_return", "min"),
        profitable_folds=("net_return", lambda values: int(values.gt(0.).sum())),
        minimum_fills=("fills", "min"), worst_marked_drawdown=("max_marked_drawdown", "min"),
        median_pnl_excluding_top_issuer=("pnl_excluding_top_issuer", "median"),
        median_pnl_excluding_top_trade=("pnl_excluding_top_trade", "median"),
    ).merge(metadata, on="method", validate="many_to_one")
    realized["qualified"] = (
        realized.folds.eq(settings["validation_folds"])
        & realized.minimum_fills.ge(realized.policy.map(settings["minimum_fills_per_fold"]))
        & realized.worst_marked_drawdown.ge(-settings["maximum_fold_drawdown"])
        & realized.median_return.gt(0.)
    )
    realized = realized.sort_values(
        ["policy", "median_return", "worst_fold_return", "median_pnl_excluding_top_issuer",
         "capital_cap", "method", "horizon"], ascending=[True, False, False, False, True, True, True]).reset_index(drop=True)
    selected = realized.loc[realized.qualified].drop_duplicates("policy")
    realized["selected"] = realized.index.isin(selected.index)
    return realized


def _save_robust_test(output, reports, selection, inputs, block_weeks):
    summary, annual, trades, equity = reports
    keys = ACCOUNT_KEYS
    chosen = selection.loc[selection.selected, keys].assign(selected_on_validation=True)
    summary = summary.merge(chosen, on=keys, how="left", validate="one_to_one")
    summary["selected_on_validation"] = summary.selected_on_validation.eq(True)
    selected = summary.loc[summary.selected_on_validation].copy()
    cash_accounts = sorted(set(summary.policy) - set(selected.policy))
    cash = pd.DataFrame([{"method": "cash", "horizon": "cash", "policy": account, "net_return": 0.,
                          "net_pnl": 0., "orders": 0, "fills": 0, "max_marked_drawdown": 0.,
                          "selected_on_validation": True} for account in cash_accounts])
    if not cash.empty:
        selected = pd.concat([selected, cash], ignore_index=True)
    meta = summary[["method", "architecture", "features", "return_loss", "capital_cap"]].drop_duplicates()
    caps = sorted(meta.capital_cap.unique())
    comparisons = []
    for arch in RANKING_ARCHITECTURES:
        for group in RANKING_FEATURE_GROUPS:
            comparisons.extend((f"{arch}_{group}_huber_cap_{cap}", f"{arch}_{group}_squared_cap_{cap}") for cap in caps)
    for arch, group, loss in meta[["architecture", "features", "return_loss"]].drop_duplicates().itertuples(index=False):
        comparisons.extend((f"{arch}_{group}_{loss}_cap_{cap}", f"{arch}_{group}_{loss}_cap_{caps[-1]}")
                           for cap in caps[:-1])
    paired = _paired_sequence_results(
        inputs, equity.assign(realized_equity=equity.marked_equity), comparisons, block_weeks)
    output.mkdir(parents=True)
    for name, frame in (("summary", summary), ("selected_accounts", selected), ("annual_returns", annual),
                        ("paired_effects", paired), ("strategy_contributions", _strategy_contributions(trades))):
        frame.to_csv(output / f"{name}.csv", index=False)
    for name, frame in (("trades", trades), ("daily_equity", equity)):
        frame.to_parquet(output / f"{name}.parquet", index=False)


# Select the ranking and capital policies on validation, then replay their arms together.
def _run_ranking_study(inputs, history, device, robustness, block_weeks, output):
    settings = inputs.settings
    fit_window, policy_window = _ranking_validation_periods(inputs)
    folds = _robust_validation_folds(inputs, policy_window, robustness["validation_folds"])
    ranking_directory = output / "ranking"
    ranking_directory.mkdir()
    robustness_directory = output / "robustness"
    robustness_directory.mkdir()
    full_validation = inputs.periods["validation"]
    inputs.periods["validation"] = fit_window
    models, calibration, trials = _fit_ranking_models(inputs, history, device, settings, robustness, ranking_directory)
    inputs.periods["validation"] = full_validation

    logger.info("Comparing ranking models, training samples, and capital limits on validation.")
    curve_models = {name: models[name] for name in trials.method}
    size, eligible = _select_ranking_sample(
        inputs, history, curve_models, calibration, trials, policy_window, settings, ranking_directory)
    reference = _ranking_trial_name("tcn", "value", "market", size)
    hurdles_by_account, validation = _select_ranking_hurdles(
        inputs, history, models, calibration, reference, policy_window, settings)
    validation.to_csv(ranking_directory / "policy_validation.csv", index=False)
    ranking_arms = {_ranking_arm_name(architecture, name, group):
                    (_ranking_trial_name(architecture, objective, group, size), score, guarded)
                    for architecture in RANKING_ARCHITECTURES
                    for name, (objective, score, guarded) in RANKING_ARMS.items() for group in RANKING_FEATURE_GROUPS}
    hurdles = {(name, account): np.inf if value is None else value / 10000.
               for name, (_, _, guarded) in ranking_arms.items() if guarded for account, value in hurdles_by_account.items()}

    cap_size = robustness["training_sample_size"]
    cap_models = {f"{arch}_{group}_{loss}": _ranking_trial_name(arch, kind, group, cap_size)
                  for arch in RANKING_ARCHITECTURES for group in RANKING_FEATURE_GROUPS
                  for loss, kind in (("squared", "rank"), ("huber", "rank_huber"))}
    capital_arms, metadata = _robust_arms(cap_models, robustness["capital_caps"])
    caps = metadata.set_index("method").capital_cap.to_dict()
    capital_models = {name: models[name] for name in cap_models.values()}
    modes = ("variable", *map(str, inputs.horizons))
    fold_results = []
    for name, period in folds.items():
        logger.info("Replaying the ranking study for %s (%s through %s).", name, period[0].date(), period[1].date())
        books, _, _ = _ranking_replay(inputs, history, capital_models, calibration, period, capital_arms, modes, {},
                                      settings, measure=False, capital_caps=caps, progress_label=f"Step 07 validation {name}")
        fold_results.append(_robust_reports(inputs, books, metadata).assign(fold=name, start=period[0], end=period[1]))
        del books
    fold_summary = pd.concat(fold_results, ignore_index=True)
    fold_summary.to_csv(robustness_directory / "validation_folds.csv", index=False)
    selection = _robust_selection(fold_summary, metadata, robustness)
    selection.to_csv(robustness_directory / "validation_selection.csv", index=False)

    arms = {**ranking_arms, **capital_arms}
    test_models = {name: models[name] for name in dict.fromkeys(name for name, _, _ in arms.values())}
    for split in ("historical_test", "final_test"):
        if split not in inputs.periods:
            continue
        logger.info("Replaying ranking and capital comparisons for %s.", split)
        books, coverage, diagnostics = _ranking_replay(
            inputs, history, test_models, calibration, inputs.periods[split], arms, modes, hurdles, settings,
            measure=True, capital_caps=caps, progress_label=f"Step 07 {split}")
        trades, equity, summary, annual, marks = _ranking_reports(inputs, books)
        del books
        destination = output / split
        destination.mkdir()
        coverage.to_csv(destination / "candidate_coverage.csv", index=False)
        scope = pd.MultiIndex.from_product([inputs.strategies, inputs.horizons], names=SCENARIO_KEYS)
        totals = coverage.groupby(SCENARIO_KEYS)[["scored", "liquid", "liquid_and_bounded"]].sum()
        totals.reindex(scope, fill_value=0).reset_index().to_csv(destination / "scope_coverage.csv", index=False)
        diagnostics.report().to_csv(destination / "forecast_calibration.csv", index=False)
        marks.to_parquet(destination / "open_position_marks.parquet", index=False)
        _save_ranking_results(
            destination / "ranking", inputs, trades.loc[trades.method.isin(ranking_arms)],
            equity.loc[equity.method.isin(ranking_arms)], summary.loc[summary.method.isin(ranking_arms)],
            annual.loc[annual.method.isin(ranking_arms)], block_weeks)
        cap_trades = trades.loc[trades.method.isin(capital_arms)]
        cap_equity = equity.loc[equity.method.isin(capital_arms)]
        cap_summary = _capital_summary(inputs, summary.loc[summary.method.isin(capital_arms)], cap_trades, cap_equity, metadata)
        _save_robust_test(
            destination / "robustness",
            (cap_summary, annual.loc[annual.method.isin(capital_arms)], cap_trades, cap_equity),
            selection, inputs, block_weeks)
    chosen = selection.loc[selection.selected].set_index("policy")
    return {
        "selected_ranking_sample_size": size, "ranking_sample_meets_validation_limits": eligible,
        "ranking_hurdles_bps": hurdles_by_account, "ranking_arms": ranking_arms,
        "capital_training_sample_size": cap_size, "capital_arms": capital_arms,
        "selected_capital_accounts": {
            policy: chosen.loc[policy, ["method", "horizon"]].to_dict() if policy in chosen.index else None
            for policy in _ranking_accounts(inputs)
        },
        "validation_windows": {name: [date.date().isoformat() for date in period]
                               for name, period in {"checkpoint_and_calibration": fit_window,
                                                    "ranking_policy_selection": policy_window, **folds}.items()},
    }


def _fit_sequence_study(project_root, data, normalization, candidates, execution, benchmark, settings, *, execution_tools):
    """Fit the neural ranking study and save the training and validation artifacts."""
    root = Path(project_root).resolve()
    liquidity = _liquidity_settings(settings)
    robustness = _robust_settings(settings["robustness"], settings["max_position_capital"])
    effective = {**settings, **liquidity, **settings["ranking"], "holding_sessions": settings["holding_sessions"]}
    _check_ranking_settings(effective)
    effective["training_sample_sizes"] = sorted(effective["training_sample_sizes"])
    effective["train_per_strategy_horizon_month"] = max(*effective["training_sample_sizes"], robustness["training_sample_size"])
    inputs = SequenceInputs(root, data, normalization, candidates, execution, benchmark, effective, execution_tools)
    device = settings["device"]
    if device not in {"auto", "cpu", "cuda"}:
        raise ValueError("Use auto, cpu, or cuda for sequence.device.")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable to this PyTorch installation. Select sequence.device=cpu.")
    torch.set_num_threads(benchmark["neural_threads"])
    logger.info("Loading histories for %s strategies and %s holding windows.", len(inputs.strategies), len(inputs.horizons))
    history = SequenceHistory(inputs)
    extraction = json.loads((root / inputs.normalized["extraction_manifest"]).read_text(encoding="utf-8"))
    block_weeks = max(4, int(np.ceil(extraction["option_history_days"] / 7)))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output = (root / "outputs" / "shared" / "model_experiments" / data["run_id"] / settings["dataset_name"]
              / f"{stamp}_{uuid4().hex[:8]}")
    output.mkdir(parents=True, exist_ok=False)
    ranking = _run_ranking_study(inputs, history, device, robustness, block_weeks, output)
    manifest = {
        "schema_version": 3, "settings": settings, "benchmark_settings": benchmark, "device": device,
        "inputs_sha256": inputs.provenance, "execution": inputs.execution, "strategies": inputs.strategies,
        "holding_sessions": inputs.horizons, "periods": {name: [date.date().isoformat() for date in period]
                                                         for name, period in inputs.periods.items()},
        "bootstrap_block_weeks": block_weeks, "ranking": ranking,
    }
    path = output / "sequence_models.json"
    write_json(path, manifest)
    return path


# Run both portfolio comparisons from one ranking fit. A replay-only run points to the fit so
# readers can find its training metadata without duplicating it in every output folder.
def run_sequence_models(project_root, data, normalization, candidates, execution, benchmark, settings, *, execution_tools):
    root = Path(project_root).resolve()
    ranking_settings = {name: value for name, value in settings.items() if name != "portfolio"}
    portfolio = settings.get("portfolio")
    if portfolio is None:
        return _fit_sequence_study(root, data, normalization, candidates, execution, benchmark, ranking_settings,
                                   execution_tools=execution_tools)

    requested = portfolio["source_run"]
    if requested is None:
        if any(ranking_settings["ranking"][field] for field in ("guard_bounded_only", "liquid_candidates_only")):
            raise ValueError("Fit the portfolio comparison with both ranking candidate filters disabled.")
        artifact = _fit_sequence_study(root, data, normalization, candidates, execution, benchmark, ranking_settings,
                                       execution_tools=execution_tools)
        source = output = artifact.parent
    else:
        for name in (data["run_id"], settings["dataset_name"], requested):
            if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", name):
                raise ValueError("Use a Step 7 run folder name or null for sequence.portfolio.source_run.")
        directory = root / "outputs/shared/model_experiments" / data["run_id"] / settings["dataset_name"]
        source = directory / requested
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        output = directory / f"{stamp}_{uuid4().hex[:8]}"
        artifact = output / "sequence_models.json"

    source_manifest = source / "sequence_models.json"
    required = [source_manifest, source / "ranking/training_labels.parquet", source / "ranking/fit_validation.csv",
                source / "historical_test/ranking/summary.csv"]
    if not all(path.is_file() for path in required):
        raise FileNotFoundError(f"Missing completed ranking artifacts in {source}. Set sequence.portfolio.source_run to null to fit.")
    manifest = json.loads(source_manifest.read_text(encoding="utf-8"))
    engine = run_path(str(Path(__file__).with_name("_sequence_portfolio.py")))
    report = engine["run_portfolio_comparison"](root, data, normalization, candidates, execution, benchmark, portfolio,
                                                source, manifest, output / "portfolio", execution_tools,
                                                SimpleNamespace(**globals()))
    if source != output:
        manifest = {"schema_version": 4, "inputs_sha256": manifest["inputs_sha256"]}
    manifest["portfolio"] = report
    write_json(artifact, manifest)
    return artifact
