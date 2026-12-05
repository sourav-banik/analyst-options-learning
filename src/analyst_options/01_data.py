"""Acquire the final project's raw data and record its coverage and provenance."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from datetime import date, datetime, timedelta, timezone
from hashlib import sha256
from io import BytesIO
import json
from logging import getLogger
import os
from pathlib import Path
import re
from runpy import run_path
from shutil import rmtree
from urllib.request import urlopen
from uuid import uuid4

from filelock import FileLock
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


logger = getLogger("analyst_options.data")
artifacts = run_path(str(Path(__file__).with_name("_artifacts.py")))


# Keep the source columns and date conventions used by the pilot extract.
LINK_QUERIES = (
    ("ibes", "ibes_crsp_links", """
        SELECT ticker,permno,ncusip,sdate,edate,score
        FROM wrdsapps_link_crsp_ibes.ibcrsphist
        WHERE score<=%(score)s AND sdate<=%(end)s
          AND coalesce(edate,'9999-12-31'::date)>=%(warmup)s
    """, ["sdate", "edate"]),
    ("optionmetrics", "optionmetrics_crsp_links", """
        SELECT secid,permno,sdate,edate,score
        FROM wrdsapps_link_crsp_optionm.opcrsphist
        WHERE score<=%(score)s AND sdate<=%(end)s
          AND coalesce(edate,'9999-12-31'::date)>=%(start)s
    """, ["sdate", "edate"]),
)

LEGACY_CRSP_QUERIES = (
    ("crsp", "daily_stocks", """
        SELECT permno,permco,date,prc,ret,retx,vol,shrout,cfacpr,cfacshr,bid,ask
        FROM crsp_a_stock.dsf WHERE permno IN %(permnos)s
          AND date BETWEEN %(warmup)s AND %(end)s
    """, ["date"]),
    ("crsp", "stock_names", """
        SELECT permno,permco,namedt,nameendt,ticker,comnam,ncusip,shrcd,exchcd
        FROM crsp_a_stock.dsenames WHERE permno IN %(permnos)s
          AND namedt<=%(end)s AND coalesce(nameendt,'9999-12-31'::date)>=%(warmup)s
    """, ["namedt", "nameendt"]),
    ("crsp", "corporate_events", """
        SELECT permno,permco,date,event,distcd,divamt,facpr,facshr,dclrdt,paydt,acperm,accomp
        FROM crsp_a_stock.dse WHERE permno IN %(permnos)s
          AND date BETWEEN %(warmup)s AND %(end)s AND event='DIST'
    """, ["date", "dclrdt", "paydt"]),
    ("crsp", "delistings", """
        SELECT permno,permco,dlstdt,dlstcd,dlret,dlretx,dlprc,nwperm,nwcomp
        FROM crsp_a_stock.dsedelist WHERE permno IN %(permnos)s
          AND dlstdt BETWEEN %(start)s AND %(end)s
    """, ["dlstdt"]),
)

CIZ_QUERIES = (
    ("crsp", "ciz_daily_stocks", """
        SELECT permno,permco,dlycaldt AS date,
               CASE WHEN dlyprcflg='BA' THEN -dlyprc ELSE dlyprc END AS prc,
               dlyret AS ret,dlyretx AS retx,dlyvol AS vol,shrout,
               dlycumfacpr AS cfacpr,dlycumfacshr AS cfacshr,dlybid AS bid,dlyask AS ask
        FROM crsp_a_stock.dsf_v2 WHERE permno IN %(permnos)s
          AND dlycaldt BETWEEN %(ciz_start)s AND %(ciz_end)s
    """, ["date"]),
    ("crsp", "ciz_stock_names", """
        SELECT permno,permco,greatest(secinfostartdt,%(ciz_start)s::date) AS namedt,
               secinfoenddt AS nameendt,ticker,issuernm AS comnam,cusip AS ncusip
        FROM crsp_a_stock.stksecurityinfohist
        WHERE permno IN %(permnos)s AND secinfostartdt<=%(ciz_end)s
          AND coalesce(secinfoenddt,'9999-12-31'::date)>=%(ciz_start)s
    """, ["namedt", "nameendt"]),
    ("crsp", "ciz_corporate_events", """
        SELECT d.permno,n.permco,disexdt AS date,'DIST' AS event,
               disdivamt AS divamt,disfacpr AS facpr,disfacshr AS facshr,
               disdeclaredt AS dclrdt,dispaydt AS paydt,dispermno AS acperm,dispermco AS accomp,
               (disordinaryflg='Y' AND distype='CD' AND dispaymenttype='USD') AS ciz_ordinary_cash
        FROM crsp_a_stock.stkdistributions d
        LEFT JOIN crsp_a_stock.dsf_v2 n ON n.permno=d.permno AND n.dlycaldt=d.disexdt
        WHERE d.permno IN %(permnos)s AND disexdt BETWEEN %(ciz_start)s AND %(ciz_end)s
    """, ["date", "dclrdt", "paydt"]),
    ("crsp", "ciz_delistings", """
        SELECT permno,delistingdt AS dlstdt,delpermno AS nwperm,delpermco AS nwcomp,
               deldtprc AS dlprc,delamtdt AS dlpdt,delret AS dlret
        FROM crsp_a_stock.stkdelists
        WHERE permno IN %(permnos)s AND delistingdt BETWEEN %(ciz_start)s AND %(ciz_end)s
    """, ["dlstdt", "dlpdt"]),
)

IBES_QUERIES = (
    ("ibes", "eps_forecasts", """
        SELECT ticker,estimator,analys,fpedats,fpi,measure,value,anndats,anntims,
               actdats,acttims,revdats,revtims,report_curr,pdf
        FROM ibes.detu_epsus WHERE ticker IN %(tickers)s
          AND measure='EPS' AND fpi=%(fpi)s AND report_curr='USD'
          AND anndats BETWEEN %(warmup)s AND %(end)s
    """, ["fpedats", "anndats", "actdats", "revdats"]),
    ("ibes", "eps_actuals", """
        SELECT ticker,pends,measure,pdicity,value,anndats,anntims,actdats,acttims,curr_act
        FROM ibes.actu_epsus WHERE ticker IN %(tickers)s
          AND measure='EPS' AND pdicity=%(periodicity)s AND curr_act='USD'
          AND anndats BETWEEN %(warmup)s AND %(end)s
    """, ["pends", "anndats", "actdats"]),
)

DISTRIBUTIONS_QUERY = ("optionmetrics", "optionmetrics_distributions", """
    SELECT secid,record_date,ex_date,amount,adj_factor,declare_date,payment_date,
           link_secid,distr_type,currency,cancel_flag,liquid_flag
    FROM optionm_all.distrd WHERE secid IN %(secids)s
      AND ex_date BETWEEN %(start)s AND %(end)s
""", ["record_date", "ex_date", "declare_date", "payment_date"])

QUOTE_SQL = """
    SELECT secid,date,optionid,symbol,cp_flag,strike_price,exdate,last_date,
           best_bid,best_offer,impl_volatility,delta,gamma,vega,theta,
           volume,open_interest,contract_size,ss_flag,cfadj,am_settlement
    FROM optionm_all.opprcd{year}
    WHERE secid IN %(secids)s AND date BETWEEN %(start)s AND %(end)s
      AND exdate BETWEEN date AND date + %(max_dte)s
"""
QUOTE_DATES = ["date", "exdate", "last_date"]
QUOTE_DTYPES = {
    **dict.fromkeys(
        "secid optionid strike_price best_bid best_offer impl_volatility delta gamma vega theta "
        "volume open_interest contract_size cfadj am_settlement".split(), "Float64",
    ),
    **dict.fromkeys(("symbol", "cp_flag", "ss_flag"), "string"),
}

FIELD_SQL = """
    SELECT n.nspname || '.' || c.relname AS source,a.attname AS field,
           format_type(a.atttypid,a.atttypmod) AS data_type,
           col_description(c.oid,a.attnum) AS definition,
           has_table_privilege(c.oid,'SELECT') AS readable
    FROM pg_attribute a JOIN pg_class c ON c.oid=a.attrelid
    JOIN pg_namespace n ON n.oid=c.relnamespace
    WHERE a.attnum>0 AND NOT a.attisdropped
      AND (n.nspname || '.' || c.relname) IN %(tables)s
    ORDER BY source,a.attnum
"""

UNIVERSE_SQL = """
    WITH eligible AS (
        SELECT DISTINCT s.permno,s.permco,n.ticker AS stock_ticker,n.comnam,
               abs(s.prc) AS selection_price,abs(s.prc)*s.shrout AS market_cap_thousands,
               i.ticker AS ibes_ticker,o.secid
        FROM crsp_a_stock.dsf s
        JOIN crsp_a_stock.dsenames n ON n.permno=s.permno
          AND s.date BETWEEN n.namedt AND coalesce(n.nameendt,'9999-12-31'::date)
        JOIN wrdsapps_link_crsp_ibes.ibcrsphist i ON i.permno=s.permno AND i.score<=%(score)s
          AND s.date BETWEEN i.sdate AND coalesce(i.edate,'9999-12-31'::date)
        JOIN wrdsapps_link_crsp_optionm.opcrsphist o ON o.permno=s.permno AND o.score<=%(score)s
          AND s.date BETWEEN o.sdate AND coalesce(o.edate,'9999-12-31'::date)
        WHERE s.date=%(selection)s AND n.shrcd IN (10,11) AND n.exchcd IN (1,2,3)
          AND EXISTS (
              SELECT 1 FROM ibes.detu_epsus d WHERE d.ticker=i.ticker
                AND d.measure='EPS' AND d.fpi=%(fpi)s AND d.report_curr='USD'
                AND d.anndats>=%(warmup)s AND d.anndats<%(selection)s AND d.actdats<%(selection)s
          )
          AND EXISTS (
              SELECT 1 FROM optionm_all.opprcd{year} p WHERE p.secid=o.secid AND p.date=s.date
          )
    ), unambiguous AS (
        SELECT permno FROM eligible GROUP BY permno HAVING count(*)=1
    ), ranked AS (
        SELECT e.*,row_number() OVER (
            PARTITION BY permco ORDER BY market_cap_thousands DESC NULLS LAST,e.permno
        ) AS issuer_rank FROM eligible e JOIN unambiguous u USING (permno)
    )
    SELECT * FROM ranked WHERE issuer_rank=1
    ORDER BY market_cap_thousands DESC NULLS LAST,permno LIMIT %(n)s
"""


# Resolve the extract scope before publishing data. Reuse the saved issuer IDs and dates.
def _periodicity(horizon):
    for name, codes in {"ANN": "12345EFGHI", "QTR": "6789NOPQ", "SAN": "ABCD"}.items():
        if len(horizon) == 1 and horizon in codes:
            return name
    raise ValueError(f"Unsupported I/B/E/S forecast horizon {horizon!r}.")


def _validate_universe(members, settings, anchors, requested_end):
    for column in ("member_from", "member_through"):
        members[column] = pd.to_datetime(members[column]).dt.normalize()
    for column in ("permno", "permco", "secid"):
        members[column] = members[column].astype("Int64")

    keys = ["member_from", "member_through", "permno", "permco", "secid"]
    if members.empty or members[keys].isna().any().any() or members.member_from.gt(members.member_through).any():
        raise ValueError("The universe source needs valid identifiers and membership dates.")
    cohorts = members.groupby(["member_from", "member_through"], sort=True)["permco"]
    if (not cohorts.size().eq(settings["issuers_per_cohort"]).all()
            or not cohorts.nunique().eq(cohorts.size()).all()
            or members.duplicated(["member_from", "permno"]).any()):
        raise ValueError("The universe source needs the configured number of unique issuers in each cohort.")
    periods = cohorts.size().index.to_list()
    gaps = any(next_low != high + timedelta(days=1) for (_, high), (next_low, _) in zip(periods, periods[1:]))
    if "universe_rebalance_dates" in settings:
        matches_anchors = len(periods) == len(anchors) and all(
            anchor <= low.date() <= anchor + timedelta(days=7)
            for anchor, (low, _) in zip(anchors, periods)
        )
    else:
        matches_anchors = anchors[0] <= periods[0][0].date() <= anchors[0] + timedelta(days=7)
    if gaps or not matches_anchors or requested_end < periods[-1][0].date():
        raise ValueError("The saved cohort dates do not match the requested sample period.")
    return members.sort_values(["member_from", "baseline_member", "market_cap_thousands", "permno"],
                               ascending=[True, False, False, True]).reset_index(drop=True)


def _select_universe(db, settings, anchors, requested_end):
    # Rank eligible securities using only forecasts and links visible at each selection date.
    sessions = []
    for anchor in anchors:
        last = min(anchor + timedelta(days=7), requested_end)
        session = db.raw_sql("""
            SELECT min(date) AS date FROM crsp_a_stock.dsf WHERE date BETWEEN %(start)s AND %(end)s
        """, params={"start": anchor.isoformat(), "end": last.isoformat()}).at[0, "date"]
        if pd.isna(session):
            raise ValueError(f"No CRSP legacy trading session found near universe anchor {anchor}.")
        sessions.append(pd.Timestamp(session).date())
    if sessions != sorted(set(sessions)):
        raise ValueError("Universe anchors must resolve to distinct trading sessions.")

    cohorts = []
    limits = [session - timedelta(days=1) for session in sessions[1:]] + [requested_end]
    for session, last in zip(sessions, limits):
        params = {
            "selection": session.isoformat(),
            "warmup": (session - timedelta(days=settings["analyst_lookback_days"])).isoformat(),
            "n": settings["issuers_per_cohort"],
            "score": settings["max_link_score"],
            "fpi": settings["forecast_horizon"],
        }
        issuers = db.raw_sql(UNIVERSE_SQL.format(year=session.year), params=params)
        if len(issuers) != params["n"]:
            raise ValueError(f"{session} yielded {len(issuers)} eligible issuers. Expected {params['n']}.")
        cohorts.append(issuers.assign(member_from=pd.Timestamp(session),
                                      member_through=pd.Timestamp(last), baseline_member=False))
    return pd.concat(cohorts, ignore_index=True)


def _universe(path, settings, anchors, requested_end, get_db, *, allow_selection):
    path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(path.with_suffix(path.suffix + ".lock"), timeout=0):
        if path.is_file():
            payload = path.read_bytes()
            members = _validate_universe(pd.read_parquet(BytesIO(payload)), settings, anchors, requested_end)
        else:
            if not allow_selection:
                raise FileNotFoundError(f"Restore {path} to resume this run, or choose a new data.run_id.")
            members = _validate_universe(_select_universe(get_db(), settings, anchors, requested_end),
                                         settings, anchors, requested_end)
            _write_parquet(path, members)
            payload = path.read_bytes()
            logger.info("Saved %s dated universe memberships to %s.", len(members), path.name)
    return members, sha256(payload).hexdigest()


def _connect_wrds(root, settings):
    import wrds
    from dotenv import load_dotenv

    load_dotenv(root / ".env", override=False)
    username = os.getenv("WRDS_USERNAME") or os.getenv("PGUSER")
    passfiles = ([Path(os.environ["PGPASSFILE"])] if os.getenv("PGPASSFILE") else
                 [Path(os.getenv("APPDATA", "")) / "postgresql/pgpass.conf", Path.home() / ".pgpass"])
    for path in passfiles:
        if username or not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.lstrip().startswith("#"):
                continue
            fields = re.split(r"(?<!\\):", line)
            if (len(fields) == 5 and fields[0] in (settings["host"], "*")
                    and fields[1] in (str(settings["port"]), "*")
                    and fields[2] in (settings["database"], "*") and fields[3] != "*"):
                username = fields[3]
                break
    return wrds.Connection(
        wrds_username=username or input("WRDS username: ").strip(),
        wrds_hostname=settings["host"], wrds_port=settings["port"], wrds_dbname=settings["database"],
        wrds_connect_args={"sslmode": "require", "connect_timeout": settings["connect_timeout_seconds"],
                           "options": f"-c statement_timeout={1000 * settings['statement_timeout_seconds']}"},
    )


def _wrds_coverage(db, start, requested_end):
    candidates = tuple(f"opprcd{year}" for year in range(start.year, requested_end.year + 1))
    found = db.raw_sql("""
        SELECT tablename FROM pg_tables
        WHERE schemaname='optionm_all' AND tablename IN %(names)s
    """, params={"names": candidates})
    years = sorted(int(name[-4:]) for name in found["tablename"])
    if not years or years != list(range(start.year, years[-1] + 1)):
        raise ValueError("OptionMetrics needs contiguous annual tables from the requested start.")

    end_dates = {}
    for year in reversed(years):
        last = db.raw_sql(f"SELECT max(date) AS date FROM optionm_all.opprcd{year}").at[0, "date"]
        if pd.notna(last):
            end_dates["optionmetrics"] = pd.Timestamp(last).date()
            break
    if "optionmetrics" not in end_dates:
        raise ValueError("The requested OptionMetrics tables contain no quotes.")

    sources = {
        "crsp_legacy": ("crsp_a_stock.dsf", "date"),
        "crsp_ciz": ("crsp_a_stock.dsf_v2", "dlycaldt"),
        "ibes_forecasts": ("ibes.detu_epsus", "anndats"),
        "ibes_actuals": ("ibes.actu_epsus", "anndats"),
    }
    for name, (table, column) in sources.items():
        last = db.raw_sql(f"SELECT max({column}) AS date FROM {table}").at[0, "date"]
        if pd.isna(last):
            raise ValueError(f"{table} contains no dated observations.")
        end_dates[name] = pd.Timestamp(last).date()
    return end_dates


# Publish files by rename after writing finishes. Reuse identical bytes so a cached extract
# keeps the same fingerprint when later stages resume from it.
def _write_bytes(path, contents):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and path.read_bytes() == contents:
        return
    with artifacts["atomic_output"](path) as pending:
        pending.write_bytes(contents)


def _write_json(path, contents):
    _write_bytes(path, (json.dumps(contents, indent=2) + "\n").encode("utf-8"))


def _write_csv(path, frame):
    _write_bytes(path, frame.to_csv(index=False, date_format="%Y-%m-%d").encode("utf-8"))


def _write_universe_csv(path, membership):
    """Export one row per security with its latest identifiers and all membership periods."""
    snapshots = membership.sort_values("member_from")
    dates = snapshots["member_from"].dt.strftime("%Y-%m-%d").str.cat(
        snapshots["member_through"].dt.strftime("%Y-%m-%d"), sep=" to ",
    )
    periods = dates.groupby(snapshots["permno"]).agg(" | ".join)
    reference = snapshots.drop_duplicates("permno", keep="last").drop(columns=["member_from", "member_through"])
    reference["membership_periods"] = reference["permno"].map(periods)
    _write_csv(path, reference.sort_values("permno"))


def _parquet_rows(path):
    try:
        return pq.read_metadata(path).num_rows
    except (FileNotFoundError, pa.ArrowInvalid):
        return None


def _write_parquet(path, frame):
    path.parent.mkdir(parents=True, exist_ok=True)
    with artifacts["atomic_output"](path) as pending:
        frame.to_parquet(pending, index=False, compression="zstd")


def _pull_table(get_db, root, raw, query, params):
    source, name, sql, date_cols = query
    path = raw / source / f"{name}.parquet"
    rows = _parquet_rows(path)
    if rows is None:
        frame = get_db().raw_sql(sql, date_cols=date_cols, params=params)
        _write_parquet(path, frame)
        rows = len(frame)
        logger.debug("Downloaded %s with %s rows.", name, format(rows, ","))
    return {"name": name, "sql": sql.strip(), "params": params, "rows": rows,
            "files": [path.relative_to(root).as_posix()]}


def _market_file(root, raw, symbol, spec):
    path = raw / "market" / f"{symbol}.csv"
    cached = path.is_file()
    if cached:
        payload = path.read_bytes()
    else:
        with urlopen(spec["url"], timeout=30) as response:
            payload = response.read()
    column = spec["close_column"]
    frame = pd.read_csv(BytesIO(payload), usecols=["DATE", column])
    dates = pd.to_datetime(frame["DATE"], format="%m/%d/%Y")
    if dates.empty or dates.isna().any() or dates.duplicated().any() or not frame[column].gt(0).all():
        raise ValueError(f"{symbol.upper()} needs dated, unique, positive closing prices.")
    if not cached:
        _write_bytes(path, payload)
    return {"url": spec["url"], "path": path.relative_to(root).as_posix(),
            "through": dates.max().date().isoformat(), "sha256": sha256(payload).hexdigest()}


# Each quote month has its own query scope and part inventory. Requiring both lets the download
# restart individual months without duplicating data or mixing security coverage.
def _month_plan(month, membership, links, start, end, max_dte):
    low, high = max(start, month.start_time.date()), min(end, month.end_time.date())
    cohort = membership.loc[membership.member_from.le(pd.Timestamp(high))
                            & membership.member_through.ge(pd.Timestamp(low)), "permno"]
    ids = links.loc[links.permno.isin(cohort) & links.sdate.le(pd.Timestamp(high))
                    & (links.edate.isna() | links.edate.ge(pd.Timestamp(low))), "secid"].dropna()
    return {"start": low.isoformat(), "end": high.isoformat(),
            "secids": sorted({int(value) for value in ids}), "max_dte": max_dte}


def _completed_month(directory, params):
    record = artifacts["read_checkpoint"](directory / "_complete.json")
    if record is None or record.get("params") != params:
        return None
    try:
        chunks = sorted(directory.glob("*.parquet"))
        expected = record["parts"]
        if len(chunks) == len(expected) and all(
            path.name == part["name"] and path.stat().st_size == part["bytes"]
            and _parquet_rows(path) == part["rows"] for path, part in zip(chunks, expected)
        ) and record["rows"] == sum(part["rows"] for part in expected):
            return record
    except (FileNotFoundError, KeyError, TypeError):
        return None
    return None


def _quote_float(value, _cursor):
    return None if value is None else float(value.replace(",", "."))


def _quote_chunks(db, sql, params, chunk_rows):
    from psycopg2.extensions import FLOAT, new_type, register_type

    with db.engine.connect().execution_options(isolation_level="READ COMMITTED", stream_results=True) as connection:
        # Normalize comma decimals before the driver converts the returned floats.
        driver_connection = connection.connection.driver_connection
        casters = driver_connection.string_types
        previous = {oid: casters[oid] for oid in FLOAT.values if oid in casters}
        register_type(new_type(FLOAT.values, "QUOTE_FLOAT", _quote_float), driver_connection)
        try:
            yield from pd.read_sql_query(
                sql, connection, params={**params, "secids": tuple(params["secids"])},
                parse_dates=QUOTE_DATES, dtype=QUOTE_DTYPES, dtype_backend="numpy_nullable", chunksize=chunk_rows,
            )
        finally:
            for oid in FLOAT.values:
                casters.pop(oid, None)
            casters.update(previous)


def _download_month(db, root, destination, year, params, chunk_rows):
    sql = QUOTE_SQL.format(year=year).strip()
    parts = []
    staging_root = destination.parent.parent.resolve()
    staging = staging_root / f".download-{destination.name}-{uuid4().hex}"
    staging.mkdir()
    previous = staging / "previous"
    work = staging / "quotes"
    try:
        work.mkdir()
        if params["secids"]:
            for chunk in _quote_chunks(db, sql, params, chunk_rows):
                if chunk.empty:
                    continue
                path = work / f"part-{len(parts):04d}.parquet"
                chunk.to_parquet(path, index=False, compression="zstd")
                parts.append({"name": path.name, "bytes": path.stat().st_size, "rows": len(chunk)})
        record = {"name": f"options_{destination.name}", "sql": sql, "params": params,
                  "rows": sum(part["rows"] for part in parts), "parts": parts,
                  "files": [(destination / part["name"]).relative_to(root).as_posix() for part in parts]}
        _write_json(work / "_complete.json", record)

        artifacts["publish_partition"](work, destination)
    finally:
        if (not work.exists() or not previous.exists()) and staging.resolve().parent == staging_root:
            rmtree(staging)
    logger.debug("Downloaded %s with %s option observations.", destination.name, format(record["rows"], ","))
    return record


def _option_months(get_db, root, quotes, membership, links, start, end, settings):
    quotes.mkdir(parents=True, exist_ok=True)
    records, pending = {}, []
    for month in pd.period_range(start, end, freq="M"):
        label = month.strftime("%Y%m")
        destination = quotes / label
        params = _month_plan(month, membership, links, start, end, settings["option_history_days"])
        record = _completed_month(destination, params)
        if record is None:
            pending.append((destination, month.year, params))
        else:
            records[label] = record
    logger.info("Option quotes have %s complete months and %s months to download.", len(records), len(pending))
    if pending:
        db = get_db() if any(params["secids"] for _, _, params in pending) else None
        workers = settings["download_workers"]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for start_index in range(0, len(pending), workers):
                batch = pending[start_index:start_index + workers]
                futures = {
                    destination.name: pool.submit(_download_month, db, root, destination, year, params,
                                                  settings["option_chunk_rows"])
                    for destination, year, params in batch
                }
                for label, future in futures.items():
                    records[label] = future.result()
    return [records[label] for label in sorted(records)]


def _source_tables(start, end, has_ciz):
    tables = ["ibes.detu_epsus", "ibes.actu_epsus",
              "crsp_a_stock.dsf", "crsp_a_stock.dsenames", "crsp_a_stock.dse", "crsp_a_stock.dsedelist",
              "wrdsapps_link_crsp_ibes.ibcrsphist", "wrdsapps_link_crsp_optionm.opcrsphist", "optionm_all.distrd"]
    if has_ciz:
        tables.extend(f"crsp_a_stock.{name}" for name in
                      ("dsf_v2", "stksecurityinfohist", "stkdistributions", "stkdelists"))
    tables.extend(f"optionm_all.opprcd{year}" for year in range(start.year, end.year + 1))
    return tables


# Open a WRDS connection only after a missing table or partition is identified. The run lock
# covers the download plan as well as the files published under it.
def acquire_data(project_root, settings):
    """Download or resume the configured snapshot, and return its manifest path."""
    root = Path(project_root).resolve()
    run_id = settings["run_id"]
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", run_id):
        raise ValueError("Use lowercase letters, digits, underscores, or hyphens in data.run_id.")
    start, requested_end = map(date.fromisoformat, settings["sample_period"])
    if start > requested_end:
        raise ValueError("The requested data dates must be in chronological order.")
    anchors = [start, *map(date.fromisoformat, settings.get("universe_rebalance_dates", []))]
    if anchors != sorted(set(anchors)) or anchors[-1] > requested_end:
        raise ValueError("Universe rebalance dates must be distinct, increasing, and within the sample period.")
    for key in ("issuers_per_cohort", "analyst_lookback_days", "option_history_days",
                "option_chunk_rows", "download_workers"):
        if type(settings[key]) is not int or settings[key] < 1:
            raise ValueError(f"data.{key} must be a positive integer.")
    if type(settings["max_link_score"]) is not int or settings["max_link_score"] < 0:
        raise ValueError("data.max_link_score must be a nonnegative integer.")
    periodicity = _periodicity(settings["forecast_horizon"])

    raw = (root / "data/raw" / run_id).resolve()
    audit = (root / "outputs/shared/data_audits" / run_id).resolve()
    universe_path = (root / settings["universe_source"]).resolve()
    if not all(path.is_relative_to(root) for path in (raw, audit, universe_path)):
        raise ValueError("The raw data, audit, and universe paths must be inside the project.")
    audit.mkdir(parents=True, exist_ok=True)
    with FileLock(audit / ".download.lock", timeout=0), ExitStack() as resources:
        db = None

        def get_db():
            nonlocal db
            if db is None:
                db = _connect_wrds(root, settings["wrds"])
                resources.callback(db.close)
            return db

        return _acquire(root, raw, audit, universe_path, settings, anchors, requested_end, periodicity, get_db)


def _acquire(root, raw, audit, universe_source, settings, anchors, requested_end, periodicity, get_db):
    start = anchors[0]
    plan_path = audit / "plan.json"
    resuming = plan_path.is_file()
    if not resuming and raw.exists() and any(raw.iterdir()):
        raise ValueError(f"Cannot resume {raw} without its matching plan.json.")
    membership, universe_hash = _universe(universe_source, settings, anchors, requested_end, get_db,
                                         allow_selection=not resuming)
    scope = {
        "version": 1,
        "settings": {key: value for key, value in settings.items() if key not in {"wrds", "download_workers"}},
        "wrds": {key: settings["wrds"][key] for key in ("host", "port", "database")},
        "universe_sha256": universe_hash,
    }
    if resuming:
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        if plan["scope"] != scope:
            raise ValueError("This run ID has a different data scope. Restore its settings or choose a new run ID.")
    else:
        plan = {"scope": scope}
        _write_json(plan_path, plan)

    if "coverage" not in plan:
        coverage = _wrds_coverage(get_db(), start, requested_end)
        plan["coverage"] = {name: day.isoformat() for name, day in coverage.items()}
        _write_json(plan_path, plan)
    coverage = {name: date.fromisoformat(day) for name, day in plan["coverage"].items()}
    market = {symbol: _market_file(root, raw, symbol, spec)
              for symbol, spec in settings["market_sources"].items()}
    coverage.update({symbol: date.fromisoformat(record["through"]) for symbol, record in market.items()})
    common_end = min(
        requested_end, coverage["optionmetrics"], max(coverage["crsp_legacy"], coverage["crsp_ciz"]),
        coverage["ibes_forecasts"], coverage["ibes_actuals"],
        *(coverage[symbol] for symbol in market),
    )
    if "sample_end" in plan:
        end = date.fromisoformat(plan["sample_end"])
        if common_end < end:
            raise ValueError(f"The local sources no longer cover the planned end date {end}.")
    else:
        end = common_end
        if end < membership.member_from.max().date():
            raise ValueError("Available market data ends before the final universe cohort begins.")
        plan["sample_end"] = end.isoformat()
        _write_json(plan_path, plan)
    logger.info("Common market coverage runs from %s through %s.", start, end)

    # Use the same instruments and cohort transition for the new snapshot.
    latest_cohort = membership.member_from.eq(membership.member_from.max())
    membership.loc[latest_cohort, "member_through"] = pd.Timestamp(end)
    universe_path = audit / "universe_membership.parquet"
    if _parquet_rows(universe_path) != len(membership) or not pd.read_parquet(universe_path).equals(membership):
        _write_parquet(universe_path, membership)
    universe_csv = root / "data/universe.csv"
    _write_universe_csv(universe_csv, membership)

    ibes_end = min(requested_end, coverage["ibes_forecasts"], coverage["ibes_actuals"])
    warmup = start - timedelta(days=settings["analyst_lookback_days"])
    link_params = {"score": settings["max_link_score"]}
    queries = [
        _pull_table(get_db, root, raw, LINK_QUERIES[0],
                    {**link_params, "end": ibes_end.isoformat(), "warmup": warmup.isoformat()}),
        _pull_table(get_db, root, raw, LINK_QUERIES[1],
                    {**link_params, "end": end.isoformat(), "start": start.isoformat()}),
    ]
    permnos = tuple(sorted(map(int, membership.permno.unique())))
    ibes = pd.read_parquet(root / queries[0]["files"][0], columns=["permno", "ticker"])
    links = pd.read_parquet(root / queries[1]["files"][0], columns=["permno", "secid", "sdate", "edate"])
    ibes = ibes.loc[ibes.permno.isin(permnos)].dropna(subset=["ticker"])
    links = links.loc[links.permno.isin(permnos)].dropna(subset=["secid"])
    for source, linked in (("I/B/E/S", ibes), ("OptionMetrics", links)):
        missing = sorted(set(permnos).difference(linked.permno))
        if missing:
            raise ValueError(f"WRDS returned no {source} link for these universe PERMNOs: {missing}.")
    tickers = tuple(sorted(ibes.ticker.unique()))
    secids = tuple(sorted({int(value) for value in links.secid}))
    for column in ("sdate", "edate"):
        links[column] = pd.to_datetime(links[column])

    ciz_start = coverage["crsp_legacy"] + timedelta(days=1)
    ciz_end = min(requested_end, coverage["crsp_ciz"])
    legacy_end = min(end, coverage["crsp_legacy"])
    tables = _source_tables(start, end, ciz_start <= ciz_end)
    fields_path = audit / "field_definitions.csv"
    if not fields_path.is_file():
        _write_csv(fields_path, get_db().raw_sql(FIELD_SQL, params={"tables": tuple(tables)}))

    groups = [
        (LEGACY_CRSP_QUERIES, {"permnos": permnos, "start": start.isoformat(), "end": legacy_end.isoformat(),
                               "warmup": warmup.isoformat()}),
        (IBES_QUERIES, {"tickers": tickers, "warmup": warmup.isoformat(), "end": ibes_end.isoformat(),
                        "fpi": settings["forecast_horizon"], "periodicity": periodicity}),
        ((DISTRIBUTIONS_QUERY,), {"secids": secids, "start": start.isoformat(), "end": end.isoformat()}),
    ]
    if ciz_start <= ciz_end:
        groups.append((CIZ_QUERIES, {"permnos": permnos, "ciz_start": ciz_start.isoformat(),
                                    "ciz_end": ciz_end.isoformat()}))
    for batch, params in groups:
        queries.extend(_pull_table(get_db, root, raw, query, params) for query in batch)

    months = _option_months(get_db, root, raw / "optionmetrics/quotes", membership, links, start, end, settings)
    _write_csv(audit / "option_coverage.csv", pd.DataFrame(months, columns=["name", "rows"]))

    # The extract inventory records the data scope and exact source inputs. Keep its timestamp
    # and fingerprint stable when a cached run has the same inventory.
    manifest = {
        "run_id": settings["run_id"],
        "requested_period": settings["sample_period"],
        "sample_period": [start.isoformat(), end.isoformat()],
        "analyst_warmup": warmup.isoformat(),
        "source_coverage_through": {name: day.isoformat() for name, day in coverage.items()},
        "raw_directories": {name: (raw / name).relative_to(root).as_posix()
                            for name in ("ibes", "optionmetrics", "crsp", "market")},
        "universe_membership": universe_path.relative_to(root).as_posix(),
        "universe_csv": universe_csv.relative_to(root).as_posix(),
        "universe_source": universe_source.relative_to(root).as_posix(),
        "universe_source_sha256": universe_hash,
        "issuer_count": int(membership.permco.nunique()),
        "membership_rows": len(membership),
        "market": market,
        "option_history_days": settings["option_history_days"],
        "option_files": [file for month in months for file in month["files"]],
        "source_tables": tables,
        "queries": queries + months,
    }
    manifest_path = audit / "extraction.json"
    previous = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    comparable_manifest = json.loads(json.dumps(manifest))
    previous.pop("extracted_at_utc", None)
    if previous != comparable_manifest:
        _write_json(manifest_path, {"extracted_at_utc": datetime.now(timezone.utc).isoformat(), **manifest})
    return manifest_path
