import os
import re
import json
import time
import math
import warnings
from datetime import datetime
from collections import Counter, defaultdict
from urllib.parse import quote_plus

import requests
import numpy as np
import pandas as pd
import yfinance as yf
import feedparser

from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
    precision_score,
    recall_score,
    balanced_accuracy_score,
)

warnings.filterwarnings("ignore")


START_DATE = "2020-01-01"
END_DATE = datetime.today().strftime("%Y-%m-%d")

BENCHMARK = "SPY"

SECTOR_ETFS = [
    "XLK", "XLF", "XLE", "XLV", "XLI", "XLP", "XLY", "XLC", "XLU", "XLB", "XLRE",
    "QQQ", "IWM", "SOXX", "SMH"
]

HORIZONS = [5, 10, 20]

OUT_DIR = "crarpf_outputs_v3"
ROBUST_OUT_DIR = "crarpf_robustness_v3"

MAX_NEWS_PER_QUERY = 12
RANDOM_SEED = 42

# Walk-forward setup
MIN_TRAIN_EVENTS = 18
TEST_BLOCK_SIZE = 5
FEATURE_SELECTION_TOP_K = 40
THRESHOLD_GRID = np.arange(0.30, 0.71, 0.05)


# options: "vol_only", "joint", "composite_regime"
LABEL_MODE = "composite_regime"

VOL_PERSIST_ALPHA = 1.05
DISP_PERSIST_ALPHA = 1.03

# Fraction of future days that must satisfy a component
PERSIST_FRAC_THRESHOLD = 0.60

# Composite label requires at least this many of:
# [high volatility, high dispersion, same directional regime]
MIN_COMPONENTS_FOR_PERSISTENCE = 2

# Optional stronger anti-circularity setting:
# removes the most direct volatility features from market_only and full sets
EXCLUDE_DIRECT_VOL_FEATURES = False

ROBUSTNESS_ALPHAS = [1.03, 1.05, 1.10]
TEMPORAL_SPLIT_DATE = "2023-01-01"
ROBUST_TOP_N_FEATURES = 10


# Walk-forward setup
MIN_TRAIN_EVENTS = 18
TEST_BLOCK_SIZE = 5
FEATURE_SELECTION_TOP_K = 40
THRESHOLD_GRID = np.arange(0.30, 0.71, 0.05)

# Theme / driver keywords
DRIVER_KEYWORDS = {
    "rates": [
        "rate", "rates", "fed", "fomc", "interest rate", "yield", "treasury",
        "inflation", "cpi", "ppi", "hawkish", "dovish", "central bank",
        "bond market", "rate cut", "rate hike"
    ],
    "ai": [
        "ai", "artificial intelligence", "llm", "chip", "chips", "gpu", "semiconductor",
        "semis", "data center", "nvidia", "openai", "model training", "inference"
    ],
    "energy": [
        "oil", "gas", "energy", "opec", "crude", "refinery", "natural gas",
        "power grid", "electricity", "brent", "wti"
    ],
    "consumer": [
        "consumer", "retail", "spending", "demand", "e-commerce", "holiday sales",
        "discretionary", "credit card spending"
    ],
    "banking": [
        "bank", "banks", "credit", "lending", "loan", "deposit", "regional bank",
        "liquidity", "default", "credit stress", "banking stress"
    ],
    "geopolitics": [
        "war", "sanction", "geopolitical", "tariff", "china", "taiwan", "middle east",
        "ukraine", "conflict", "trade tension"
    ],
    "earnings": [
        "earnings", "guidance", "forecast", "revenue", "profit", "quarterly results",
        "beat", "miss", "outlook"
    ],
    "supply_chain": [
        "supply chain", "shipment", "inventory", "factory", "manufacturing",
        "port", "freight", "backlog"
    ],
    "healthcare": [
        "healthcare", "drug", "biotech", "fda", "clinical trial", "hospital",
        "insurance", "medicare"
    ],
    "real_estate": [
        "housing", "mortgage", "real estate", "commercial real estate", "home sales",
        "homebuilder", "housing market"
    ],
}

SECTOR_MAP = {
    "XLK": ["technology", "software", "hardware", "semiconductor", "ai", "cloud"],
    "XLF": ["financial", "bank", "banking", "insurance", "credit"],
    "XLE": ["energy", "oil", "gas", "refining", "exploration"],
    "XLV": ["healthcare", "biotech", "pharma", "medical", "hospital"],
    "XLI": ["industrial", "manufacturing", "transport", "aerospace"],
    "XLP": ["consumer staples", "staples", "food", "beverage"],
    "XLY": ["consumer discretionary", "retail", "e-commerce", "travel", "automotive"],
    "XLC": ["communication", "media", "internet", "telecom", "advertising"],
    "XLU": ["utility", "utilities", "electricity", "power"],
    "XLB": ["materials", "chemicals", "metals", "mining"],
    "XLRE": ["real estate", "reit", "property", "housing"],
    "QQQ": ["nasdaq", "growth", "technology"],
    "IWM": ["small cap", "small caps", "domestic"],
    "SOXX": ["semiconductor", "chips", "foundry"],
    "SMH": ["semiconductor", "chips", "gpu"],
}

SOURCE_QUALITY = {
    "Reuters": 1.15,
    "Bloomberg": 1.15,
    "The Wall Street Journal": 1.12,
    "Financial Times": 1.12,
    "CNBC": 1.08,
    "MarketWatch": 1.05,
    "Barron's": 1.08,
    "Yahoo Finance": 1.00,
}

def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def safe_to_datetime(x):
    try:
        return pd.to_datetime(x).tz_localize(None)
    except Exception:
        try:
            return pd.to_datetime(x)
        except Exception:
            return pd.NaT


def contains_phrase(text: str, phrase: str) -> bool:
    return phrase.lower() in (text or "").lower()


def entropy_from_weights(values):
    arr = np.array(values, dtype=float)
    arr = arr[arr > 0]
    if len(arr) == 0:
        return 0.0
    p = arr / arr.sum()
    return float(-(p * np.log(p + 1e-12)).sum())


def concentration_hhi(values):
    arr = np.array(values, dtype=float)
    arr = arr[arr > 0]
    if len(arr) == 0:
        return 0.0
    p = arr / arr.sum()
    return float((p ** 2).sum())


def robust_zscore(series: pd.Series, window: int = 126):
    med = series.rolling(window).median()
    mad = (series - med).abs().rolling(window).median()
    return (series - med) / (1.4826 * mad + 1e-8)


def recency_weight(days_from_event):
    if pd.isna(days_from_event):
        return 0.7
    return float(math.exp(-abs(days_from_event) / 7.0))


def source_weight(source_name: str):
    if not isinstance(source_name, str):
        return 1.0
    for k, v in SOURCE_QUALITY.items():
        if k.lower() in source_name.lower():
            return v
    return 1.0


def headline_bonus(title: str, summary: str, phrase: str):
    t = (title or "").lower()
    s = (summary or "").lower()
    bonus = 0.0
    if phrase.lower() in t:
        bonus += 1.0
    if phrase.lower() in s:
        bonus += 0.4
    return bonus


def metric_bundle(y_true, y_pred, y_prob):
    out = {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
    }
    try:
        out["roc_auc"] = roc_auc_score(y_true, y_prob)
    except Exception:
        out["roc_auc"] = np.nan
    return out


def threshold_search(y_true, y_prob, thresholds):
    best_thr = 0.50
    best_score = -1
    best_stats = None
    for thr in thresholds:
        y_pred = (y_prob >= thr).astype(int)
        stats = metric_bundle(y_true, y_pred, y_prob)
        score = 0.60 * stats["f1"] + 0.40 * stats["balanced_accuracy"]
        if score > best_score:
            best_score = score
            best_thr = float(thr)
            best_stats = stats
    return best_thr, best_stats


def select_top_features_auc(X_train: pd.DataFrame, y_train: pd.Series, top_k: int):
    scores = []
    y = y_train.values.astype(int)
    for col in X_train.columns:
        s = X_train[col]
        if s.isna().all():
            score = 0.0
        else:
            vals = s.fillna(s.median()).values
            if np.nanstd(vals) < 1e-12:
                score = 0.0
            else:
                try:
                    auc = roc_auc_score(y, vals)
                    score = abs(auc - 0.5)
                except Exception:
                    score = 0.0
        scores.append((col, score))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)
    keep = [c for c, _ in scores[:min(top_k, len(scores))]]
    return keep


def download_market_data(tickers, start_date, end_date):
    data = yf.download(
        tickers=tickers,
        start=start_date,
        end=end_date,
        auto_adjust=True,
        progress=False,
        group_by="ticker",
        threads=True,
    )

    closes = {}
    volumes = {}

    if isinstance(data.columns, pd.MultiIndex):
        for t in tickers:
            if (t, "Close") in data.columns:
                closes[t] = data[(t, "Close")]
            if (t, "Volume") in data.columns:
                volumes[t] = data[(t, "Volume")]
    else:
        closes[tickers[0]] = data["Close"]
        volumes[tickers[0]] = data["Volume"]

    close_df = pd.DataFrame(closes).sort_index()
    vol_df = pd.DataFrame(volumes).sort_index()

    close_df.index = pd.to_datetime(close_df.index).tz_localize(None)
    vol_df.index = pd.to_datetime(vol_df.index).tz_localize(None)

    close_df = close_df.ffill().dropna(how="all")
    vol_df = vol_df.ffill().dropna(how="all")

    return close_df, vol_df

def compute_market_features(close_df: pd.DataFrame, volume_df: pd.DataFrame):
    rets = np.log(close_df / close_df.shift(1))
    feats = {}

    bm = BENCHMARK
    bm_ret = rets[bm]
    bm_close = close_df[bm]
    bm_vol = volume_df[bm]

    feats["bm_ret_1d"] = bm_ret
    feats["bm_ret_5d"] = bm_close.pct_change(5)
    feats["bm_ret_10d"] = bm_close.pct_change(10)
    feats["bm_ret_20d"] = bm_close.pct_change(20)

    feats["bm_vol_10"] = bm_ret.rolling(10).std() * np.sqrt(252)
    feats["bm_vol_20"] = bm_ret.rolling(20).std() * np.sqrt(252)
    feats["bm_vol_60"] = bm_ret.rolling(60).std() * np.sqrt(252)

    feats["bm_mom_20"] = bm_close / bm_close.rolling(20).mean() - 1
    feats["bm_mom_60"] = bm_close / bm_close.rolling(60).mean() - 1
    feats["bm_drawdown_60"] = bm_close / bm_close.rolling(60).max() - 1
    feats["bm_volume_z20"] = (bm_vol - bm_vol.rolling(20).mean()) / (bm_vol.rolling(20).std() + 1e-8)

    sector_rets = rets[SECTOR_ETFS].copy()
    sector_vols = sector_rets.rolling(20).std() * np.sqrt(252)

    for t in SECTOR_ETFS:
        feats[f"{t}_ret_5d"] = close_df[t].pct_change(5)
        feats[f"{t}_ret_20d"] = close_df[t].pct_change(20)
        feats[f"{t}_vol_20"] = sector_vols[t]
        feats[f"{t}_mom_20"] = close_df[t] / close_df[t].rolling(20).mean() - 1
        feats[f"{t}_mom_60"] = close_df[t] / close_df[t].rolling(60).mean() - 1

    feats["sector_dispersion_5d"] = close_df[SECTOR_ETFS].pct_change(5).std(axis=1)
    feats["sector_dispersion_20d"] = close_df[SECTOR_ETFS].pct_change(20).std(axis=1)
    feats["sector_adv_frac_5d"] = (close_df[SECTOR_ETFS].pct_change(5) > 0).mean(axis=1)
    feats["sector_adv_frac_20d"] = (close_df[SECTOR_ETFS].pct_change(20) > 0).mean(axis=1)

    feats["corr_mean_20"] = rets[SECTOR_ETFS].rolling(20).corr().groupby(level=0).mean().mean(axis=1)
    feats["corr_mean_60"] = rets[SECTOR_ETFS].rolling(60).corr().groupby(level=0).mean().mean(axis=1)

    market_feat_df = pd.DataFrame(feats).sort_index()
    market_feat_df["bm_vol_surprise"] = market_feat_df["bm_vol_20"] - market_feat_df["bm_vol_20"].rolling(60).median()
    market_feat_df["dispersion_surprise"] = market_feat_df["sector_dispersion_5d"] - market_feat_df["sector_dispersion_5d"].rolling(60).median()
    market_feat_df["breadth_collapse_5d"] = market_feat_df["sector_adv_frac_5d"] - market_feat_df["sector_adv_frac_5d"].shift(5)
    market_feat_df["corr_spike"] = market_feat_df["corr_mean_20"] - market_feat_df["corr_mean_60"]
    market_feat_df.index.name = "date"
    return market_feat_df, rets


def detect_regime_shifts(market_feat_df: pd.DataFrame):
    df = market_feat_df.copy()

    df["vol_z"] = robust_zscore(df["bm_vol_20"], 126)
    df["abs_ret_z"] = robust_zscore(df["bm_ret_1d"].abs(), 126)
    df["dispersion_z"] = robust_zscore(df["sector_dispersion_5d"], 126)
    df["corr_z"] = robust_zscore(df["corr_mean_20"], 126)
    df["vol_surprise_z"] = robust_zscore(df["bm_vol_surprise"], 126)

    df["event_score"] = (
        0.35 * df["vol_z"].fillna(0)
        + 0.25 * df["abs_ret_z"].fillna(0)
        + 0.20 * df["dispersion_z"].fillna(0)
        + 0.10 * df["corr_z"].fillna(0)
        + 0.10 * df["vol_surprise_z"].fillna(0)
    )

    candidate = df[
        (df["vol_z"] > 1.20)
        | (df["abs_ret_z"] > 1.50)
        | (df["dispersion_z"] > 1.25)
    ].copy()
    candidate = candidate.sort_index()

    selected_dates = []
    last_date = None
    for dt in candidate.index:
        if last_date is None or (dt - last_date).days >= 20:
            selected_dates.append(dt)
            last_date = dt

    events = df.loc[selected_dates].copy().reset_index()
    events.rename(columns={"date": "event_date"}, inplace=True)
    events["event_id"] = ["EVT_%04d" % i for i in range(1, len(events) + 1)]
    events["regime_type"] = np.where(events["bm_ret_1d"] >= 0, "risk_on_shift", "risk_off_shift")

    # sector leadership on event
    sector_20d_cols = [f"{t}_ret_20d" for t in SECTOR_ETFS if f"{t}_ret_20d" in events.columns]
    top_sector = []
    bottom_sector = []
    for _, row in events.iterrows():
        vals = {c.replace("_ret_20d", ""): row[c] for c in sector_20d_cols}
        vals = {k: v for k, v in vals.items() if pd.notna(v)}
        if len(vals) == 0:
            top_sector.append("")
            bottom_sector.append("")
        else:
            ordered = sorted(vals.items(), key=lambda x: x[1])
            bottom_sector.append(ordered[0][0])
            top_sector.append(ordered[-1][0])

    events["lead_sector"] = top_sector
    events["lag_sector"] = bottom_sector

    return events[[
        "event_id", "event_date", "regime_type", "lead_sector", "lag_sector",
        "event_score", "vol_z", "abs_ret_z", "dispersion_z", "corr_z", "vol_surprise_z",
        "bm_ret_1d", "bm_ret_5d", "bm_ret_20d", "bm_vol_20", "sector_dispersion_5d",
        "bm_volume_z20", "bm_mom_60", "bm_drawdown_60"
    ]]


def label_persistence(events: pd.DataFrame, market_feat_df: pd.DataFrame, horizons):
 
    base = market_feat_df.copy()
    out_rows = []

    for _, row in events.iterrows():
        event_date = pd.to_datetime(row["event_date"])
        if event_date not in base.index:
            continue

        trailing_vol = base.loc[:event_date, "bm_vol_20"].tail(60)
        trailing_disp = base.loc[:event_date, "sector_dispersion_5d"].tail(60)
        trailing_ret = base.loc[:event_date, "bm_ret_20d"].tail(60)

        if len(trailing_vol) < 20 or len(trailing_disp) < 20:
            continue

        baseline_vol = trailing_vol.mean()
        baseline_disp = trailing_disp.mean()
        baseline_ret = trailing_ret.mean() if len(trailing_ret) else np.nan

        event_sign = 1 if row["bm_ret_1d"] >= 0 else -1

        for h in horizons:
            future_vol = base.loc[event_date:, "bm_vol_20"].iloc[1:h+1]
            future_disp = base.loc[event_date:, "sector_dispersion_5d"].iloc[1:h+1]
            future_ret = base.loc[event_date:, "bm_ret_1d"].iloc[1:h+1]

            if len(future_vol) < h or len(future_disp) < h or len(future_ret) < h:
                continue

            future_avg_vol = future_vol.mean()
            future_avg_disp = future_disp.mean()
            future_cum_ret = future_ret.sum()

            # Original-style components retained for analysis
            direction_persist = int(np.sign(future_cum_ret) == event_sign)
            vol_persist = int(future_avg_vol > baseline_vol * VOL_PERSIST_ALPHA)
            joint_persist = int((vol_persist == 1) and (direction_persist == 1))

            # Composite regime persistence
            high_vol_frac = float((future_vol > baseline_vol * VOL_PERSIST_ALPHA).mean())
            high_disp_frac = float((future_disp > baseline_disp * DISP_PERSIST_ALPHA).mean())
            same_dir_frac = float((np.sign(future_ret) == event_sign).mean())

            components_met = (
                int(high_vol_frac >= PERSIST_FRAC_THRESHOLD)
                + int(high_disp_frac >= PERSIST_FRAC_THRESHOLD)
                + int(same_dir_frac >= PERSIST_FRAC_THRESHOLD)
            )

            composite_regime_persist = int(
                components_met >= MIN_COMPONENTS_FOR_PERSISTENCE
            )

            if LABEL_MODE == "vol_only":
                main_label = vol_persist
            elif LABEL_MODE == "joint":
                main_label = joint_persist
            else:
                main_label = composite_regime_persist

            out_rows.append({
                "event_id": row["event_id"],
                "event_date": event_date,
                "horizon": h,

                "baseline_vol": baseline_vol,
                "baseline_disp": baseline_disp,
                "baseline_ret": baseline_ret,

                "future_avg_vol": future_avg_vol,
                "future_avg_disp": future_avg_disp,
                "future_cum_ret": future_cum_ret,

                "direction_persist_label": direction_persist,
                "vol_persist_label": vol_persist,
                "joint_persist_label": joint_persist,
                "composite_regime_persist_label": composite_regime_persist,

                "high_vol_frac": high_vol_frac,
                "high_disp_frac": high_disp_frac,
                "same_dir_frac": same_dir_frac,
                "components_met": components_met,

                "persistence_label": main_label,
            })

    return pd.DataFrame(out_rows)


def google_news_rss(query: str, max_items: int = 10, timeout: int = 10, retries: int = 2):
    url = (
        "https://news.google.com/rss/search?q="
        + quote_plus(query)
        + "&hl=en-US&gl=US&ceid=US:en"
    )

    last_err = None
    for attempt in range(retries + 1):
        try:
            resp = requests.get(
                url,
                timeout=timeout,
                headers={"User-Agent": "Mozilla/5.0"}
            )
            resp.raise_for_status()
            feed = feedparser.parse(resp.content)

            rows = []
            for entry in feed.entries[:max_items]:
                published = None
                if hasattr(entry, "published"):
                    published = safe_to_datetime(entry.published)
                elif hasattr(entry, "updated"):
                    published = safe_to_datetime(entry.updated)

                source_name = ""
                try:
                    if hasattr(entry, "source") and isinstance(entry.source, dict):
                        source_name = entry.source.get("title", "")
                except Exception:
                    source_name = ""

                rows.append({
                    "title": getattr(entry, "title", ""),
                    "summary": getattr(entry, "summary", ""),
                    "link": getattr(entry, "link", ""),
                    "published": published,
                    "source": source_name,
                })
            return rows
        except Exception as e:
            last_err = e
            print(f"    RSS fetch failed ({attempt + 1}/{retries + 1}) for '{query}': {e}")
            time.sleep(1.0 + attempt)

    print(f"    Giving up on query='{query}'. Last error: {last_err}")
    return []


def map_sector_to_query_terms(sector_ticker):
    lookup = {
        "XLK": "technology semiconductor AI software",
        "QQQ": "nasdaq growth technology AI",
        "SOXX": "semiconductor chip cycle AI gpu",
        "SMH": "semiconductor foundry chip demand",
        "XLF": "banking credit liquidity regional banks",
        "XLE": "energy oil OPEC crude inflation",
        "XLV": "healthcare biotech pharma FDA",
        "XLY": "consumer retail spending demand",
        "XLP": "consumer staples inflation pricing",
        "XLRE": "real estate mortgage housing rates",
        "IWM": "small caps domestic growth recession",
    }
    return lookup.get(sector_ticker, sector_ticker.lower())


def build_event_queries(event_row):
    event_date = pd.to_datetime(event_row["event_date"])
    ym = event_date.strftime("%Y-%m")

    lead_sector = event_row.get("lead_sector", "")
    lag_sector = event_row.get("lag_sector", "")
    regime_type = event_row.get("regime_type", "")
    vol_sign = "market volatility spike" if "risk_off" in regime_type else "market rebound rotation"

    lead_terms = map_sector_to_query_terms(lead_sector)
    lag_terms = map_sector_to_query_terms(lag_sector)

    queries = [
        f"{vol_sign} {ym}",
        f"S&P 500 sector rotation {lead_terms} {ym}",
        f"{lag_terms} stress drawdown {ym}",
        f"Fed inflation yields {ym}",
        f"earnings outlook {lead_terms} {ym}",
    ]
    return list(dict.fromkeys(queries))


def retrieve_event_news(events: pd.DataFrame, max_news_per_query=10):
    all_news = []

    if len(events) == 0:
        return pd.DataFrame(columns=[
            "event_id", "event_date", "query", "title", "summary", "link",
            "published", "source", "days_from_event"
        ])

    for idx, (_, event) in enumerate(events.iterrows(), start=1):
        event_id = event["event_id"]
        event_date = pd.to_datetime(event["event_date"])
        print(f"[{idx}/{len(events)}] event_id={event_id} date={event_date.date()}")

        queries = build_event_queries(event)
        seen_links = set()

        for q in queries:
            rows = google_news_rss(q, max_items=max_news_per_query, timeout=10, retries=2)
            for r in rows:
                link = r.get("link", "")
                if not link or link in seen_links:
                    continue
                seen_links.add(link)

                published = r.get("published", pd.NaT)
                days_from_event = None
                if pd.notna(published):
                    days_from_event = (published - event_date).days

                all_news.append({
                    "event_id": event_id,
                    "event_date": event_date,
                    "query": q,
                    "title": r.get("title", ""),
                    "summary": r.get("summary", ""),
                    "link": link,
                    "published": published,
                    "source": r.get("source", ""),
                    "days_from_event": days_from_event,
                })
            time.sleep(0.30)

    news_df = pd.DataFrame(all_news)
    if len(news_df) == 0:
        return pd.DataFrame(columns=[
            "event_id", "event_date", "query", "title", "summary", "link",
            "published", "source", "days_from_event"
        ])

    news_df = news_df[news_df["days_from_event"].fillna(999).between(-15, 10)].copy()
    news_df = news_df.drop_duplicates(subset=["event_id", "link"])
    news_df.sort_values(["event_id", "published", "query"], inplace=True)
    news_df.reset_index(drop=True, inplace=True)
    print(f"Final retained news rows: {len(news_df)}")
    return news_df

def weighted_keyword_score(title: str, summary: str, keywords, src_weight, rec_w):
    total = 0.0
    for kw in keywords:
        hit_bonus = headline_bonus(title, summary, kw)
        if hit_bonus > 0:
            total += hit_bonus
    return total * src_weight * rec_w


def build_driver_scores(news_df: pd.DataFrame):
    rows = []

    for i, row in news_df.iterrows():
        title = row.get("title", "") or ""
        summary = row.get("summary", "") or ""
        text = f"{title} {summary}".lower()

        rec_w = recency_weight(row.get("days_from_event"))
        src_w = source_weight(row.get("source", ""))

        out = {
            "news_id": f"NEWS_{i+1:05d}",
            "event_id": row["event_id"],
            "published": row["published"],
            "title": title,
            "source": row["source"],
            "query": row["query"],
            "days_from_event": row["days_from_event"],
            "recency_weight": rec_w,
            "source_weight": src_w,
            "headline_len": len(title.split()),
            "summary_len": len(summary.split()),
        }

        driver_weighted_vals = []
        for driver, kw_list in DRIVER_KEYWORDS.items():
            val = weighted_keyword_score(title, summary, kw_list, src_w, rec_w)
            out[f"driver_{driver}"] = val
            driver_weighted_vals.append(val)

        sector_weighted_vals = []
        for sector, kw_list in SECTOR_MAP.items():
            val = weighted_keyword_score(title, summary, kw_list, src_w, rec_w)
            out[f"sector_{sector}"] = val
            sector_weighted_vals.append(val)

        uncertainty_words = ["uncertain", "uncertainty", "risk", "fear", "warning", "concern", "fragile"]
        confidence_words = ["strong", "surge", "growth", "beat", "upgrade", "resilient", "rebound"]

        uncertainty_hits = 0.0
        confidence_hits = 0.0
        for w in uncertainty_words:
            uncertainty_hits += headline_bonus(title, summary, w)
        for w in confidence_words:
            confidence_hits += headline_bonus(title, summary, w)

        uncertainty_hits *= rec_w * src_w
        confidence_hits *= rec_w * src_w

        out["total_keyword_hits"] = float(sum(driver_weighted_vals) + sum(sector_weighted_vals))
        out["uncertainty_hits"] = float(uncertainty_hits)
        out["confidence_hits"] = float(confidence_hits)
        out["driver_entropy_article"] = entropy_from_weights(driver_weighted_vals)
        out["driver_hhi_article"] = concentration_hhi(driver_weighted_vals)

        rows.append(out)

    return pd.DataFrame(rows)

def build_driver_graph_features(driver_df: pd.DataFrame):
    print("Constructing driver graph features...")
    if len(driver_df) == 0:
        return pd.DataFrame(columns=["event_id"])

    driver_cols = [c for c in driver_df.columns if c.startswith("driver_")]
    sector_cols = [c for c in driver_df.columns if c.startswith("sector_")]
    graph_nodes = driver_cols + sector_cols

    out_rows = []

    for event_id, g in driver_df.groupby("event_id"):
        g = g.sort_values("days_from_event").copy()

        bin_matrix = g[graph_nodes].fillna(0).gt(0).astype(int)
        active_counts = bin_matrix.sum(axis=0)

        n_nodes_active = int((active_counts > 0).sum())
        pair_count = 0
        weighted_pair_sum = 0

        cols = list(bin_matrix.columns)
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                co = int((bin_matrix[cols[i]] & bin_matrix[cols[j]]).sum())
                if co > 0:
                    pair_count += 1
                    weighted_pair_sum += co

        graph_density_proxy = pair_count / max(1, len(cols) * (len(cols) - 1) / 2)
        avg_cooccurrence = weighted_pair_sum / max(1, pair_count)

        driver_sums = g[driver_cols].sum()
        sector_sums = g[sector_cols].sum()

        pre = g[g["days_from_event"].fillna(999) < 0]
        post = g[g["days_from_event"].fillna(-999) >= 0]

        def active_node_count(subdf):
            if len(subdf) == 0:
                return 0
            return int(subdf[graph_nodes].fillna(0).gt(0).any(axis=0).sum())

        pre_active = active_node_count(pre)
        post_active = active_node_count(post)

        row = {
            "event_id": event_id,
            "graph_active_nodes": n_nodes_active,
            "graph_pair_count": pair_count,
            "graph_density_proxy": graph_density_proxy,
            "graph_avg_cooccurrence": avg_cooccurrence,
            "graph_pre_active_nodes": pre_active,
            "graph_post_active_nodes": post_active,
            "graph_active_node_delta": post_active - pre_active,
            "news_articles_count": len(g),
            "news_total_keyword_hits_sum": g["total_keyword_hits"].sum(),
            "news_uncertainty_hits_sum": g["uncertainty_hits"].sum(),
            "news_confidence_hits_sum": g["confidence_hits"].sum(),
            "news_recency_weight_mean": g["recency_weight"].mean(),
            "news_source_weight_mean": g["source_weight"].mean(),
            "driver_entropy_event": entropy_from_weights(driver_sums.values),
            "driver_hhi_event": concentration_hhi(driver_sums.values),
            "sector_entropy_event": entropy_from_weights(sector_sums.values),
            "sector_hhi_event": concentration_hhi(sector_sums.values),
        }

        for c in driver_cols + sector_cols:
            row[f"agg_{c}_sum"] = g[c].sum()
            row[f"agg_{c}_mean"] = g[c].mean()
            row[f"agg_{c}_max"] = g[c].max()

        out_rows.append(row)

    return pd.DataFrame(out_rows)

def add_cross_modal_interactions(df: pd.DataFrame):
    mapping = [
        ("XLK", "ai"),
        ("QQQ", "ai"),
        ("SOXX", "ai"),
        ("SMH", "ai"),
        ("XLF", "banking"),
        ("XLE", "energy"),
        ("XLY", "consumer"),
        ("XLP", "consumer"),
        ("XLV", "healthcare"),
        ("XLRE", "real_estate"),
    ]

    for sector, driver in mapping:
        ret_col = f"{sector}_ret_20d"
        mom_col = f"{sector}_mom_20"
        drv_col = f"agg_driver_{driver}_sum"
        if ret_col in df.columns and drv_col in df.columns:
            df[f"interact_{sector}_ret20_x_{driver}"] = df[ret_col].fillna(0) * df[drv_col].fillna(0)
        if mom_col in df.columns and drv_col in df.columns:
            df[f"interact_{sector}_mom20_x_{driver}"] = df[mom_col].fillna(0) * df[drv_col].fillna(0)

    if "bm_vol_surprise" in df.columns and "news_uncertainty_hits_sum" in df.columns:
        df["interact_volsurprise_x_uncertainty"] = df["bm_vol_surprise"].fillna(0) * df["news_uncertainty_hits_sum"].fillna(0)

    if "sector_dispersion_5d" in df.columns and "driver_entropy_event" in df.columns:
        df["interact_dispersion_x_driver_entropy"] = df["sector_dispersion_5d"].fillna(0) * df["driver_entropy_event"].fillna(0)

    return df


def assemble_event_features(events, labels, market_feat_df, graph_df):
    print("Assembling modeling datasets...")
    event_market_rows = []

    for _, ev in events.iterrows():
        event_id = ev["event_id"]
        event_date = pd.to_datetime(ev["event_date"])
        if event_date not in market_feat_df.index:
            continue

        market_row = market_feat_df.loc[event_date].to_dict()
        market_row["event_id"] = event_id
        market_row["event_date"] = event_date
        market_row["lead_sector"] = ev.get("lead_sector", "")
        market_row["lag_sector"] = ev.get("lag_sector", "")
        market_row["regime_type"] = ev.get("regime_type", "")
        event_market_rows.append(market_row)

    event_market_df = pd.DataFrame(event_market_rows)
    merged = labels.merge(event_market_df, on=["event_id", "event_date"], how="left")
    merged = merged.merge(graph_df, on="event_id", how="left")

    graph_cols = [c for c in merged.columns if c.startswith("graph_") or c.startswith("news_") or c.startswith("agg_") or c.endswith("_event")]
    for c in graph_cols:
        merged[c] = merged[c].fillna(0)

    merged["event_year"] = pd.to_datetime(merged["event_date"]).dt.year
    merged["event_month"] = pd.to_datetime(merged["event_date"]).dt.month
    merged["regime_is_risk_off"] = (merged["regime_type"] == "risk_off_shift").astype(int)

    merged = add_cross_modal_interactions(merged)
    return merged

def get_feature_sets(df):
    market_cols = [
        c for c in df.columns
        if (
            c.startswith("bm_")
            or c.endswith("_ret_5d")
            or c.endswith("_ret_20d")
            or c.endswith("_vol_20")
            or c.endswith("_mom_20")
            or c.endswith("_mom_60")
            or c.startswith("sector_dispersion")
            or c.startswith("sector_adv_frac")
            or c in ["corr_mean_20", "corr_mean_60", "corr_spike", "breadth_collapse_5d", "regime_is_risk_off"]
        )
    ]

    if EXCLUDE_DIRECT_VOL_FEATURES:
        direct_vol_cols = {
            "bm_vol_10",
            "bm_vol_20",
            "bm_vol_60",
            "bm_vol_surprise",
            "bm_volume_z20",
        }
        market_cols = [c for c in market_cols if c not in direct_vol_cols]

    news_cols = [
        c for c in df.columns
        if (
            c.startswith("news_")
            or c.startswith("agg_driver_")
            or c.startswith("agg_sector_")
            or c.endswith("_event")
        )
    ]

    graph_cols = [c for c in df.columns if c.startswith("graph_")]
    interaction_cols = [c for c in df.columns if c.startswith("interact_")]

    feature_sets = {
        "market_only": sorted(set(market_cols)),
        "news_only": sorted(set(news_cols)),
        "market_plus_news": sorted(set(market_cols + news_cols)),
        "full_market_news_graph": sorted(set(market_cols + news_cols + graph_cols)),
        "full_plus_interactions": sorted(set(market_cols + news_cols + graph_cols + interaction_cols)),
    }
    return feature_sets

def build_models():
    models = {
        "logreg_l2": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(
                penalty="l2",
                C=1.0,
                max_iter=4000,
                random_state=RANDOM_SEED
            ))
        ]),
        "logreg_l1": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(
                penalty="l1",
                solver="liblinear",
                C=0.6,
                max_iter=4000,
                random_state=RANDOM_SEED
            ))
        ]),
        "logreg_elastic": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(
                penalty="elasticnet",
                solver="saga",
                l1_ratio=0.50,
                C=0.8,
                max_iter=5000,
                random_state=RANDOM_SEED
            ))
        ]),
        "rf": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", RandomForestClassifier(
                n_estimators=350,
                max_depth=5,
                min_samples_leaf=3,
                random_state=RANDOM_SEED
            ))
        ]),
        "gb": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", GradientBoostingClassifier(
                n_estimators=120,
                learning_rate=0.05,
                max_depth=2,
                random_state=RANDOM_SEED
            ))
        ]),
    }
    return models
def generate_walk_forward_splits(df_h, min_train_events=18, test_block_size=5):
    n = len(df_h)
    splits = []
    train_end = min_train_events
    while train_end < n:
        test_end = min(n, train_end + test_block_size)
        train_idx = np.arange(0, train_end)
        test_idx = np.arange(train_end, test_end)
        if len(test_idx) > 0:
            splits.append((train_idx, test_idx))
        train_end += test_block_size
    return splits


def fit_predict_model(model, X_train, y_train, X_test):
    m = clone(model)
    m.fit(X_train, y_train)
    if hasattr(m, "predict_proba"):
        y_prob = m.predict_proba(X_test)[:, 1]
    else:
        raw = m.decision_function(X_test)
        y_prob = 1 / (1 + np.exp(-raw))
    return m, y_prob


def extract_importances(model, feature_names):
    try:
        clf = model.named_steps["clf"]
    except Exception:
        return pd.DataFrame(columns=["feature", "importance"])

    if hasattr(clf, "feature_importances_"):
        return pd.DataFrame({
            "feature": feature_names,
            "importance": clf.feature_importances_
        }).sort_values("importance", ascending=False)

    if hasattr(clf, "coef_"):
        coefs = np.ravel(clf.coef_)
        return pd.DataFrame({
            "feature": feature_names,
            "importance": np.abs(coefs)
        }).sort_values("importance", ascending=False)

    return pd.DataFrame(columns=["feature", "importance"])


def run_modeling(master_df: pd.DataFrame):
    print("Running walk-forward benchmarks / ablations...")
    results_rows = []
    pred_rows = []
    featimp_rows = []

    feature_sets = get_feature_sets(master_df)
    models = build_models()

    for horizon in sorted(master_df["horizon"].unique()):
        df_h = master_df[master_df["horizon"] == horizon].copy().sort_values("event_date").reset_index(drop=True)
        if len(df_h) < (MIN_TRAIN_EVENTS + TEST_BLOCK_SIZE):
            print(f"Skipping horizon={horizon}: insufficient events ({len(df_h)})")
            continue

        y_all = df_h["persistence_label"].astype(int)
        splits = generate_walk_forward_splits(df_h, MIN_TRAIN_EVENTS, TEST_BLOCK_SIZE)

        for feat_name, feat_cols in feature_sets.items():
            feat_cols = [c for c in feat_cols if c in df_h.columns]
            if len(feat_cols) == 0:
                continue

            for model_name, model in models.items():
                fold_metrics = []
                used_features_counter = Counter()

                for fold_id, (train_idx, test_idx) in enumerate(splits, start=1):
                    train_df = df_h.iloc[train_idx].copy()
                    test_df = df_h.iloc[test_idx].copy()

                    y_train = train_df["persistence_label"].astype(int)
                    y_test = test_df["persistence_label"].astype(int)

                    if y_train.nunique() < 2 or y_test.nunique() < 1:
                        continue

                    X_train_full = train_df[feat_cols]
                    X_test_full = test_df[feat_cols]

                    selected_cols = select_top_features_auc(X_train_full, y_train, FEATURE_SELECTION_TOP_K)
                    if len(selected_cols) == 0:
                        continue

                    for c in selected_cols:
                        used_features_counter[c] += 1

                    X_train = X_train_full[selected_cols]
                    X_test = X_test_full[selected_cols]

                    try:
                        fitted_model, y_prob_train = fit_predict_model(model, X_train, y_train, X_train)
                        best_thr, _ = threshold_search(y_train.values, y_prob_train, THRESHOLD_GRID)

                        _, y_prob_test = fit_predict_model(model, X_train, y_train, X_test)
                        y_pred_test = (y_prob_test >= best_thr).astype(int)
                        metrics = metric_bundle(y_test.values, y_pred_test, y_prob_test)

                        fold_metrics.append({
                            "fold_id": fold_id,
                            "threshold": best_thr,
                            **metrics,
                            "n_train": len(train_df),
                            "n_test": len(test_df),
                        })

                        pred_fold = pd.DataFrame({
                            "event_id": test_df["event_id"].values,
                            "event_date": test_df["event_date"].values,
                            "horizon": horizon,
                            "feature_set": feat_name,
                            "model": model_name,
                            "fold_id": fold_id,
                            "threshold": best_thr,
                            "y_true": y_test.values,
                            "y_prob": y_prob_test,
                            "y_pred": y_pred_test,
                        })
                        pred_rows.append(pred_fold)

                        # fit once more for importances
                        final_model, _ = fit_predict_model(model, X_train, y_train, X_train)
                        imp = extract_importances(final_model, selected_cols)
                        if len(imp) > 0:
                            imp["horizon"] = horizon
                            imp["feature_set"] = feat_name
                            imp["model"] = model_name
                            imp["fold_id"] = fold_id
                            featimp_rows.append(imp)

                    except Exception as e:
                        print(f"Model failed | h={horizon} feat={feat_name} model={model_name} fold={fold_id} err={e}")

                if len(fold_metrics) == 0:
                    continue

                fold_df = pd.DataFrame(fold_metrics)
                results_rows.append({
                    "horizon": horizon,
                    "feature_set": feat_name,
                    "model": model_name,
                    "n_folds": len(fold_df),
                    "accuracy_mean": fold_df["accuracy"].mean(),
                    "accuracy_std": fold_df["accuracy"].std(ddof=0),
                    "balanced_accuracy_mean": fold_df["balanced_accuracy"].mean(),
                    "balanced_accuracy_std": fold_df["balanced_accuracy"].std(ddof=0),
                    "f1_mean": fold_df["f1"].mean(),
                    "f1_std": fold_df["f1"].std(ddof=0),
                    "precision_mean": fold_df["precision"].mean(),
                    "recall_mean": fold_df["recall"].mean(),
                    "roc_auc_mean": fold_df["roc_auc"].mean(),
                    "roc_auc_std": fold_df["roc_auc"].std(ddof=0),
                    "avg_threshold": fold_df["threshold"].mean(),
                    "avg_n_train": fold_df["n_train"].mean(),
                    "avg_n_test": fold_df["n_test"].mean(),
                    "top_features_used": ", ".join([x for x, _ in used_features_counter.most_common(8)]),
                })

    results_df = pd.DataFrame(results_rows)
    preds_df = pd.concat(pred_rows, ignore_index=True) if pred_rows else pd.DataFrame()
    featimp_df = pd.concat(featimp_rows, ignore_index=True) if featimp_rows else pd.DataFrame()

    return results_df, preds_df, featimp_df

def make_event_level_summary(events_df, labels_df, driver_df, graph_df):
    summary = {}

    summary["n_events"] = len(events_df)
    summary["event_start"] = str(events_df["event_date"].min()) if len(events_df) else ""
    summary["event_end"] = str(events_df["event_date"].max()) if len(events_df) else ""
    summary["n_news_rows"] = len(driver_df)
    summary["avg_news_per_event"] = float(driver_df.groupby("event_id").size().mean()) if len(driver_df) else 0.0

    for h in sorted(labels_df["horizon"].unique()):
        tmp = labels_df[labels_df["horizon"] == h]
        summary[f"positive_rate_h{h}"] = float(tmp["persistence_label"].mean()) if len(tmp) else np.nan
        summary[f"joint_positive_rate_h{h}"] = float(tmp["joint_persist_label"].mean()) if len(tmp) else np.nan

    if len(graph_df):
        summary["avg_graph_active_nodes"] = float(graph_df["graph_active_nodes"].mean())
        summary["avg_graph_density_proxy"] = float(graph_df["graph_density_proxy"].mean())
        summary["avg_driver_entropy_event"] = float(graph_df["driver_entropy_event"].mean())
        summary["avg_driver_hhi_event"] = float(graph_df["driver_hhi_event"].mean())
    else:
        summary["avg_graph_active_nodes"] = 0.0
        summary["avg_graph_density_proxy"] = 0.0
        summary["avg_driver_entropy_event"] = 0.0
        summary["avg_driver_hhi_event"] = 0.0

    return pd.DataFrame([summary])


def write_paper_tables_md(summary_df, results_df, featimp_df, path):
    lines = []
    lines.append("# CRARPF Paper Tables Summary")
    lines.append("")
    lines.append("## Dataset Summary")
    lines.append("")
    lines.append(summary_df.to_markdown(index=False))
    lines.append("")

    if len(results_df):
        lines.append("## Comparative Results (Walk-Forward Means)")
        lines.append("")
        best = (
            results_df.sort_values(
                ["horizon", "roc_auc_mean", "f1_mean"],
                ascending=[True, False, False]
            )
            .groupby("horizon")
            .head(6)
        )
        lines.append(best.to_markdown(index=False))
        lines.append("")

    if len(featimp_df):
        lines.append("## Top Feature Importances")
        lines.append("")
        top_imp = (
            featimp_df.sort_values(
                ["horizon", "feature_set", "model", "importance"],
                ascending=[True, True, True, False]
            )
            .groupby(["horizon", "feature_set", "model"])
            .head(10)
        )
        lines.append(top_imp.to_markdown(index=False))
        lines.append("")

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

def main():
    ensure_dir(OUT_DIR)

    tickers = [BENCHMARK] + SECTOR_ETFS

    close_df, volume_df = download_market_data(tickers, START_DATE, END_DATE)
    close_df.to_csv(os.path.join(OUT_DIR, "market_close_prices.csv"))
    volume_df.to_csv(os.path.join(OUT_DIR, "market_volumes.csv"))

    market_feat_df, rets_df = compute_market_features(close_df, volume_df)
    market_feat_df.to_csv(os.path.join(OUT_DIR, "market_features.csv"))

    events_df = detect_regime_shifts(market_feat_df)
    events_df.to_csv(os.path.join(OUT_DIR, "detected_regime_events.csv"), index=False)

    labels_df = label_persistence(events_df, market_feat_df, HORIZONS)
    labels_df.to_csv(os.path.join(OUT_DIR, "event_persistence_labels.csv"), index=False)

    news_df = retrieve_event_news(events_df, max_news_per_query=MAX_NEWS_PER_QUERY)
    news_df.to_csv(os.path.join(OUT_DIR, "retrieved_news.csv"), index=False)

    driver_df = build_driver_scores(news_df)
    driver_df.to_csv(os.path.join(OUT_DIR, "driver_scores.csv"), index=False)

    graph_df = build_driver_graph_features(driver_df)
    graph_df.to_csv(os.path.join(OUT_DIR, "driver_graph_features.csv"), index=False)

    master_df = assemble_event_features(events_df, labels_df, market_feat_df, graph_df)
    master_df.to_csv(os.path.join(OUT_DIR, "modeling_master_dataset.csv"), index=False)

    results_df, preds_df, featimp_df = run_modeling(master_df)
    results_df.to_csv(os.path.join(OUT_DIR, "benchmark_ablation_results.csv"), index=False)
    preds_df.to_csv(os.path.join(OUT_DIR, "test_set_predictions.csv"), index=False)
    featimp_df.to_csv(os.path.join(OUT_DIR, "feature_importances.csv"), index=False)
    garch_results_df = run_garch_baseline(master_df, market_feat_df)
    garch_results_df.to_csv(os.path.join(OUT_DIR, "garch_baseline_results.csv"), index=False)
    summary_df = make_event_level_summary(events_df, labels_df, driver_df, graph_df)
    summary_df.to_csv(os.path.join(OUT_DIR, "dataset_summary.csv"), index=False)

    write_paper_tables_md(
        summary_df=summary_df,
        results_df=results_df,
        featimp_df=featimp_df,
        path=os.path.join(OUT_DIR, "paper_tables.md"),
    )

    metadata = {
        "start_date": START_DATE,
        "end_date": END_DATE,
        "benchmark": BENCHMARK,
        "sector_etfs": SECTOR_ETFS,
        "horizons": HORIZONS,
        "max_news_per_query": MAX_NEWS_PER_QUERY,
        "random_seed": RANDOM_SEED,
        "min_train_events": MIN_TRAIN_EVENTS,
        "test_block_size": TEST_BLOCK_SIZE,
        "feature_selection_top_k": FEATURE_SELECTION_TOP_K,
        "threshold_grid": THRESHOLD_GRID.tolist(),
        "label_mode": LABEL_MODE,
        "vol_persist_alpha": VOL_PERSIST_ALPHA,
        "disp_persist_alpha": DISP_PERSIST_ALPHA,
        "persist_frac_threshold": PERSIST_FRAC_THRESHOLD,
        "min_components_for_persistence": MIN_COMPONENTS_FOR_PERSISTENCE,
        "exclude_direct_vol_features": EXCLUDE_DIRECT_VOL_FEATURES,
        "notes": [
            "walk_forward_validation",
            "event_conditioned_retrieval",
            "weighted_driver_scoring",
            "temporal_graph_features",
            "cross_modal_interactions",
            "regularized_logistic_models",
            "threshold_tuning",
            "composite_regime_persistence_label",
            "reduced_volatility_circularity",
        ],
    }
    with open(os.path.join(OUT_DIR, "run_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)


    ensure_dir(ROBUST_OUT_DIR)

    horizon_best_df = summarize_horizon_robustness(
        results_df,
        os.path.join(ROBUST_OUT_DIR, "best_main_results_by_horizon.csv")
    )

    alpha_labels_df, alpha_results_df, alpha_preds_df, alpha_featimp_df, alpha_best_df = run_threshold_sensitivity(
        events_df=events_df,
        market_feat_df=market_feat_df,
        graph_df=graph_df,
        robustness_dir=os.path.join(ROBUST_OUT_DIR, "threshold_sensitivity")
    )

    temporal_best_df = run_temporal_stability_analysis(
        preds_df=preds_df,
        robustness_dir=os.path.join(ROBUST_OUT_DIR, "temporal_stability")
    )

    feature_stability_overall_df, feature_stability_by_horizon_df = run_feature_stability_analysis(
        featimp_df=featimp_df,
        robustness_dir=os.path.join(ROBUST_OUT_DIR, "feature_stability")
    )

    write_robustness_summary_md(
        robustness_dir=ROBUST_OUT_DIR,
        horizon_best_df=horizon_best_df,
        alpha_best_df=alpha_best_df,
        temporal_best_df=temporal_best_df,
        feature_stability_df=feature_stability_overall_df,
    )
    # Class imbalance robustness
    run_class_imbalance_robustness(
        master_df=master_df,
        robustness_dir=os.path.join(ROBUST_OUT_DIR, "class_imbalance")
    )

    # Walk-forward window sensitivity
    run_window_sensitivity_robustness(
        master_df=master_df,
        robustness_dir=os.path.join(ROBUST_OUT_DIR, "window_sensitivity")
    )

    print("\nDone.")
    print(f"Outputs saved in: {OUT_DIR}")
    print("\nKey files:")
    print("- detected_regime_events.csv")
    print("- event_persistence_labels.csv")
    print("- retrieved_news.csv")
    print("- driver_scores.csv")
    print("- driver_graph_features.csv")
    print("- modeling_master_dataset.csv")
    print("- benchmark_ablation_results.csv")
    print("- test_set_predictions.csv")
    print("- feature_importances.csv")
    print("- dataset_summary.csv")
    print("- paper_tables.md")

    print(f"\nRobustness outputs saved in: {ROBUST_OUT_DIR}")
    print("\nRobustness key files:")
    print("- best_main_results_by_horizon.csv")
    print("- threshold_sensitivity/all_alpha_results.csv")
    print("- threshold_sensitivity/all_alpha_best_configs.csv")
    print("- temporal_stability/temporal_stability_metrics.csv")
    print("- temporal_stability/temporal_stability_best_configs.csv")
    print("- feature_stability/feature_stability_overall.csv")
    print("- feature_stability/feature_stability_by_horizon.csv")
    print("- robustness_summary.md")
WINDOW_CONFIGS = [
    (15, 3),
    (15, 5),
    (18, 3),
    (18, 5),   
    (18, 7),
    (22, 5),
    (22, 7),
]


def run_modeling_with_window(master_df: pd.DataFrame, min_train: int, test_block: int):
  
    results_rows = []

    feature_sets = get_feature_sets(master_df)
    models = build_models()

    for horizon in sorted(master_df["horizon"].unique()):
        df_h = master_df[master_df["horizon"] == horizon].copy().sort_values("event_date").reset_index(drop=True)
        if len(df_h) < (min_train + test_block):
            print(f"Skipping horizon={horizon}: insufficient events ({len(df_h)}) for min_train={min_train}")
            continue

        splits = generate_walk_forward_splits(df_h, min_train, test_block)

        for feat_name, feat_cols in feature_sets.items():
            feat_cols = [c for c in feat_cols if c in df_h.columns]
            if len(feat_cols) == 0:
                continue

            for model_name, model in models.items():
                fold_metrics = []

                for fold_id, (train_idx, test_idx) in enumerate(splits, start=1):
                    train_df = df_h.iloc[train_idx].copy()
                    test_df = df_h.iloc[test_idx].copy()

                    y_train = train_df["persistence_label"].astype(int)
                    y_test = test_df["persistence_label"].astype(int)

                    if y_train.nunique() < 2 or y_test.nunique() < 1:
                        continue

                    X_train_full = train_df[feat_cols]
                    X_test_full = test_df[feat_cols]

                    selected_cols = select_top_features_auc(X_train_full, y_train, FEATURE_SELECTION_TOP_K)
                    if len(selected_cols) == 0:
                        continue

                    X_train = X_train_full[selected_cols]
                    X_test = X_test_full[selected_cols]

                    try:
                        fitted_model, y_prob_train = fit_predict_model(model, X_train, y_train, X_train)
                        best_thr, _ = threshold_search(y_train.values, y_prob_train, THRESHOLD_GRID)

                        _, y_prob_test = fit_predict_model(model, X_train, y_train, X_test)
                        y_pred_test = (y_prob_test >= best_thr).astype(int)
                        metrics = metric_bundle(y_test.values, y_pred_test, y_prob_test)

                        fold_metrics.append({
                            "fold_id": fold_id,
                            "threshold": best_thr,
                            **metrics,
                            "n_train": len(train_df),
                            "n_test": len(test_df),
                        })

                    except Exception as e:
                        print(f"Model failed | h={horizon} feat={feat_name} model={model_name} fold={fold_id} err={e}")

                if len(fold_metrics) == 0:
                    continue

                fold_df = pd.DataFrame(fold_metrics)
                results_rows.append({
                    "min_train_events": min_train,
                    "test_block_size": test_block,
                    "horizon": horizon,
                    "feature_set": feat_name,
                    "model": model_name,
                    "n_folds": len(fold_df),
                    "roc_auc_mean": fold_df["roc_auc"].mean(),
                    "roc_auc_std": fold_df["roc_auc"].std(ddof=0),
                    "f1_mean": fold_df["f1"].mean(),
                    "balanced_accuracy_mean": fold_df["balanced_accuracy"].mean(),
                })

    return pd.DataFrame(results_rows)


def run_window_sensitivity_robustness(master_df: pd.DataFrame, robustness_dir: str):
  
    print("Running walk-forward window sensitivity robustness analysis...")
    ensure_dir(robustness_dir)

    all_results = []

    for min_train, test_block in WINDOW_CONFIGS:
        tag = f"train{min_train}_block{test_block}"
        print(f"  Window config: min_train={min_train}, test_block={test_block}")

        results = run_modeling_with_window(master_df, min_train, test_block)

        if len(results):
            results.to_csv(os.path.join(robustness_dir, f"window_results_{tag}.csv"), index=False)
            all_results.append(results)

    if not all_results:
        print("No results produced for window sensitivity.")
        return pd.DataFrame(), pd.DataFrame()

    all_df = pd.concat(all_results, ignore_index=True)
    all_df.to_csv(os.path.join(robustness_dir, "all_window_results.csv"), index=False)

    # Best AUC per (min_train, test_block, horizon)
    summary = (
        all_df.sort_values(
            ["min_train_events", "test_block_size", "horizon", "roc_auc_mean"],
            ascending=[True, True, True, False]
        )
        .groupby(["min_train_events", "test_block_size", "horizon"])
        .head(1)
        .reset_index(drop=True)
    )[["min_train_events", "test_block_size", "horizon",
       "feature_set", "model", "n_folds",
       "roc_auc_mean", "roc_auc_std", "f1_mean", "balanced_accuracy_mean"]]

    summary.to_csv(os.path.join(robustness_dir, "window_sensitivity_summary.csv"), index=False)

    print(f"Window sensitivity outputs saved in: {robustness_dir}")
    return all_df, summary



def label_persistence_with_alpha(events: pd.DataFrame, market_feat_df: pd.DataFrame, horizons, alpha=1.05):
 
    print(f"Labeling persistence horizons with alpha={alpha:.2f} ...")
    base = market_feat_df.copy()
    out_rows = []

    for _, row in events.iterrows():
        event_date = pd.to_datetime(row["event_date"])
        if event_date not in base.index:
            continue

        trailing_vol = base.loc[:event_date, "bm_vol_20"].tail(60)
        trailing_disp = base.loc[:event_date, "sector_dispersion_5d"].tail(60)
        trailing_ret = base.loc[:event_date, "bm_ret_20d"].tail(60)

        if len(trailing_vol) < 20 or len(trailing_disp) < 20:
            continue

        baseline_vol = trailing_vol.mean()
        baseline_disp = trailing_disp.mean()
        baseline_ret = trailing_ret.mean() if len(trailing_ret) else np.nan

        event_sign = 1 if row["bm_ret_1d"] >= 0 else -1

        for h in horizons:
            future_vol = base.loc[event_date:, "bm_vol_20"].iloc[1:h+1]
            future_disp = base.loc[event_date:, "sector_dispersion_5d"].iloc[1:h+1]
            future_ret = base.loc[event_date:, "bm_ret_1d"].iloc[1:h+1]

            if len(future_vol) < h or len(future_disp) < h or len(future_ret) < h:
                continue

            future_avg_vol = future_vol.mean()
            future_avg_disp = future_disp.mean()
            future_cum_ret = future_ret.sum()

            direction_persist = int(np.sign(future_cum_ret) == event_sign)
            vol_persist = int(future_avg_vol > baseline_vol * alpha)
            joint_persist = int((vol_persist == 1) and (direction_persist == 1))

            high_vol_frac = float((future_vol > baseline_vol * alpha).mean())
            high_disp_frac = float((future_disp > baseline_disp * DISP_PERSIST_ALPHA).mean())
            same_dir_frac = float((np.sign(future_ret) == event_sign).mean())

            components_met = (
                int(high_vol_frac >= PERSIST_FRAC_THRESHOLD)
                + int(high_disp_frac >= PERSIST_FRAC_THRESHOLD)
                + int(same_dir_frac >= PERSIST_FRAC_THRESHOLD)
            )

            composite_regime_persist = int(
                components_met >= MIN_COMPONENTS_FOR_PERSISTENCE
            )

            if LABEL_MODE == "vol_only":
                main_label = vol_persist
            elif LABEL_MODE == "joint":
                main_label = joint_persist
            else:
                main_label = composite_regime_persist

            out_rows.append({
                "event_id": row["event_id"],
                "event_date": event_date,
                "horizon": h,
                "baseline_vol": baseline_vol,
                "baseline_disp": baseline_disp,
                "baseline_ret": baseline_ret,
                "future_avg_vol": future_avg_vol,
                "future_avg_disp": future_avg_disp,
                "future_cum_ret": future_cum_ret,
                "direction_persist_label": direction_persist,
                "vol_persist_label": vol_persist,
                "joint_persist_label": joint_persist,
                "composite_regime_persist_label": composite_regime_persist,
                "high_vol_frac": high_vol_frac,
                "high_disp_frac": high_disp_frac,
                "same_dir_frac": same_dir_frac,
                "components_met": components_met,
                "persistence_label": main_label,
                "alpha": alpha,
            })

    return pd.DataFrame(out_rows)


def save_best_config_per_horizon(results_df: pd.DataFrame, out_path: str):
    if len(results_df) == 0:
        pd.DataFrame().to_csv(out_path, index=False)
        return pd.DataFrame()

    best = (
        results_df.sort_values(
            ["horizon", "roc_auc_mean", "f1_mean", "balanced_accuracy_mean"],
            ascending=[True, False, False, False]
        )
        .groupby("horizon")
        .head(1)
        .reset_index(drop=True)
    )
    best.to_csv(out_path, index=False)
    return best


def run_threshold_sensitivity(events_df, market_feat_df, graph_df, robustness_dir):
 
    print("Running threshold sensitivity robustness analysis...")
    ensure_dir(robustness_dir)

    all_label_rows = []
    all_results = []
    all_preds = []
    all_featimp = []
    all_summary = []

    for alpha in ROBUSTNESS_ALPHAS:
        alpha_tag = str(alpha).replace(".", "p")
        alpha_dir = os.path.join(robustness_dir, f"alpha_{alpha_tag}")
        ensure_dir(alpha_dir)

        labels_alpha = label_persistence_with_alpha(
            events=events_df,
            market_feat_df=market_feat_df,
            horizons=HORIZONS,
            alpha=alpha
        )
        labels_alpha.to_csv(os.path.join(alpha_dir, "event_persistence_labels_alpha.csv"), index=False)

        master_alpha = assemble_event_features(events_df, labels_alpha, market_feat_df, graph_df)
        master_alpha.to_csv(os.path.join(alpha_dir, "modeling_master_dataset_alpha.csv"), index=False)

        results_alpha, preds_alpha, featimp_alpha = run_modeling(master_alpha)

        if len(results_alpha):
            results_alpha["alpha"] = alpha
            results_alpha.to_csv(os.path.join(alpha_dir, "benchmark_ablation_results_alpha.csv"), index=False)
            all_results.append(results_alpha)

            best_alpha = save_best_config_per_horizon(
                results_alpha,
                os.path.join(alpha_dir, "best_config_by_horizon_alpha.csv")
            )
            if len(best_alpha):
                best_alpha["alpha"] = alpha
                all_summary.append(best_alpha)

        if len(preds_alpha):
            preds_alpha["alpha"] = alpha
            preds_alpha.to_csv(os.path.join(alpha_dir, "test_set_predictions_alpha.csv"), index=False)
            all_preds.append(preds_alpha)

        if len(featimp_alpha):
            featimp_alpha["alpha"] = alpha
            featimp_alpha.to_csv(os.path.join(alpha_dir, "feature_importances_alpha.csv"), index=False)
            all_featimp.append(featimp_alpha)

        if len(labels_alpha):
            all_label_rows.append(labels_alpha)

    labels_all = pd.concat(all_label_rows, ignore_index=True) if all_label_rows else pd.DataFrame()
    results_all = pd.concat(all_results, ignore_index=True) if all_results else pd.DataFrame()
    preds_all = pd.concat(all_preds, ignore_index=True) if all_preds else pd.DataFrame()
    featimp_all = pd.concat(all_featimp, ignore_index=True) if all_featimp else pd.DataFrame()
    summary_all = pd.concat(all_summary, ignore_index=True) if all_summary else pd.DataFrame()

    labels_all.to_csv(os.path.join(robustness_dir, "all_alpha_labels.csv"), index=False)
    results_all.to_csv(os.path.join(robustness_dir, "all_alpha_results.csv"), index=False)
    preds_all.to_csv(os.path.join(robustness_dir, "all_alpha_predictions.csv"), index=False)
    featimp_all.to_csv(os.path.join(robustness_dir, "all_alpha_feature_importances.csv"), index=False)
    summary_all.to_csv(os.path.join(robustness_dir, "all_alpha_best_configs.csv"), index=False)

    return labels_all, results_all, preds_all, featimp_all, summary_all

def build_models_balanced():
  
    models = {
        "logreg_l2_bal": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(
                penalty="l2",
                C=1.0,
                class_weight="balanced",
                max_iter=4000,
                random_state=RANDOM_SEED
            ))
        ]),
        "logreg_l1_bal": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(
                penalty="l1",
                solver="liblinear",
                C=0.6,
                class_weight="balanced",
                max_iter=4000,
                random_state=RANDOM_SEED
            ))
        ]),
        "logreg_elastic_bal": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(
                penalty="elasticnet",
                solver="saga",
                l1_ratio=0.50,
                C=0.8,
                class_weight="balanced",
                max_iter=5000,
                random_state=RANDOM_SEED
            ))
        ]),
        "rf_bal": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", RandomForestClassifier(
                n_estimators=350,
                max_depth=5,
                min_samples_leaf=3,
                class_weight="balanced",
                random_state=RANDOM_SEED
            ))
        ]),
        "gb_bal": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", GradientBoostingClassifier(
                n_estimators=120,
                learning_rate=0.05,
                max_depth=2,
                random_state=RANDOM_SEED
            ))
        ]),
    }
    return models


def run_modeling_balanced(master_df: pd.DataFrame):
    
 
    print("Running class-imbalance robustness (balanced class weights)...")
    results_rows = []
    pred_rows = []
    featimp_rows = []

    feature_sets = get_feature_sets(master_df)
    models = build_models_balanced()

    for horizon in sorted(master_df["horizon"].unique()):
        df_h = master_df[master_df["horizon"] == horizon].copy().sort_values("event_date").reset_index(drop=True)
        if len(df_h) < (MIN_TRAIN_EVENTS + TEST_BLOCK_SIZE):
            print(f"Skipping horizon={horizon}: insufficient events ({len(df_h)})")
            continue

        y_all = df_h["persistence_label"].astype(int)
        splits = generate_walk_forward_splits(df_h, MIN_TRAIN_EVENTS, TEST_BLOCK_SIZE)

        for feat_name, feat_cols in feature_sets.items():
            feat_cols = [c for c in feat_cols if c in df_h.columns]
            if len(feat_cols) == 0:
                continue

            for model_name, model in models.items():
                fold_metrics = []
                used_features_counter = Counter()

                for fold_id, (train_idx, test_idx) in enumerate(splits, start=1):
                    train_df = df_h.iloc[train_idx].copy()
                    test_df = df_h.iloc[test_idx].copy()

                    y_train = train_df["persistence_label"].astype(int)
                    y_test = test_df["persistence_label"].astype(int)

                    if y_train.nunique() < 2 or y_test.nunique() < 1:
                        continue

                    X_train_full = train_df[feat_cols]
                    X_test_full = test_df[feat_cols]

                    selected_cols = select_top_features_auc(X_train_full, y_train, FEATURE_SELECTION_TOP_K)
                    if len(selected_cols) == 0:
                        continue

                    for c in selected_cols:
                        used_features_counter[c] += 1

                    X_train = X_train_full[selected_cols]
                    X_test = X_test_full[selected_cols]

                    try:
                        fitted_model, y_prob_train = fit_predict_model(model, X_train, y_train, X_train)
                        best_thr, _ = threshold_search(y_train.values, y_prob_train, THRESHOLD_GRID)

                        _, y_prob_test = fit_predict_model(model, X_train, y_train, X_test)
                        y_pred_test = (y_prob_test >= best_thr).astype(int)
                        metrics = metric_bundle(y_test.values, y_pred_test, y_prob_test)

                        fold_metrics.append({
                            "fold_id": fold_id,
                            "threshold": best_thr,
                            **metrics,
                            "n_train": len(train_df),
                            "n_test": len(test_df),
                        })

                        pred_fold = pd.DataFrame({
                            "event_id": test_df["event_id"].values,
                            "event_date": test_df["event_date"].values,
                            "horizon": horizon,
                            "feature_set": feat_name,
                            "model": model_name,
                            "fold_id": fold_id,
                            "threshold": best_thr,
                            "y_true": y_test.values,
                            "y_prob": y_prob_test,
                            "y_pred": y_pred_test,
                        })
                        pred_rows.append(pred_fold)

                        final_model, _ = fit_predict_model(model, X_train, y_train, X_train)
                        imp = extract_importances(final_model, selected_cols)
                        if len(imp) > 0:
                            imp["horizon"] = horizon
                            imp["feature_set"] = feat_name
                            imp["model"] = model_name
                            imp["fold_id"] = fold_id
                            featimp_rows.append(imp)

                    except Exception as e:
                        print(f"Model failed | h={horizon} feat={feat_name} model={model_name} fold={fold_id} err={e}")

                if len(fold_metrics) == 0:
                    continue

                fold_df = pd.DataFrame(fold_metrics)
                results_rows.append({
                    "horizon": horizon,
                    "feature_set": feat_name,
                    "model": model_name,
                    "n_folds": len(fold_df),
                    "accuracy_mean": fold_df["accuracy"].mean(),
                    "accuracy_std": fold_df["accuracy"].std(ddof=0),
                    "balanced_accuracy_mean": fold_df["balanced_accuracy"].mean(),
                    "balanced_accuracy_std": fold_df["balanced_accuracy"].std(ddof=0),
                    "f1_mean": fold_df["f1"].mean(),
                    "f1_std": fold_df["f1"].std(ddof=0),
                    "precision_mean": fold_df["precision"].mean(),
                    "recall_mean": fold_df["recall"].mean(),
                    "roc_auc_mean": fold_df["roc_auc"].mean(),
                    "roc_auc_std": fold_df["roc_auc"].std(ddof=0),
                    "avg_threshold": fold_df["threshold"].mean(),
                    "avg_n_train": fold_df["n_train"].mean(),
                    "avg_n_test": fold_df["n_test"].mean(),
                    "top_features_used": ", ".join([x for x, _ in used_features_counter.most_common(8)]),
                })

    results_df = pd.DataFrame(results_rows)
    preds_df = pd.concat(pred_rows, ignore_index=True) if pred_rows else pd.DataFrame()
    featimp_df = pd.concat(featimp_rows, ignore_index=True) if featimp_rows else pd.DataFrame()

    return results_df, preds_df, featimp_df


def run_class_imbalance_robustness(master_df: pd.DataFrame, robustness_dir: str):
   
    print("Running class imbalance robustness analysis...")
    ensure_dir(robustness_dir)

    results_bal, preds_bal, featimp_bal = run_modeling_balanced(master_df)

    if len(results_bal):
        results_bal.to_csv(os.path.join(robustness_dir, "balanced_ablation_results.csv"), index=False)

        best_bal = (
            results_bal.sort_values(
                ["horizon", "roc_auc_mean", "f1_mean", "balanced_accuracy_mean"],
                ascending=[True, False, False, False]
            )
            .groupby("horizon")
            .head(1)
            .reset_index(drop=True)
        )
        best_bal["class_weight"] = "balanced"
        best_bal.to_csv(os.path.join(robustness_dir, "balanced_best_configs.csv"), index=False)

    if len(preds_bal):
        preds_bal.to_csv(os.path.join(robustness_dir, "balanced_predictions.csv"), index=False)

    if len(featimp_bal):
        featimp_bal.to_csv(os.path.join(robustness_dir, "balanced_feature_importances.csv"), index=False)

    print(f"Class imbalance robustness outputs saved in: {robustness_dir}")
    return results_bal, preds_bal, featimp_bal

def summarize_horizon_robustness(results_df: pd.DataFrame, out_path: str):
   
    if len(results_df) == 0:
        pd.DataFrame().to_csv(out_path, index=False)
        return pd.DataFrame()

    best_per_horizon = (
        results_df.sort_values(
            ["horizon", "roc_auc_mean", "f1_mean", "balanced_accuracy_mean"],
            ascending=[True, False, False, False]
        )
        .groupby("horizon")
        .head(1)
        .reset_index(drop=True)
    )

    cols = [
        "horizon", "feature_set", "model", "n_folds",
        "accuracy_mean", "balanced_accuracy_mean", "f1_mean",
        "precision_mean", "recall_mean", "roc_auc_mean",
        "accuracy_std", "balanced_accuracy_std", "f1_std", "roc_auc_std",
        "avg_threshold", "top_features_used"
    ]
    cols = [c for c in cols if c in best_per_horizon.columns]
    best_per_horizon[cols].to_csv(out_path, index=False)
    return best_per_horizon[cols]


def evaluate_predictions_by_group(preds_df: pd.DataFrame, group_cols):
   
    rows = []
    if len(preds_df) == 0:
        return pd.DataFrame()

    for keys, g in preds_df.groupby(group_cols):
        if not isinstance(keys, tuple):
            keys = (keys,)

        if len(g["y_true"].unique()) < 2:
            auc = np.nan
        else:
            try:
                auc = roc_auc_score(g["y_true"], g["y_prob"])
            except Exception:
                auc = np.nan

        metrics = {
            "n_obs": len(g),
            "accuracy": accuracy_score(g["y_true"], g["y_pred"]),
            "balanced_accuracy": balanced_accuracy_score(g["y_true"], g["y_pred"]),
            "f1": f1_score(g["y_true"], g["y_pred"], zero_division=0),
            "precision": precision_score(g["y_true"], g["y_pred"], zero_division=0),
            "recall": recall_score(g["y_true"], g["y_pred"], zero_division=0),
            "roc_auc": auc,
        }

        row = {col: val for col, val in zip(group_cols, keys)}
        row.update(metrics)
        rows.append(row)

    return pd.DataFrame(rows)


def run_temporal_stability_analysis(preds_df: pd.DataFrame, robustness_dir: str):
 

    print("Running temporal stability robustness analysis...")
    ensure_dir(robustness_dir)

    if len(preds_df) == 0:
        pd.DataFrame().to_csv(os.path.join(robustness_dir, "temporal_stability_metrics.csv"), index=False)
        return pd.DataFrame()

    df = preds_df.copy()
    df["event_date"] = pd.to_datetime(df["event_date"])
    split_dt = pd.to_datetime(TEMPORAL_SPLIT_DATE)

    df["period"] = np.where(df["event_date"] < split_dt, "early_period", "late_period")

    grouped = evaluate_predictions_by_group(
        df,
        ["period", "horizon", "feature_set", "model"]
    )
    grouped.to_csv(os.path.join(robustness_dir, "temporal_stability_metrics.csv"), index=False)

    best_period = (
        grouped.sort_values(
            ["period", "horizon", "roc_auc", "f1", "balanced_accuracy"],
            ascending=[True, True, False, False, False]
        )
        .groupby(["period", "horizon"])
        .head(1)
        .reset_index(drop=True)
    )
    best_period.to_csv(os.path.join(robustness_dir, "temporal_stability_best_configs.csv"), index=False)
    return best_period


def run_feature_stability_analysis(featimp_df: pd.DataFrame, robustness_dir: str):
    
    print("Running feature stability robustness analysis...")
    ensure_dir(robustness_dir)

    if len(featimp_df) == 0:
        pd.DataFrame().to_csv(os.path.join(robustness_dir, "feature_stability_overall.csv"), index=False)
        pd.DataFrame().to_csv(os.path.join(robustness_dir, "feature_stability_by_horizon.csv"), index=False)
        return pd.DataFrame(), pd.DataFrame()

    df = featimp_df.copy()

    df["rank_in_fold"] = df.groupby(
        ["horizon", "feature_set", "model", "fold_id"]
    )["importance"].rank(method="first", ascending=False)

    top_df = df[df["rank_in_fold"] <= ROBUST_TOP_N_FEATURES].copy()

    overall = (
        top_df.groupby("feature")
        .agg(
            top_n_appearances=("feature", "size"),
            mean_importance=("importance", "mean"),
            median_importance=("importance", "median"),
            horizons_present=("horizon", "nunique"),
            models_present=("model", "nunique"),
            feature_sets_present=("feature_set", "nunique"),
        )
        .reset_index()
        .sort_values(["top_n_appearances", "mean_importance"], ascending=[False, False])
    )
    overall.to_csv(os.path.join(robustness_dir, "feature_stability_overall.csv"), index=False)

    by_horizon = (
        top_df.groupby(["horizon", "feature"])
        .agg(
            top_n_appearances=("feature", "size"),
            mean_importance=("importance", "mean"),
            models_present=("model", "nunique"),
            feature_sets_present=("feature_set", "nunique"),
        )
        .reset_index()
        .sort_values(["horizon", "top_n_appearances", "mean_importance"], ascending=[True, False, False])
    )
    by_horizon.to_csv(os.path.join(robustness_dir, "feature_stability_by_horizon.csv"), index=False)

    return overall, by_horizon


def build_models_balanced():
   
    models = {
        "logreg_l2_bal": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(
                penalty="l2",
                C=1.0,
                class_weight="balanced",
                max_iter=4000,
                random_state=RANDOM_SEED
            ))
        ]),
        "logreg_l1_bal": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(
                penalty="l1",
                solver="liblinear",
                C=0.6,
                class_weight="balanced",
                max_iter=4000,
                random_state=RANDOM_SEED
            ))
        ]),
        "logreg_elastic_bal": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(
                penalty="elasticnet",
                solver="saga",
                l1_ratio=0.50,
                C=0.8,
                class_weight="balanced",
                max_iter=5000,
                random_state=RANDOM_SEED
            ))
        ]),
        "rf_bal": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", RandomForestClassifier(
                n_estimators=350,
                max_depth=5,
                min_samples_leaf=3,
                class_weight="balanced",
                random_state=RANDOM_SEED
            ))
        ]),
        "gb_bal": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", GradientBoostingClassifier(
                n_estimators=120,
                learning_rate=0.05,
                max_depth=2,
                random_state=RANDOM_SEED
            ))
        ]),
    }
    return models


def run_modeling_balanced(master_df: pd.DataFrame):
 
    print("Running class-imbalance robustness (balanced class weights)...")
    results_rows = []
    pred_rows = []
    featimp_rows = []

    feature_sets = get_feature_sets(master_df)
    models = build_models_balanced()

    for horizon in sorted(master_df["horizon"].unique()):
        df_h = master_df[master_df["horizon"] == horizon].copy().sort_values("event_date").reset_index(drop=True)
        if len(df_h) < (MIN_TRAIN_EVENTS + TEST_BLOCK_SIZE):
            print(f"Skipping horizon={horizon}: insufficient events ({len(df_h)})")
            continue

        y_all = df_h["persistence_label"].astype(int)
        splits = generate_walk_forward_splits(df_h, MIN_TRAIN_EVENTS, TEST_BLOCK_SIZE)

        for feat_name, feat_cols in feature_sets.items():
            feat_cols = [c for c in feat_cols if c in df_h.columns]
            if len(feat_cols) == 0:
                continue

            for model_name, model in models.items():
                fold_metrics = []
                used_features_counter = Counter()

                for fold_id, (train_idx, test_idx) in enumerate(splits, start=1):
                    train_df = df_h.iloc[train_idx].copy()
                    test_df = df_h.iloc[test_idx].copy()

                    y_train = train_df["persistence_label"].astype(int)
                    y_test = test_df["persistence_label"].astype(int)

                    if y_train.nunique() < 2 or y_test.nunique() < 1:
                        continue

                    X_train_full = train_df[feat_cols]
                    X_test_full = test_df[feat_cols]

                    selected_cols = select_top_features_auc(X_train_full, y_train, FEATURE_SELECTION_TOP_K)
                    if len(selected_cols) == 0:
                        continue

                    for c in selected_cols:
                        used_features_counter[c] += 1

                    X_train = X_train_full[selected_cols]
                    X_test = X_test_full[selected_cols]

                    try:
                        fitted_model, y_prob_train = fit_predict_model(model, X_train, y_train, X_train)
                        best_thr, _ = threshold_search(y_train.values, y_prob_train, THRESHOLD_GRID)

                        _, y_prob_test = fit_predict_model(model, X_train, y_train, X_test)
                        y_pred_test = (y_prob_test >= best_thr).astype(int)
                        metrics = metric_bundle(y_test.values, y_pred_test, y_prob_test)

                        fold_metrics.append({
                            "fold_id": fold_id,
                            "threshold": best_thr,
                            **metrics,
                            "n_train": len(train_df),
                            "n_test": len(test_df),
                        })

                        pred_fold = pd.DataFrame({
                            "event_id": test_df["event_id"].values,
                            "event_date": test_df["event_date"].values,
                            "horizon": horizon,
                            "feature_set": feat_name,
                            "model": model_name,
                            "fold_id": fold_id,
                            "threshold": best_thr,
                            "y_true": y_test.values,
                            "y_prob": y_prob_test,
                            "y_pred": y_pred_test,
                        })
                        pred_rows.append(pred_fold)

                        final_model, _ = fit_predict_model(model, X_train, y_train, X_train)
                        imp = extract_importances(final_model, selected_cols)
                        if len(imp) > 0:
                            imp["horizon"] = horizon
                            imp["feature_set"] = feat_name
                            imp["model"] = model_name
                            imp["fold_id"] = fold_id
                            featimp_rows.append(imp)

                    except Exception as e:
                        print(f"Model failed | h={horizon} feat={feat_name} model={model_name} fold={fold_id} err={e}")

                if len(fold_metrics) == 0:
                    continue

                fold_df = pd.DataFrame(fold_metrics)
                results_rows.append({
                    "horizon": horizon,
                    "feature_set": feat_name,
                    "model": model_name,
                    "n_folds": len(fold_df),
                    "accuracy_mean": fold_df["accuracy"].mean(),
                    "accuracy_std": fold_df["accuracy"].std(ddof=0),
                    "balanced_accuracy_mean": fold_df["balanced_accuracy"].mean(),
                    "balanced_accuracy_std": fold_df["balanced_accuracy"].std(ddof=0),
                    "f1_mean": fold_df["f1"].mean(),
                    "f1_std": fold_df["f1"].std(ddof=0),
                    "precision_mean": fold_df["precision"].mean(),
                    "recall_mean": fold_df["recall"].mean(),
                    "roc_auc_mean": fold_df["roc_auc"].mean(),
                    "roc_auc_std": fold_df["roc_auc"].std(ddof=0),
                    "avg_threshold": fold_df["threshold"].mean(),
                    "avg_n_train": fold_df["n_train"].mean(),
                    "avg_n_test": fold_df["n_test"].mean(),
                    "top_features_used": ", ".join([x for x, _ in used_features_counter.most_common(8)]),
                })

    results_df = pd.DataFrame(results_rows)
    preds_df = pd.concat(pred_rows, ignore_index=True) if pred_rows else pd.DataFrame()
    featimp_df = pd.concat(featimp_rows, ignore_index=True) if featimp_rows else pd.DataFrame()

    return results_df, preds_df, featimp_df


def run_class_imbalance_robustness(master_df: pd.DataFrame, robustness_dir: str):
  
    print("Running class imbalance robustness analysis...")
    ensure_dir(robustness_dir)

    results_bal, preds_bal, featimp_bal = run_modeling_balanced(master_df)

    if len(results_bal):
        results_bal.to_csv(os.path.join(robustness_dir, "balanced_ablation_results.csv"), index=False)

        best_bal = (
            results_bal.sort_values(
                ["horizon", "roc_auc_mean", "f1_mean", "balanced_accuracy_mean"],
                ascending=[True, False, False, False]
            )
            .groupby("horizon")
            .head(1)
            .reset_index(drop=True)
        )
        best_bal["class_weight"] = "balanced"
        best_bal.to_csv(os.path.join(robustness_dir, "balanced_best_configs.csv"), index=False)

    if len(preds_bal):
        preds_bal.to_csv(os.path.join(robustness_dir, "balanced_predictions.csv"), index=False)

    if len(featimp_bal):
        featimp_bal.to_csv(os.path.join(robustness_dir, "balanced_feature_importances.csv"), index=False)

    print(f"Class imbalance robustness outputs saved in: {robustness_dir}")
    return results_bal, preds_bal, featimp_bal
def write_robustness_summary_md(
    robustness_dir: str,
    horizon_best_df: pd.DataFrame,
    alpha_best_df: pd.DataFrame,
    temporal_best_df: pd.DataFrame,
    feature_stability_df: pd.DataFrame,
):
    lines = []
    lines.append("# Robustness Analysis Summary")
    lines.append("")

    if len(horizon_best_df):
        lines.append("## Best Main Results by Horizon")
        lines.append("")
        lines.append(horizon_best_df.to_markdown(index=False))
        lines.append("")

    if len(alpha_best_df):
        lines.append("## Threshold Sensitivity (Best Configs by Alpha and Horizon)")
        lines.append("")
        lines.append(alpha_best_df.to_markdown(index=False))
        lines.append("")

    if len(temporal_best_df):
        lines.append("## Temporal Stability (Early vs Late Period)")
        lines.append("")
        lines.append(temporal_best_df.to_markdown(index=False))
        lines.append("")

    if len(feature_stability_df):

        lines.append("## Most Stable Features")
        lines.append("")
        lines.append(feature_stability_df.head(20).to_markdown(index=False))
        lines.append("")

    with open(os.path.join(robustness_dir, "robustness_summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


import numpy as np
import pandas as pd
import warnings
from arch import arch_model
from sklearn.metrics import (
    roc_auc_score,
    f1_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    accuracy_score,
)

warnings.filterwarnings("ignore")


def fit_garch_forecast(returns_series: pd.Series, event_date, horizon: int, min_obs: int = 126):
   
    # Use only pre-event returns to avoid lookahead
    pre_event = returns_series[returns_series.index < event_date].dropna()

    if len(pre_event) < min_obs:
        return np.nan

    # Scale to percentage returns for numerical stability
    r = pre_event * 100.0

    try:
        am = arch_model(r, vol="Garch", p=1, q=1, dist="Normal", rescale=False)
        res = am.fit(disp="off", show_warning=False)

        # Forecast h steps ahead
        fc = res.forecast(horizon=horizon, reindex=False)
        # fc.variance is a DataFrame with shape (1, horizon)
        var_forecasts = fc.variance.values[0]  # shape (horizon,)

        ann_vol_forecasts = np.sqrt(var_forecasts / 10000.0 * 252)
        return float(np.mean(ann_vol_forecasts))

    except Exception:
        return np.nan


def run_garch_baseline(master_df: pd.DataFrame, market_feat_df: pd.DataFrame):
   

    # Pull benchmark log returns from market_feat_df
    if "bm_ret_1d" not in market_feat_df.columns:
        print("  bm_ret_1d not found in market_feat_df. Skipping GARCH baseline.")
        return pd.DataFrame()

    bm_returns = market_feat_df["bm_ret_1d"].dropna()

    results_rows = []

    for horizon in sorted(master_df["horizon"].unique()):
        df_h = (
            master_df[master_df["horizon"] == horizon]
            .copy()
            .sort_values("event_date")
            .reset_index(drop=True)
        )

        n = len(df_h)
        if n < (MIN_TRAIN_EVENTS + TEST_BLOCK_SIZE):
            print(f"  Skipping horizon={horizon}: insufficient events ({n})")
            continue

        # Generate same walk-forward splits as main experiment
        splits = generate_walk_forward_splits(df_h, MIN_TRAIN_EVENTS, TEST_BLOCK_SIZE)

        # Pre-compute GARCH vol forecasts for all events
        garch_forecasts = []
        for _, row in df_h.iterrows():
            event_date = pd.to_datetime(row["event_date"])
            forecast_vol = fit_garch_forecast(bm_returns, event_date, horizon)
            garch_forecasts.append(forecast_vol)

        df_h["garch_forecast_vol"] = garch_forecasts

        # Drop events where GARCH failed
        valid_mask = df_h["garch_forecast_vol"].notna()
        if valid_mask.sum() < (MIN_TRAIN_EVENTS + TEST_BLOCK_SIZE):
            print(f"  Too many GARCH failures for horizon={horizon}. Skipping.")
            continue

        fold_metrics = []

        for fold_id, (train_idx, test_idx) in enumerate(splits, start=1):
            train_df = df_h.iloc[train_idx].copy()
            test_df = df_h.iloc[test_idx].copy()

            # Drop rows where GARCH failed
            train_df = train_df.dropna(subset=["garch_forecast_vol"])
            test_df = test_df.dropna(subset=["garch_forecast_vol"])

            if len(train_df) < 5 or len(test_df) == 0:
                continue

            y_train = train_df["persistence_label"].astype(int).values
            y_test = test_df["persistence_label"].astype(int).values

            if len(np.unique(y_train)) < 2 or len(np.unique(y_test)) < 1:
                continue

            x_train = train_df["garch_forecast_vol"].values
            x_test = test_df["garch_forecast_vol"].values

            # Threshold selection on training fold:
            # sweep percentile thresholds of the training forecast distribution
            best_thr = np.median(x_train)
            best_score = -1

            for pct in np.arange(20, 85, 5):
                thr = np.nanpercentile(x_train, pct)
                y_pred_tr = (x_train >= thr).astype(int)
                if len(np.unique(y_pred_tr)) < 2:
                    continue
                f1 = f1_score(y_train, y_pred_tr, zero_division=0)
                ba = balanced_accuracy_score(y_train, y_pred_tr)
                score = 0.60 * f1 + 0.40 * ba
                if score > best_score:
                    best_score = score
                    best_thr = thr

            # Apply threshold to test fold
            y_pred_test = (x_test >= best_thr).astype(int)

            try:
                auc = roc_auc_score(y_test, x_test)
            except Exception:
                auc = np.nan

            fold_metrics.append({
                "fold_id": fold_id,
                "threshold": best_thr,
                "n_train": len(train_df),
                "n_test": len(test_df),
                "accuracy": accuracy_score(y_test, y_pred_test),
                "balanced_accuracy": balanced_accuracy_score(y_test, y_pred_test),
                "f1": f1_score(y_test, y_pred_test, zero_division=0),
                "precision": precision_score(y_test, y_pred_test, zero_division=0),
                "recall": recall_score(y_test, y_pred_test, zero_division=0),
                "roc_auc": auc,
            })

        if not fold_metrics:
            continue

        fold_df = pd.DataFrame(fold_metrics)

        results_rows.append({
            "horizon": horizon,
            "baseline": "GARCH(1,1)",
            "n_folds": len(fold_df),
            "avg_n_train": fold_df["n_train"].mean(),
            "avg_n_test": fold_df["n_test"].mean(),
            "accuracy_mean": fold_df["accuracy"].mean(),
            "accuracy_std": fold_df["accuracy"].std(ddof=0),
            "balanced_accuracy_mean": fold_df["balanced_accuracy"].mean(),
            "balanced_accuracy_std": fold_df["balanced_accuracy"].std(ddof=0),
            "f1_mean": fold_df["f1"].mean(),
            "f1_std": fold_df["f1"].std(ddof=0),
            "precision_mean": fold_df["precision"].mean(),
            "recall_mean": fold_df["recall"].mean(),
            "roc_auc_mean": fold_df["roc_auc"].mean(),
            "roc_auc_std": fold_df["roc_auc"].std(ddof=0),
        })

        print(f"  horizon={horizon}: {len(fold_df)} folds, "
              f"mean AUC={results_rows[-1]['roc_auc_mean']:.3f}")

    if not results_rows:
        print("  No GARCH baseline results produced.")
        return pd.DataFrame()

    return pd.DataFrame(results_rows)
if __name__ == "__main__":
    main()