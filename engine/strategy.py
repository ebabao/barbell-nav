# -*- coding: utf-8 -*-
"""哑铃策略引擎 · 推荐均衡档（债底仓 30% + 风险腿目标波动 10%）。

规则（与研究报告口径一致）：
  - 资产池：红利低波全收益(H20269)、创业板指(399006)、沪金主连(AU0)、
            中证全债(H11001)、中证短融(H11014)；
  - 每月首个交易日调仓；信号取上一交易日收盘（月末信号、次月首日执行，无未来函数）；
  - 固定债券底仓 30%（中证全债）；
  - 风险腿预算池 = 70%，按红利低波/创业板/黄金过去 60 日年化波动率倒数归一化分配；
  - 波动率门控：风险腿组合预期年化波动 pv 超过目标 TV=10% 时，
    按 TV/pv 等比缩放，超出部分转入中证短融（不加杠杆）；
  - 趋势门控：创业板收盘价跌破其 200 日均线时，创业板份额转入中证短融；
  - 单边交易成本 0.05%，按权重变动绝对值之和 × 成本计。

纯函数式实现：数据通过参数传入，便于回归测试与每日增量回放。
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

DIV = "div"
CYB = "cyb"
AU = "au"
BOND = "bond"
SHORT = "short"
ASSETS = [DIV, CYB, AU, BOND, SHORT]
RISKY = [DIV, CYB, AU]

TRADING_DAYS = 252
VOL_WINDOW = 60
MA_WINDOW = 200
BOND_W = 0.30
TARGET_VOL = 0.10
COST = 0.0005
START = "2011-04-01"

NAMES = {
    DIV: ("红利低波全收益", "H20269", "股票/左端防御"),
    CYB: ("创业板指", "399006", "股票/右端进攻"),
    AU: ("沪金主连", "AU0", "商品/右端进攻"),
    BOND: ("中证全债", "H11001", "债券/压舱石"),
    SHORT: ("中证短融", "H11014", "现金/短债"),
}

# 可实盘 ETF 映射（价格口径：红利 / 创业板 / 黄金 / 国债 / 短融，均为上交所/深交所场内 ETF）
ETF_NAMES = {
    DIV: ("华泰柏瑞红利低波ETF", "512890", "股票/左端防御"),
    CYB: ("易方达创业板ETF", "159915", "股票/右端进攻"),
    AU: ("易方达黄金ETF", "159934", "商品/右端进攻"),
    BOND: ("国债ETF", "511010", "债券/压舱石"),
    SHORT: ("短融ETF", "511360", "现金/短债"),
}
ETF_FILES = {
    DIV: "512890.csv",
    CYB: "159915.csv",
    AU: "159934.csv",
    BOND: "511010.csv",
    SHORT: "511360.csv",
}
# 512890 于 2021-10-25 份额折算（约 2.05:1），新浪行情为未复权价，需按折算前后比例还原
SPLIT_ADJUSTMENTS = {
    DIV: ("2021-10-25", "2021-10-21", 0.0024),  # (折算日, 前一日, 折算日指数涨幅)
}
ETF_DIVIDEND_FILES = {
    DIV: "div_512890.csv",
    BOND: "div_511010.csv",
}


def _read_csi(path: str) -> pd.Series:
    d = pd.read_csv(path)
    d["日期"] = pd.to_datetime(d["日期"])
    return d.set_index("日期")["收盘"].astype(float).sort_index().dropna()


def _read_sina_index(path: str) -> pd.Series:
    d = pd.read_csv(path)
    d["date"] = pd.to_datetime(d["date"])
    return d.set_index("date")["close"].astype(float).sort_index().dropna()


def _read_sina_futures(path: str) -> pd.Series:
    d = pd.read_csv(path)
    d["日期"] = pd.to_datetime(d["日期"])
    return d.set_index("日期")["收盘价"].astype(float).sort_index().dropna()


def load_raw(raw_dir: str = "data/raw") -> dict[str, pd.Series]:
    return {
        DIV: _read_csi(f"{raw_dir}/H20269.csv"),
        CYB: _read_sina_index(f"{raw_dir}/sz399006.csv"),
        AU: _read_sina_futures(f"{raw_dir}/AU0.csv"),
        BOND: _read_csi(f"{raw_dir}/H11001.csv"),
        SHORT: _read_csi(f"{raw_dir}/H11014.csv"),
    }


def _read_etf_series(raw_dir: str, asset: str, total_return: bool = False) -> pd.Series:
    """读取单只 ETF 未复权收盘价，按需还原份额折算并加回累计分红。"""
    d = pd.read_csv(f"{raw_dir}/{ETF_FILES[asset]}")
    d["date"] = pd.to_datetime(d["date"])
    s = d.set_index("date")["close"].astype(float).sort_index().dropna()
    if asset in SPLIT_ADJUSTMENTS:
        cut, prev, idx_ret = SPLIT_ADJUSTMENTS[asset]
        cut, prev = pd.Timestamp(cut), pd.Timestamp(prev)
        scale = float(s.loc[cut]) / float(s.loc[:prev].iloc[-1]) / (1.0 + idx_ret)
        s = s.copy()
        s.loc[:prev] = s.loc[:prev] * scale
    if total_return and asset in ETF_DIVIDEND_FILES:
        div_path = f"{raw_dir}/{ETF_DIVIDEND_FILES[asset]}"
        if os.path.exists(div_path):
            dv = pd.read_csv(div_path)
            if len(dv):
                dv["累计分红"] = pd.to_numeric(dv["累计分红"], errors="coerce")
                cum = dv.set_index(pd.to_datetime(dv["日期"]))["累计分红"].sort_index()
                s = s + cum.reindex(s.index).ffill().fillna(0.0)
    return s


def load_etf_raw(raw_dir: str = "data/raw", total_return: bool = False) -> dict[str, pd.Series]:
    """加载可实盘 ETF 版五类资产价格。

    total_return=False：价格口径（券商场内实际可成交价，不含分红）；
    total_return=True：加回累计分红的近似全收益口径（折算与除息已还原）。
    """
    return {a: _read_etf_series(raw_dir, a, total_return=total_return) for a in ASSETS}


def run_all_etf(raw_dir: str = "data/raw", start: str = "2020-09-25",
                total_return: bool = False) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    """可实盘 ETF 版完整回放（受 511360 短融ETF 起始日 2020-09-25 约束）。"""
    raw = load_etf_raw(raw_dir, total_return=total_return)
    px = build_frame(raw, start)
    out = backtest(px)
    m = perf(out["equity"], cash=px[SHORT])
    return out, m, px


def build_frame(raw: dict[str, pd.Series], start: str = START) -> pd.DataFrame:
    """对齐全部资产（取并集、前向填充），返回 start 之后的日频价格表。"""
    idx = None
    for s in raw.values():
        idx = s.index if idx is None else idx.union(s.index)
    idx = idx[idx >= pd.Timestamp(start)]
    df = pd.DataFrame({a: raw[a].reindex(idx).ffill() for a in ASSETS})
    return df.dropna()


def target_weights(hist: pd.DataFrame, bond_w: float = BOND_W,
                   tv: float = TARGET_VOL, window: int = VOL_WINDOW,
                   ma_window: int = MA_WINDOW) -> dict[str, float]:
    """根据历史价格（截至信号日收盘）计算目标权重。"""
    if len(hist) < max(window, ma_window) + 1:
        return {a: 0.0 for a in ASSETS} | {BOND: 0.5, SHORT: 0.5}
    rets = hist[RISKY].pct_change().tail(window).dropna()
    if len(rets) < window:
        return {a: 0.0 for a in ASSETS} | {BOND: 0.5, SHORT: 0.5}
    sig = rets.std().values * np.sqrt(TRADING_DAYS)
    inv = 1.0 / np.maximum(sig, 0.05)
    wr = inv / inv.sum()
    cov = rets.cov().values * TRADING_DAYS
    pv = float(np.sqrt(wr @ cov @ wr))
    budget = (1.0 - bond_w) * min(1.0, tv / max(pv, 1e-6))
    w = {a: float(wi * budget) for a, wi in zip(RISKY, wr)}
    w[SHORT] = 0.0
    cyb = hist[CYB].dropna()
    above = len(cyb) >= ma_window and float(cyb.iloc[-1]) > float(cyb.tail(ma_window).mean())
    if not above:
        w[SHORT] += w.pop(CYB, 0.0)
    w[BOND] = bond_w
    w[SHORT] += 1.0 - sum(w.values())
    # 数值保护
    w = {a: max(0.0, float(w.get(a, 0.0))) for a in ASSETS}
    tot = sum(w.values())
    if tot > 0:
        w = {a: v / tot for a, v in w.items()}
    return w


def backtest(px: pd.DataFrame, cost: float = COST, bond_w: float = BOND_W,
             tv: float = TARGET_VOL, window: int = VOL_WINDOW,
             ma_window: int = MA_WINDOW, start: str | None = None) -> pd.DataFrame:
    """按月调仓回测，返回 equity / 各资产权重 / 换手率 / 是否调仓日。"""
    if start is not None:
        px = px.loc[pd.Timestamp(start):]
    idx = px.index
    rets = px[ASSETS].pct_change().fillna(0.0)
    periods = idx.to_period("M")

    eq = pd.Series(1.0, index=idx)
    w_cols = {f"w_{a}": pd.Series(np.nan, index=idx) for a in ASSETS}
    turn = pd.Series(0.0, index=idx)
    cur = 1.0
    vals = None
    wprev = None

    for i, t in enumerate(idx):
        if i == 0 or periods[i] != periods[i - 1]:
            # 信号取上一交易日收盘（t 之前），T 日执行
            hist = px.iloc[:i]
            w = target_weights(hist, bond_w, tv, window, ma_window)
            wv = pd.Series({a: w[a] for a in ASSETS})
            traded = float((wv - (wprev if wprev is not None else pd.Series(0.0, index=ASSETS))).abs().sum())
            if wprev is not None and cost > 0:
                cur *= 1.0 - cost * traded
            turn.iloc[i] = traded
            wprev = wv.copy()
            vals = cur * wv
            for a in ASSETS:
                w_cols[f"w_{a}"].iloc[i] = wv[a]
        vals = vals * (1.0 + rets.loc[t])
        cur = float(vals.sum())
        eq.iloc[i] = cur

    out = pd.DataFrame({"equity": eq, **w_cols, "turnover": turn})
    for c in list(w_cols):
        out[c] = out[c].ffill()
    return out


def perf(eq: pd.Series, cash: pd.Series | None = None) -> dict:
    """绩效指标；若给定 cash（短融）则夏普按超额短融口径。"""
    eq = eq.dropna()
    yrs = (eq.index[-1] - eq.index[0]).days / 365.25
    r = eq.pct_change().dropna()
    dd = eq / eq.cummax() - 1.0
    cagr = (eq.iloc[-1] / eq.iloc[0]) ** (1.0 / yrs) - 1.0
    ann = eq.resample("YE").last().pct_change().dropna()
    if cash is not None:
        rf = cash.pct_change().reindex(r.index).fillna(0.0)
        ex = r - rf
        sharpe = float(ex.mean() / r.std() * np.sqrt(TRADING_DAYS)) if r.std() > 0 else float("nan")
        rf_ann = float((1.0 + rf).prod() ** (1.0 / yrs) - 1.0)
    else:
        sharpe = float(r.mean() / r.std() * np.sqrt(TRADING_DAYS)) if r.std() > 0 else float("nan")
        rf_ann = 0.0
    return {
        "start": str(eq.index[0].date()),
        "end": str(eq.index[-1].date()),
        "years": round(yrs, 2),
        "cagr": round(float(cagr * 100), 2),
        "vol": round(float(r.std() * np.sqrt(TRADING_DAYS) * 100), 2),
        "mdd": round(float(dd.min() * 100), 2),
        "sharpe": round(sharpe, 4),
        "sharpe_excess": round(sharpe, 4),
        "rf_cash_ann": round(rf_ann * 100, 2),
        "calmar": round(float(cagr / abs(dd.min())), 4) if dd.min() < 0 else None,
        "total": round(float((eq.iloc[-1] / eq.iloc[0] - 1.0) * 100), 2),
        "pos_years": int((ann > 0).sum()),
        "n_years": int(len(ann)),
    }


def run_all(raw_dir: str = "data/raw", start: str = START) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    raw = load_raw(raw_dir)
    px = build_frame(raw, start)
    out = backtest(px)
    cash = px[SHORT]
    m = perf(out["equity"], cash=cash)
    return out, m, px
