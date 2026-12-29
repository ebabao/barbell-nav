# -*- coding: utf-8 -*-
"""生成哑铃策略看板同源数据接口（nav / weights / signal / meta / sync_audit + csv）。

默认主口径为「可实盘 ETF 版」（512890 / 159915 / 159934 / 511010 / 511360，分红还原总收益），
同时输出指数版对照（_idx.json）；两套接口均由同一套策略引擎回放生成。

幂等：接口内容（含数据指纹）未变化时不重写文件，避免每日无意义提交。
同步审计：读取 scripts/update_data.py 写出的 data/_update_result.json 并追加到
data/sync_audit.json，保留最近 60 条记录。
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "engine"))
import strategy as S  # noqa: E402

DATA = os.path.join(ROOT, "data")
RAW = os.path.join(DATA, "raw")
TZ = dt.timezone(dt.timedelta(hours=8))
AUDIT_MAX = 60
UPDATE_RESULT = os.path.join(DATA, "_update_result.json")
SCHEMA = "barbell-nav"
ETF_BENCH = {S.DIV: 0.5, S.BOND: 0.5}

CLASS_MAP = {
    S.DIV: "股票/左端防御",
    S.CYB: "股票/右端进攻",
    S.AU: "商品/右端进攻",
    S.BOND: "债券/压舱石",
    S.SHORT: "现金/短债",
}


def _dump(name: str, obj) -> bool:
    """写入接口文件；内容未变化时跳过。返回是否写入。"""
    path = os.path.join(DATA, name)
    payload = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
    if os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as f:
                if f.read() == payload:
                    return False
        except OSError:
            pass
    with open(path, "w", encoding="utf-8") as f:
        f.write(payload)
    return True


def _metrics(eq: pd.Series, cash: pd.Series | None = None) -> dict:
    eq = eq.dropna()
    yrs = (eq.index[-1] - eq.index[0]).days / 365.25
    r = eq.pct_change().dropna()
    dd = eq / eq.cummax() - 1.0
    cagr = (eq.iloc[-1] / eq.iloc[0]) ** (1 / yrs) - 1
    monthly = eq.resample("ME").last().pct_change().dropna()
    if cash is not None:
        rf = cash.pct_change().reindex(r.index).fillna(0.0)
        ex = r - rf
        sharp = float(ex.mean() / r.std() * np.sqrt(S.TRADING_DAYS)) if r.std() > 0 else float("nan")
        rf_ann = float((1.0 + rf).prod() ** (1.0 / yrs) - 1.0)
    else:
        sharp = float(r.mean() / r.std() * np.sqrt(S.TRADING_DAYS)) if r.std() > 0 else float("nan")
        rf_ann = 0.0
    return {
        "total_return": round(float((eq.iloc[-1] / eq.iloc[0] - 1) * 100), 4),
        "cagr": round(float(cagr * 100), 4),
        "vol_ann": round(float(r.std() * np.sqrt(S.TRADING_DAYS) * 100), 4),
        "sharp": round(sharp, 4),
        "rf_cash_ann": round(rf_ann * 100, 4),
        "max_drawdown": round(float(-dd.min() * 100), 4),
        "calmar": round(float(cagr / abs(dd.min())), 4) if dd.min() < 0 else None,
        "final_nav": round(float(eq.iloc[-1] / eq.iloc[0]), 4),
        "month_win": round(float((monthly > 0).mean() * 100), 2),
        "trades": 0,
        "turnover": 0.0,
    }


def _rebalance_table(out: pd.DataFrame) -> list[dict]:
    """每月首个交易日（引擎调仓日）的完整调仓历史。"""
    periods = out.index.to_period("M")
    rows = []
    prev = None
    for i, t in enumerate(out.index):
        is_first = (i == 0) or (periods[i] != periods[i - 1])
        if not is_first:
            continue
        w = {a: float(out[f"w_{a}"].iloc[i]) for a in S.ASSETS}
        turn = float(out["turnover"].iloc[i])
        if prev is None:
            kind = "首次建仓"
        elif turn > 1e-9:
            kind = "月调仓"
        else:
            kind = "月调仓（权重不变）"
        rows.append({"date": t.strftime("%Y-%m-%d"),
                     **{f"w_{a}": round(w[a], 4) for a in S.ASSETS},
                     "turnover": round(turn * 100, 2), "kind": kind})
        prev = w
    return rows


def _benchmark_equity(px: pd.DataFrame, cost: float = S.COST) -> pd.Series:
    """基准：50% 红利低波 + 50% 国债，月频等权再平衡（同成本口径）。"""
    w = pd.Series(ETF_BENCH)
    rets = px[list(ETF_BENCH)].pct_change().fillna(0.0)
    periods = px.index.to_period("M")
    eq = pd.Series(1.0, index=px.index)
    cur, vals, wprev = 1.0, None, None
    for i, t in enumerate(px.index):
        if i == 0 or periods[i] != periods[i - 1]:
            if wprev is not None:
                cur *= 1.0 - cost * float((w - wprev).abs().sum())
            wprev = w.copy()
            vals = cur * w
        vals = vals * (1.0 + rets.loc[t])
        cur = float(vals.sum())
        eq.iloc[i] = cur
    return eq


def _yearly(nav_series: pd.Series) -> list[dict]:
    rows = []
    for y in sorted(set(nav_series.index.year)):
        sub = nav_series[nav_series.index.year == y]
        if len(sub) < 2:
            continue
        y_total = (sub.iloc[-1] / sub.iloc[0] - 1) * 100
        y_r = sub.pct_change().dropna()
        y_dd = (sub / sub.cummax() - 1.0).min() * 100
        rows.append({
            "year": int(y),
            "total_return_pct": round(float(y_total), 2),
            "annual_return_pct": round(float(y_total), 2),
            "max_drawdown_pct": round(float(-y_dd), 2),
            "return_dd_ratio": round(float(y_total / abs(y_dd)), 2) if y_dd < 0 else None,
            "std_pct": round(float(y_r.std() * np.sqrt(S.TRADING_DAYS) * 100), 2),
            "sharpe": round(float(y_r.mean() / y_r.std() * np.sqrt(S.TRADING_DAYS)), 2),
        })
    return rows


def _data_fingerprint(files: tuple[str, ...]) -> str:
    h = hashlib.sha256()
    for name in files:
        p = os.path.join(RAW, name)
        with open(p, "rb") as f:
            h.update(f.read())
    return h.hexdigest()[:16]


ETF_RAW_FILES = tuple(S.ETF_FILES.values()) + tuple(S.ETF_DIVIDEND_FILES.values())
IDX_RAW_FILES = ("H20269.csv", "H11001.csv", "H11014.csv", "sz399006.csv", "AU0.csv")


def _load_audit() -> dict:
    p = os.path.join(DATA, "sync_audit.json")
    if os.path.exists(p):
        try:
            with open(p, encoding="utf-8") as f:
                d = json.load(f)
            if isinstance(d, dict) and isinstance(d.get("runs"), list):
                return d
        except Exception:  # noqa: BLE001
            pass
    return {"runs": [], "last_run": None}


def _append_audit(audit: dict, result: dict | None) -> dict:
    now = dt.datetime.now(TZ).strftime("%Y-%m-%dT%H:%M:%S+08:00")
    if result:
        status = "ok" if result.get("status") == "ok" else result.get("status", "error")
        run_id = result.get("run_id") or ("sync-" + str(result.get("date", now[:10])).replace("-", ""))
        entry = {
            "run_id": run_id,
            "at": result.get("at") or now,
            "status": status,
            "source": result.get("source", "中证指数 / 新浪"),
            "new": int(result.get("new_rows_total", 0)),
            "fallback": bool(result.get("fallback", False)),
            "reconcile_pp": result.get("reconcile_pp", 0),
        }
    else:
        if audit.get("runs"):
            return audit
        run_id = "manual-" + now[:10].replace("-", "")
        entry = {"run_id": run_id, "at": now, "status": "ok", "source": "中证指数 / 新浪",
                 "new": 0, "fallback": False, "reconcile_pp": 0}
    runs = list(audit.get("runs", []))
    old = next((r for r in runs if r.get("run_id") == run_id), None)
    if old is not None and all(old.get(k) == entry[k] for k in
                               ("status", "source", "new", "fallback", "reconcile_pp")):
        entry["at"] = old.get("at", entry["at"])
    runs = [r for r in runs if r.get("run_id") != run_id]
    runs.append(entry)
    runs = runs[-AUDIT_MAX:]
    return {"schema": f"{SCHEMA}/sync_audit/v1", "runs": runs,
            "last_run": runs[-1]["at"] if runs else None}


def _write_csv(name: str, rows: list[dict], columns: list[str]) -> bool:
    path = os.path.join(DATA, name)
    text = pd.DataFrame(rows, columns=columns).to_csv(index=False)
    if os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as f:
                if f.read() == text:
                    return False
        except OSError:
            pass
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    return True


def _build_payload(out: pd.DataFrame, m: dict, px: pd.DataFrame, fp: str,
                   names: dict, raw_series: dict, tag: str) -> tuple[list[dict], dict]:
    """生成一套完整的 nav/weights/signal 接口对象。"""
    eq = out["equity"]
    bench_eq = _benchmark_equity(px)
    dates = [d.strftime("%Y-%m-%d") for d in out.index]
    nav_series = eq / eq.iloc[0]
    bench_series = bench_eq / bench_eq.iloc[0]
    dd = (nav_series / nav_series.cummax() - 1.0) * 100

    metrics = _metrics(nav_series, cash=px[S.SHORT])
    bench_metrics = _metrics(bench_series)

    monthly = nav_series.resample("ME").last().pct_change().dropna() * 100
    monthly_list = [{"month": i.strftime("%Y-%m"), "ret_pct": round(float(v), 2)}
                    for i, v in monthly.items()]
    yearly_list = _yearly(nav_series)

    rebal = _rebalance_table(out)
    turns = [r["turnover"] for r in rebal if r["kind"].startswith("月调仓")]
    metrics["trades"] = max(len(rebal) - 1, 0)
    metrics["turnover"] = round(float(np.mean(turns)) if turns else 0.0, 2)

    nav = {
        "schema": f"{SCHEMA}/nav/v1",
        "mode": tag,
        "as_of": m["end"],
        "start": m["start"],
        "bars": len(out),
        "fingerprint": fp,
        "dates": dates,
        "nav": [round(float(x), 6) for x in nav_series.values],
        "dd": [round(float(x), 4) for x in dd.values],
        "bench": [round(float(x), 6) for x in bench_series.values],
        "metrics": metrics,
        "benchmark_equal_weight": bench_metrics,
        "monthly": monthly_list,
        "yearly": yearly_list,
    }

    mean_w = {a: float(out[f"w_{a}"].mean()) for a in S.ASSETS}
    weights = {
        "schema": f"{SCHEMA}/weights/v1",
        "mode": tag,
        "as_of": m["end"],
        "fingerprint": fp,
        "wmean_asset": {names[a][0]: round(mean_w[a] * 100, 2) for a in S.ASSETS},
        "class_weight": {CLASS_MAP[a]: round(mean_w[a] * 100, 2) for a in S.ASSETS},
        "L_mean": 1.0,
        "n_rebalance": metrics["trades"],
        "avg_turnover": metrics["turnover"],
        "series": {
            "dates": dates,
            **{f"w_{a}": [round(float(x) * 100, 2) for x in out[f"w_{a}"].values]
               for a in S.ASSETS},
        },
    }

    latest_w = {a: float(out[f"w_{a}"].iloc[-1]) for a in S.ASSETS}
    latest_rebal = rebal[-1]
    current = []
    for a in S.ASSETS:
        name, code, _role = names[a]
        s = raw_series[a]
        current.append({
            "name": name,
            "code": code,
            "role": CLASS_MAP[a],
            "weight": round(latest_w[a] * 100, 2),
            "price": round(float(s.iloc[-1]), 2),
            "date": s.index[-1].strftime("%Y-%m-%d"),
        })
    signal = {
        "schema": f"{SCHEMA}/signal/v1",
        "mode": tag,
        "as_of": m["end"],
        "fingerprint": fp,
        "current": current,
        "current_exposure": 1.0,
        "reason": "月频调仓 · 风险腿60日逆波动 + 目标波动10% · 创业板MA200趋势门控",
        "drawdown": round(float(dd.iloc[-1]), 2),
        "latest_rebalance": {"date": latest_rebal["date"],
                             "kind": latest_rebal["kind"],
                             "turnover": latest_rebal["turnover"]},
        "rebalances": [
            {"date": r["date"],
             "names": " / ".join(f"{names[a][0]} {r[f'w_{a}'] * 100:.1f}%" for a in S.ASSETS),
             "turnover": r["turnover"],
             "exposure": 100.0,
             "kind": r["kind"],
             **{f"w_{a}": round(r[f"w_{a}"] * 100, 2) for a in S.ASSETS}}
            for r in rebal
        ],
        "n_rebalances": len(rebal),
    }
    return [monthly_list, yearly_list, rebal, metrics, bench_metrics], {
        "nav": nav, "weights": weights, "signal": signal}


def main():
    written = []

    # 主口径：可实盘 ETF 版（分红还原）
    out, m, px = S.run_all_etf(RAW, total_return=True)
    fp = _data_fingerprint(ETF_RAW_FILES)
    aux, docs = _build_payload(out, m, px, fp, S.ETF_NAMES, S.load_etf_raw(RAW, True), "etf")
    monthly_list, yearly_list, rebal, metrics, bench_metrics = aux
    for name, obj in docs.items():
        if _dump(f"{name}.json", obj):
            written.append(f"{name}.json")

    # 对照口径：原始指数版（锁定 2011-04 起长历史基准）
    out_i, m_i, px_i = S.run_all(RAW)
    fp_i = _data_fingerprint(IDX_RAW_FILES)
    aux_i, docs_i = _build_payload(out_i, m_i, px_i, fp_i, S.NAMES, S.load_raw(RAW), "index")
    for name, obj in docs_i.items():
        if _dump(f"{name}_idx.json", obj):
            written.append(f"{name}_idx.json")

    # 同步审计
    update = None
    if os.path.exists(UPDATE_RESULT):
        try:
            with open(UPDATE_RESULT, encoding="utf-8") as f:
                update = json.load(f)
        except Exception:  # noqa: BLE001
            update = None
    audit = _append_audit(_load_audit(), update)
    if _dump("sync_audit.json", audit):
        written.append("sync_audit.json")

    sync_ok = bool(update is None or update.get("status") == "ok")
    meta = {
        "schema": f"{SCHEMA}/meta/v1",
        "name": "哑铃策略 · 推荐均衡档（可实盘 ETF 版）",
        "version": "v2.0",
        "model_code": "barbell_balanced_etf_v2",
        "mode": "etf",
        "source": "新浪 ETF 512890 / 159915 / 159934 / 511010 / 511360 + 分红表",
        "basis": "债底仓30% + 风险腿目标波动10% · 60日逆波动 · 创业板MA200门控 · 月频 · 单边成本0.05% · ETF分红还原总收益",
        "as_of": m["end"],
        "start": m["start"],
        "bars": len(out),
        "fingerprint": fp,
        "params_fp": "bond30_tv10_win60_ma200_cost5bp_monthly",
        "params": {"bond_w": S.BOND_W, "target_vol": S.TARGET_VOL, "vol_window": S.VOL_WINDOW,
                   "ma_window": S.MA_WINDOW, "cost": S.COST},
        "target_assessment": {"sharpe_min": 0.75, "mdd_max": 0.15, "cagr_min": 0.06},
        "etf_map": [{"asset": a, "name": S.ETF_NAMES[a][0], "code": S.ETF_NAMES[a][1],
                     "index_name": S.NAMES[a][0], "index_code": S.NAMES[a][1]}
                    for a in S.ASSETS],
        "comparison": {
            "etf": {k: metrics[k] for k in ("cagr", "vol_ann", "sharp", "max_drawdown", "calmar", "total_return", "month_win")},
            "index": {k: bench_metrics[k] for k in ("cagr", "vol_ann", "sharp", "max_drawdown", "calmar", "total_return", "month_win")},
            "index_long_history": {k: aux_i[4][k] for k in ("cagr", "vol_ann", "sharp", "max_drawdown", "calmar", "total_return", "month_win")},
            "index_long_window": f"{m_i['start']} ~ {m_i['end']}",
            "etf_window": f"{m['start']} ~ {m['end']}",
        },
        "sync": {"last_sync": (update or {}).get("at") or m["end"],
                 "status": "ok" if sync_ok else "partial_error",
                 "source": "中证指数 / 新浪指数 / 新浪期货 / 新浪ETF", "fallback": False,
                 "last_data_update": (update or {}).get("date", m["end"]),
                 "new_rows": (update or {}).get("new_rows_total", 0),
                 "run_id": (update or {}).get("run_id", "manual")},
        "policy": {"idempotency": "数据指纹未变则不重写接口"},
    }
    if _dump("meta.json", meta):
        written.append("meta.json")

    if _write_csv("rebalances.csv", rebal,
                  ["date", "kind", "turnover"] + [f"w_{a}" for a in S.ASSETS]):
        written.append("rebalances.csv")
    if _write_csv("monthly.csv", monthly_list, ["month", "ret_pct"]):
        written.append("monthly.csv")

    print("ETF:", json.dumps(metrics, ensure_ascii=False))
    print("ETF bench:", json.dumps(bench_metrics, ensure_ascii=False))
    print("INDEX long:", json.dumps(aux_i[4], ensure_ascii=False))
    print("rebalance count:", metrics["trades"], "written:", written)


if __name__ == "__main__":
    main()
