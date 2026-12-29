# -*- coding: utf-8 -*-
"""每日增量更新哑铃策略五类原始行情。

数据源：
  - 中证指数（经 akshare index_hist_csindex）：H20269 红利低波全收益 / H11001 中证全债 / H11014 中证短融；
  - 新浪指数（akshare index_zh_daily_sina）：sz399006 创业板指；
  - 新浪期货（akshare futures_main_sina）：AU0 沪金主连。

流程：
  1. 读取 data/raw/*.csv 的本地最后日期；
  2. 拉取该日期之后的增量（中证按区间拉取，新浪取全量后按日期过滤）；
  3. 校验（日期单调、收盘价为正、无重复）后合并写回；
  4. 输出机器可读结果 JSON，供 feed.py 写入 sync_audit.json。

幂等：接口暂无新数据时不做任何写入。失败时默认不覆盖本地数据（安全回退），
并把失败原因写入结果文件，由上游 workflow 记录。
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
TZ = dt.timezone(dt.timedelta(hours=8))

CSI_COLUMNS = [
    "日期", "指数代码", "指数中文全称", "指数中文简称", "指数英文全称", "指数英文简称",
    "开盘", "最高", "最低", "收盘", "涨跌", "涨跌幅", "成交量", "成交金额",
    "样本数量", "滚动市盈率",
]
SINA_INDEX_COLUMNS = ["date", "open", "high", "low", "close", "volume"]
SINA_FUTURES_COLUMNS = ["日期", "开盘价", "最高价", "最低价", "收盘价", "成交量", "持仓量", "动态结算价"]
SINA_ETF_COLUMNS = ["date", "open", "high", "low", "close", "volume", "amount"]

# 每个数据源：代码、本地文件、类型、日期列、收盘列、列顺序
SOURCES = [
    {"code": "H20269", "file": "H20269.csv", "kind": "csindex",
     "date": "日期", "close": "收盘", "columns": CSI_COLUMNS, "label": "红利低波全收益"},
    {"code": "H11001", "file": "H11001.csv", "kind": "csindex",
     "date": "日期", "close": "收盘", "columns": CSI_COLUMNS, "label": "中证全债"},
    {"code": "H11014", "file": "H11014.csv", "kind": "csindex",
     "date": "日期", "close": "收盘", "columns": CSI_COLUMNS, "label": "中证短融"},
    {"code": "sz399006", "file": "sz399006.csv", "kind": "sina_index",
     "date": "date", "close": "close", "columns": SINA_INDEX_COLUMNS, "label": "创业板指"},
    {"code": "AU0", "file": "AU0.csv", "kind": "sina_futures",
     "date": "日期", "close": "收盘价", "columns": SINA_FUTURES_COLUMNS, "label": "沪金主连"},
    {"code": "sh512890", "file": "512890.csv", "kind": "sina_etf",
     "date": "date", "close": "close", "columns": SINA_ETF_COLUMNS, "label": "红利低波ETF"},
    {"code": "sz159915", "file": "159915.csv", "kind": "sina_etf",
     "date": "date", "close": "close", "columns": SINA_ETF_COLUMNS, "label": "创业板ETF"},
    {"code": "sz159934", "file": "159934.csv", "kind": "sina_etf",
     "date": "date", "close": "close", "columns": SINA_ETF_COLUMNS, "label": "黄金ETF"},
    {"code": "sh511010", "file": "511010.csv", "kind": "sina_etf",
     "date": "date", "close": "close", "columns": SINA_ETF_COLUMNS, "label": "国债ETF"},
    {"code": "sh511360", "file": "511360.csv", "kind": "sina_etf",
     "date": "date", "close": "close", "columns": SINA_ETF_COLUMNS, "label": "短融ETF"},
]

# 需同步分红表以还原全收益口径的 ETF
DIVIDEND_SOURCES = [
    {"code": "sh512890", "file": "div_512890.csv", "label": "红利低波ETF分红"},
    {"code": "sh511010", "file": "div_511010.csv", "label": "国债ETF分红"},
]


def _last_date(path: str, date_col: str) -> pd.Timestamp:
    d = pd.read_csv(path, usecols=[date_col])
    return pd.to_datetime(d[date_col]).max()


def _fetch(src: dict, start: str, end: str) -> pd.DataFrame:
    import akshare as ak

    kind = src["kind"]
    if kind == "csindex":
        df = ak.index_hist_csindex(symbol=src["code"], start_date=start, end_date=end)
    elif kind == "sina_index":
        df = ak.index_zh_daily_sina(symbol=src["code"])
    elif kind == "sina_futures":
        df = ak.futures_main_sina(symbol=src["code"])
    elif kind == "sina_etf":
        df = ak.fund_etf_hist_sina(symbol=src["code"])
    else:  # pragma: no cover
        raise ValueError(f"未知数据源类型: {kind}")
    if df is None or len(df) == 0:
        return pd.DataFrame(columns=src["columns"])
    return df


def _validate(df: pd.DataFrame, src: dict) -> None:
    if df.empty:
        return
    dcol, ccol = src["date"], src["close"]
    if dcol not in df.columns:
        raise ValueError(f"{src['code']}: 缺少日期列 {dcol}")
    if ccol not in df.columns:
        raise ValueError(f"{src['code']}: 缺少收盘列 {ccol}")
    d = pd.to_datetime(df[dcol], errors="coerce")
    if d.isna().any():
        raise ValueError(f"{src['code']}: 存在无法解析的日期")
    if not d.is_monotonic_increasing:
        raise ValueError(f"{src['code']}: 日期非单调递增")
    if d.duplicated().any():
        raise ValueError(f"{src['code']}: 存在重复日期")
    close = pd.to_numeric(df[ccol], errors="coerce")
    if close.isna().any() or (close <= 0).any():
        raise ValueError(f"{src['code']}: 收盘价缺失或非正")


def update_one(src: dict, today: str, dry_run: bool = False) -> dict:
    path = os.path.join(RAW, src["file"])
    res = {"code": src["code"], "label": src["label"], "file": src["file"],
           "kind": src["kind"], "status": "ok", "new_rows": 0,
           "last_before": None, "last_after": None, "error": None}
    if not os.path.exists(path):
        res["status"] = "error"
        res["error"] = f"本地文件不存在: {path}"
        return res
    last = _last_date(path, src["date"])
    res["last_before"] = last.strftime("%Y-%m-%d")
    res["last_after"] = res["last_before"]
    start = last.strftime("%Y%m%d")
    end = today.replace("-", "")
    try:
        inc = _fetch(src, start, end)
    except Exception as e:  # noqa: BLE001
        res["status"] = "error"
        res["error"] = f"拉取失败: {type(e).__name__}: {str(e)[:200]}"
        return res
    if inc is None or len(inc) == 0:
        res["status"] = "noop"
        return res
    inc = inc.copy()
    if src["date"] not in inc.columns:
        res["status"] = "error"
        res["error"] = f"返回缺少日期列 {src['date']}"
        return res
    inc[src["date"]] = pd.to_datetime(inc[src["date"]], errors="coerce").dt.strftime("%Y-%m-%d")
    # 只保留本地最后日期之后的记录，避免重复
    inc = inc[pd.to_datetime(inc[src["date"]]) > last]
    if len(inc) == 0:
        res["status"] = "noop"
        return res
    try:
        _validate(inc, src)
    except Exception as e:  # noqa: BLE001
        res["status"] = "error"
        res["error"] = str(e)
        return res
    # 列对齐：缺失列补空，多余列丢弃
    for c in src["columns"]:
        if c not in inc.columns:
            inc[c] = None
    inc = inc[src["columns"]]
    res["new_rows"] = int(len(inc))
    res["last_after"] = str(inc[src["date"]].iloc[-1])
    if dry_run:
        res["status"] = "dry_run"
        return res
    old = pd.read_csv(path, dtype=str)
    merged = pd.concat([old, inc.astype(str)], ignore_index=True)
    merged.to_csv(path, index=False)
    res["status"] = "updated"
    return res


def update_dividends(dry_run: bool = False) -> list[dict]:
    """同步 ETF 分红表（用于总收益口径还原；全量替换，内容未变则不写盘）。"""
    import akshare as ak

    out = []
    for src in DIVIDEND_SOURCES:
        res = {"code": src["code"], "label": src["label"], "file": src["file"],
               "status": "ok", "new_rows": 0, "error": None}
        try:
            df = ak.fund_etf_dividend_sina(symbol=src["code"])
            if df is None:
                df = pd.DataFrame(columns=["日期", "累计分红"])
            df = df[["日期", "累计分红"]]
            df["日期"] = pd.to_datetime(df["日期"]).dt.strftime("%Y-%m-%d")
            text = df.to_csv(index=False)
            path = os.path.join(RAW, src["file"])
            if os.path.exists(path):
                with open(path, encoding="utf-8") as f:
                    old = f.read()
                if old == text:
                    res["status"] = "noop"
                    out.append(res)
                    continue
            res["new_rows"] = int(len(df))
            if not dry_run:
                with open(path, "w", encoding="utf-8") as f:
                    f.write(text)
        except Exception as e:  # noqa: BLE001
            res["status"] = "error"
            res["error"] = f"{type(e).__name__}: {str(e)[:160]}"
        out.append(res)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default=dt.datetime.now(TZ).strftime("%Y-%m-%d"),
                    help="拉取截止日期 YYYY-MM-DD（默认今天）")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "_update_result.json"))
    args = ap.parse_args()

    results = []
    ok_all = True
    for src in SOURCES:
        r = update_one(src, args.date, args.dry_run)
        if r["status"] == "error":
            ok_all = False
        results.append(r)
        print(f"[{src['code']}] {r['status']} new={r['new_rows']} "
              f"{r['last_before']} -> {r['last_after']}"
              + (f" ERR={r['error']}" if r["error"] else ""))

    div_results = update_dividends(args.dry_run)
    for r in div_results:
        print(f"[{r['code']}-div] {r['status']} rows={r['new_rows']}"
              + (f" ERR={r['error']}" if r["error"] else ""))
        if r["status"] == "error":
            ok_all = False
    results = results + div_results

    payload = {
        "at": dt.datetime.now(TZ).strftime("%Y-%m-%dT%H:%M:%S+08:00"),
        "date": args.date,
        "run_id": "sync-" + args.date.replace("-", ""),
        "status": "ok" if ok_all else "partial_error",
        "source": "中证指数 / 新浪指数 / 新浪期货 / 新浪ETF",
        "fallback": False,
        "new_rows_total": int(sum(r["new_rows"] for r in results)),
        "results": results,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"status={payload['status']} new_rows_total={payload['new_rows_total']} out={args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
