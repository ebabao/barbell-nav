# -*- coding: utf-8 -*-
"""回归测试：锁定哑铃策略均衡档绩效基准与关键工程约束。"""
import os
import sys
import unittest

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "engine"))

import strategy as S  # noqa: E402

RAW = os.path.join(ROOT, "data", "raw")

# 固定区间基准（2013-12-16 ~ 2026-12-28，黄金腿为 ETF 159934；月频，单边成本 0.05%，夏普为超额短融口径）
BASELINE = {
    "start": "2013-12-16",
    "end": "2026-12-28",
    "years": 13.03,
    "cagr": 9.75,
    "vol": 6.41,
    "mdd": -9.47,
    "sharpe": 0.9963,
    "calmar": 1.0298,
    "total": 236.06,
    "pos_years": 13,
    "n_years": 13,
}
CUTOFF = "2026-12-28"


class TestBaseline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # 固定区间口径：锁定基准，避免每日新增行情导致回归失败
        raw = S.load_raw(RAW)
        cut = pd.Timestamp(CUTOFF)
        raw = {k: v.loc[:cut] for k, v in raw.items()}
        cls.px = S.build_frame(raw)
        cls.out = S.backtest(cls.px)
        cls.m = S.perf(cls.out["equity"], cash=cls.px[S.SHORT])

    def test_metrics_match_research(self):
        for k, v in BASELINE.items():
            got = self.m[k]
            if isinstance(v, str):
                self.assertEqual(got, v, k)
            else:
                self.assertAlmostEqual(float(got), float(v), places=2, msg=k)

    def test_weights_sum_to_one(self):
        w = self.out[[f"w_{a}" for a in S.ASSETS]].sum(axis=1)
        self.assertTrue(np.allclose(w, 1.0, atol=1e-9))

    def test_weights_within_bounds(self):
        for a in S.ASSETS:
            self.assertGreaterEqual(self.out[f"w_{a}"].min(), -1e-12, a)
            self.assertLessEqual(self.out[f"w_{a}"].max(), 1.0 + 1e-12, a)

    def test_equity_positive_and_finite(self):
        self.assertTrue((self.out["equity"] > 0).all())
        self.assertTrue(np.isfinite(self.out["equity"]).all())

    def test_no_lookahead_first_rebalance(self):
        # 首日历史不足 200 日 → 债 50 / 短融 50
        first = self.out.iloc[0]
        self.assertAlmostEqual(first[f"w_{S.BOND}"], 0.5)
        self.assertAlmostEqual(first[f"w_{S.SHORT}"], 0.5)
        for a in S.RISKY:
            self.assertAlmostEqual(first[f"w_{a}"], 0.0)

    def test_rebalance_monthly(self):
        changes = self.out["turnover"].abs() > 1e-12
        months = self.out.index[changes].to_period("M")
        self.assertEqual(len(months), len(set(months)))

    def test_latest_weights(self):
        last = self.out.iloc[-1]
        self.assertAlmostEqual(last[f"w_{S.DIV}"], 0.3276, places=3)
        self.assertAlmostEqual(last[f"w_{S.CYB}"], 0.0, places=3)
        self.assertAlmostEqual(last[f"w_{S.AU}"], 0.1733, places=3)
        self.assertAlmostEqual(last[f"w_{S.BOND}"], 0.30, places=3)
        self.assertAlmostEqual(last[f"w_{S.SHORT}"], 0.1995, places=3)


class TestInvVolLogic(unittest.TestCase):
    def test_inverse_vol_direction(self):
        # 构造创业板波动明显大于红利，红利权重应更高
        idx = pd.date_range("2020-01-01", periods=260, freq="B")
        rng = np.random.RandomState(7)
        px = pd.DataFrame({
            S.DIV: 1.0 + np.cumsum(rng.normal(0.0003, 0.005, 260)),
            S.CYB: 1.0 + np.cumsum(rng.normal(0.0, 0.03, 260)),
            S.AU: 1.0 + np.cumsum(rng.normal(0.0001, 0.008, 260)),
        }, index=idx)
        px[S.BOND] = 1.0 + np.arange(260) * 0.0001
        px[S.SHORT] = 1.0 + np.arange(260) * 0.00005
        w = S.target_weights(px)
        self.assertGreater(w[S.DIV], w[S.CYB])

    def test_short_history_returns_defensive(self):
        idx = pd.date_range("2020-01-01", periods=10, freq="B")
        px = pd.DataFrame({a: 1.0 for a in S.ASSETS}, index=idx)
        w = S.target_weights(px)
        self.assertAlmostEqual(w[S.BOND], 0.5)
        self.assertAlmostEqual(w[S.SHORT], 0.5)

    def test_cyb_below_ma200_goes_short(self):
        idx = pd.date_range("2020-01-01", periods=260, freq="B")
        px = pd.DataFrame({a: 1.0 for a in S.ASSETS}, index=idx)
        px[S.CYB] = np.concatenate([np.linspace(1.0, 2.0, 259), [0.5]])
        px[S.DIV] = 1.0 + np.arange(260) * 0.0002
        px[S.AU] = 1.0 + np.arange(260) * 0.0001
        w = S.target_weights(px)
        self.assertAlmostEqual(w[S.CYB], 0.0)
        self.assertGreater(w[S.SHORT], 0.0)


class TestCost(unittest.TestCase):
    def test_cost_reduces_equity(self):
        raw = S.load_raw(RAW)
        cut = pd.Timestamp(CUTOFF)
        raw = {k: v.loc[:cut] for k, v in raw.items()}
        px = S.build_frame(raw)
        free = S.backtest(px, cost=0.0)
        paid = S.backtest(px, cost=0.001)
        self.assertLess(paid["equity"].iloc[-1], free["equity"].iloc[-1])


# 可实盘 ETF 版基准（2020-09-25 ~ 2026-12-28，分红还原总收益口径）
ETF_BASELINE = {
    "start": "2020-09-25",
    "end": "2026-12-28",
    "cagr": 9.22,
    "vol": 6.06,
    "mdd": -3.99,
    "sharpe": 1.1832,
    "calmar": 2.3119,
    "total": 73.63,
    "pos_years": 6,
    "n_years": 6,
}
ETF_LATEST = {"div": 0.3324, "cyb": 0.0, "au": 0.1745, "bond": 0.30, "short": 0.1931}


class TestEtfVersion(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        raw = S.load_etf_raw(RAW, total_return=True)
        cut = pd.Timestamp(CUTOFF)
        raw = {k: v.loc[:cut] for k, v in raw.items()}
        cls.px = S.build_frame(raw)
        cls.out = S.backtest(cls.px)
        cls.m = S.perf(cls.out["equity"], cash=cls.px[S.SHORT])

    def test_etf_metrics_match_baseline(self):
        for k, v in ETF_BASELINE.items():
            got = self.m[k]
            if isinstance(v, str):
                self.assertEqual(got, v, k)
            else:
                self.assertAlmostEqual(float(got), float(v), places=2, msg=k)

    def test_etf_weights_sum_and_bounds(self):
        w = self.out[[f"w_{a}" for a in S.ASSETS]].sum(axis=1)
        self.assertTrue(np.allclose(w, 1.0, atol=1e-9))
        for a in S.ASSETS:
            self.assertGreaterEqual(self.out[f"w_{a}"].min(), -1e-12, a)
            self.assertLessEqual(self.out[f"w_{a}"].max(), 1.0 + 1e-12, a)

    def test_etf_latest_weights(self):
        last = self.out.iloc[-1]
        for a, v in ETF_LATEST.items():
            self.assertAlmostEqual(last[f"w_{a}"], v, places=3, msg=a)

    def test_etf_no_lookahead(self):
        # ETF 版受 511360 起始日约束，首个调仓日历史不足 MA200 → 债 50 / 短融 50
        first = self.out.iloc[0]
        self.assertAlmostEqual(first[f"w_{S.BOND}"], 0.5)
        self.assertAlmostEqual(first[f"w_{S.SHORT}"], 0.5)

    def test_etf_split_adjustment_removes_jump(self):
        s = S._read_etf_series(RAW, S.DIV)
        r = s.pct_change().dropna()
        self.assertLess(r.abs().max(), 0.15, "512890 折算跳空应已还原")

    def test_etf_map_codes(self):
        self.assertEqual([S.ETF_NAMES[a][1] for a in S.ASSETS],
                         ["512890", "159915", "159934", "511010", "511360"])

    def test_no_futures_code_in_universe(self):
        # 黄金腿两口径均使用可实盘 ETF，不再出现期货主连代码
        self.assertEqual(S.NAMES[S.AU][1], "159934")
        self.assertEqual(S.ETF_NAMES[S.AU][1], "159934")


if __name__ == "__main__":
    unittest.main()
