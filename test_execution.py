"""逐标的美元费用和成交时点的回归测试；运行 python -m unittest test_execution。"""
import unittest

import numpy as np
import pandas as pd

from backtest import run_backtest
from data.store import Panel
from execution import cash_dividends, rebalance, rebalance_shares
from strategies.base import SignalResult


class ExecutionTests(unittest.TestCase):
    def test_fees_and_cash_conservation(self):
        cases = [([0, 0], 1000, [0.5, 0.5], 2), ([1000, 0], 0, [0, 1], 2),
                 ([600, 400], 0, [.6, .4], 0), ([600, 400], 0, [0, 0], 2),
                 ([500, 0], 500, [.6, 0], 1), ([0, 0], 1, [1, 0], 0)]
        for h, c, w, count in cases:
            with self.subTest(holdings=h, weights=w):
                post, cash, delta = rebalance(h, c, w, fee_per_order=2, rate=.001)
                self.assertEqual(np.count_nonzero(delta), count)
                self.assertGreaterEqual(cash, 0.)
                self.assertTrue(np.all(post >= 0))
                np.testing.assert_allclose(post, h + delta)
                self.assertAlmostEqual(sum(h) + c - post.sum() - cash, 2 * count + .001 * abs(delta).sum())

    def test_band_skips_drift_not_membership_changes(self):
        _, _, d = rebalance([610, 390], 0, [.6, .4], fee_per_order=2, rate=0, band=.02)
        np.testing.assert_array_equal(d, [0, 0])
        _, _, d = rebalance([620, 380], 0, [.6, .4], fee_per_order=2, rate=0, band=.02)
        self.assertEqual(np.count_nonzero(d), 2)
        _, _, d = rebalance([990, 10], 0, [1, 0], fee_per_order=2, rate=0, band=.02)
        self.assertEqual(np.count_nonzero(d), 2)

    def test_paper_prefix_does_not_create_extra_orders(self):
        from paper import engine
        dates = pd.bdate_range('2024-01-29', periods=8)
        px = pd.DataFrame(10., index=dates, columns=['QQQ', 'SGOV', 'GLDM'])
        panel = Panel(px, px, px * 0)
        conf = dict(strategy_key='adaptive_growth', rebalance_freq='ME', initial_capital=1000.,
                    initial_mode='cash', overrides={'slippage': 0., 'gold_ma': 0})
        full, _ = engine.replay(conf, str(dates[0].date()), panel=panel)
        incremental = engine.create_state(conf, panel, start_date=str(dates[0].date()))
        for d in dates[1:]:
            prefix = px.loc[:d]
            engine.advance(incremental, Panel(prefix, prefix, prefix * 0), persist=False)
        self.assertEqual(incremental['trades'], full['trades'])
        self.assertEqual({t['date'] for t in full['trades']}, {'2024-02-01'})
        self.assertEqual(len(full['trades']), 2)
        self.assertEqual(engine.summary(full)['fixed_fees_usd'], 4.)
        self.assertAlmostEqual(engine.summary(full)['nav'], 996.)

    def test_ledger(self):
        dates = pd.bdate_range('2024-01-02', periods=6)
        prices = pd.DataFrame({'QQQ': [10., 20., 20., 20., 20., 20.], 'SGOV': 1.}, index=dates)
        panel = Panel(prices, prices, prices * 0)
        signals = pd.DataFrame([[1., 0.], [0., 1.], [0., 1.], [1., 0.]],
                               index=dates[[0, 2, 3, 5]], columns=prices.columns)
        params = dict(initial_capital=1000, fee_per_order=2, commission=0., slippage=0.)
        res = run_backtest(panel, SignalResult(signals, pd.DataFrame()), params)
        self.assertAlmostEqual(res.nav.iloc[-1], 994.)
        self.assertAlmostEqual(res.benchmark_nav.iloc[-1], 1996.)
        self.assertEqual(res.metrics['trade_count'], 3)
        self.assertEqual(res.metrics['fixed_fees_usd'], 6.)
        self.assertEqual(res.metrics['transaction_cost_usd'], res.trades.fee_usd.sum())
        self.assertEqual(list(pd.to_datetime(res.trades.date)), list(dates[[1, 3, 3]]))


class MonthlyContributionTests(unittest.TestCase):
    @staticmethod
    def simulate(quotes, signals=(), *, start=None, end=None, **overrides):
        prices = pd.DataFrame({'QQQ': list(quotes.values())}, index=pd.to_datetime(list(quotes)))
        weights = pd.DataFrame(1., index=pd.to_datetime(list(signals)), columns=prices.columns)
        params = dict(initial_capital=1000., benchmark='QQQ', fee_per_order=0., commission=0., slippage=0.)
        return run_backtest(Panel(prices, prices, prices * 0), SignalResult(weights, pd.DataFrame()),
                            {**params, **overrides}, start=start, end=end)

    def test_flat_market_midmonth_start_across_year_without_signals(self):
        dates = ['2023-11-30', '2023-12-01', '2023-12-18', '2023-12-29', '2024-01-02',
                 '2024-01-05', '2024-01-31', '2024-02-01', '2024-03-01']
        res = self.simulate(dict.fromkeys(dates, 10.), start=dates[2], end=dates[-2],
                            monthly_contribution=250.)
        idx = pd.to_datetime(dates[2:-1])
        for nav in (res.nav, res.benchmark_nav):
            np.testing.assert_allclose(nav.loc[idx], [1000., 1000., 1250., 1250., 1250., 1500.])
        for nav in (res.twr_nav, res.benchmark_twr_nav):
            np.testing.assert_allclose(nav, 1000.)
        np.testing.assert_allclose(res.contributions.loc[idx], [0., 0., 250., 0., 0., 250.])
        np.testing.assert_allclose(res.daily_returns, 0., atol=1e-12)
        months = pd.to_datetime(['2024-01-31', '2024-02-29'])
        np.testing.assert_allclose(res.monthly.loc[months, ['strategy', 'benchmark']], 0., atol=1e-12)
        self.assertTrue(res.trades.empty)
        expected = dict(contribution_count=2, contributions_usd=500., total_invested_usd=1500.,
                        net_profit_usd=0., final_value=1500., benchmark_final_value=1500.,
                        total_return=0., benchmark_total_return=0., transaction_cost_usd=0.)
        for key, value in expected.items():
            self.assertAlmostEqual(res.metrics[key], value, msg=key)

    def test_close_deposit_misses_same_day_move_and_stays_cash_without_order(self):
        for factor in (.5, 2.):
            with self.subTest(factor=factor):
                res = self.simulate({'2023-12-29': 10., '2024-01-02': 10 * factor,
                                     '2024-01-03': 20 * factor}, ['2023-12-28'], monthly_contribution=500.)
                held = 1000. * factor
                np.testing.assert_allclose(res.nav, [1000., 1000., held + 500., 2 * held + 500.])
                np.testing.assert_allclose(res.benchmark_nav, [1000., 1000., held + 500., 2 * (held + 500.)])
                np.testing.assert_allclose(res.daily_returns, [0., factor - 1., held / (held + 500.)])
                final_twr = held * (2 * held + 500.) / (held + 500.)
                np.testing.assert_allclose(res.twr_nav, [1000., 1000., held, final_twr])
                np.testing.assert_allclose(res.benchmark_twr_nav, [1000., 1000., held, 2 * held])
                self.assertAlmostEqual(res.drawdown.loc['2024-01-02'], min(factor - 1., 0.))
                self.assertAlmostEqual(res.benchmark_drawdown.loc['2024-01-02'], min(factor - 1., 0.))
                self.assertAlmostEqual(res.metrics['net_profit_usd'], 2 * held + 500. - 1500.)
                self.assertAlmostEqual(res.metrics['total_return'], final_twr / 1000. - 1.)
                self.assertAlmostEqual(res.metrics['benchmark_total_return'], 2 * factor - 1.)
                self.assertEqual(list(pd.to_datetime(res.trades.date)), [pd.Timestamp('2023-12-29')])

    def test_same_close_signal_uses_new_cash_and_charges_fees_after_market_return(self):
        quotes = {'2023-12-29': 10., '2024-01-02': 20., '2024-01-03': 20.}
        res = self.simulate(quotes, ['2023-12-28', '2023-12-29'], monthly_contribution=500.,
                            fee_per_order=2., commission=.006, slippage=.004)
        first_buy, second_buy = (1000. - 2.) / 1.01, (500. - 2.) / 1.01  # 基准：碎股
        after = 2 * first_buy + second_buy
        day_factor = 2. * after / (2 * first_buy + 500.)
        np.testing.assert_allclose(res.benchmark_nav, [1000., first_buy, after, after])
        np.testing.assert_allclose(res.benchmark_twr_nav, [1000., first_buy, *[first_buy * day_factor] * 2])
        # 策略：98 股 × $10 = 980，剩现金 8.2；次日 (8.2 + 500 − 2) / 20.2 → 25 股
        first_buy, second_buy = 980., 500.
        nav1, before = 988.2, 98 * 20. + 8.2
        after = before + 500. - 2. - .01 * 500.
        day_factor = before / nav1 * after / (before + 500.)
        np.testing.assert_allclose(res.nav, [1000., nav1, after, after])
        np.testing.assert_allclose(res.twr_nav, [1000., nav1, nav1 * day_factor, nav1 * day_factor])
        self.assertEqual(list(res.trades.shares), [98., 25.])
        np.testing.assert_allclose(res.trades.amount, [first_buy, second_buy])
        self.assertEqual(list(pd.to_datetime(res.trades.date)), list(pd.to_datetime(list(quotes)[:2])))
        self.assertAlmostEqual(res.daily_returns.loc['2024-01-02'], day_factor - 1.)
        self.assertEqual(res.metrics['benchmark_trade_count'], 2)
        self.assertAlmostEqual(res.metrics['benchmark_transaction_cost_usd'], 4. + .01 * (998. + 498.) / 1.01)
        for key, value in [('fixed_fees_usd', 4.), ('proportional_fee_usd', .006 * (first_buy + second_buy)),
                           ('slippage_usd', .004 * (first_buy + second_buy)), ('net_profit_usd', after - 1500.)]:
            self.assertAlmostEqual(res.metrics[key], value, msg=key)

    def test_zero_contribution_matches_original_buy_and_hold_across_months(self):
        quotes = {'2023-12-29': 10., '2024-01-02': 20., '2024-02-01': 5.}
        res = self.simulate(quotes, ['2023-12-28'], monthly_contribution=0., fee_per_order=2.)
        default = self.simulate(quotes, ['2023-12-28'], fee_per_order=2.)
        pd.testing.assert_series_equal(res.nav, default.nav)
        pd.testing.assert_series_equal(res.benchmark_nav, default.benchmark_nav)
        pd.testing.assert_frame_equal(res.trades, default.trades)
        for nav in (res.benchmark_nav, res.benchmark_twr_nav):
            np.testing.assert_allclose(nav, [1000., 998., 1996., 499.])
        for nav in (res.nav, res.twr_nav):  # 99 股 + $8 现金
            np.testing.assert_allclose(nav, [1000., 998., 1988., 503.])
        self.assertEqual(res.metrics['trade_count'], 1)
        self.assertEqual(res.metrics['contribution_count'], 0)
        self.assertEqual(res.metrics['contributions_usd'], 0.)
        self.assertEqual(res.metrics['total_invested_usd'], 1000.)
        self.assertAlmostEqual(res.metrics['net_profit_usd'], -497.)

    def test_invalid_monthly_contribution(self):
        for amount in (-1., np.nan, np.inf, -np.inf, 'invalid'):
            with self.subTest(amount=amount), self.assertRaises(ValueError):
                self.simulate({'2024-01-02': 10.}, monthly_contribution=amount)


class EndDateTests(unittest.TestCase):
    """截止日不能改变此前交易，也不能让终点后的行情或临时信号成交。"""

    @staticmethod
    def panel(dates):
        px = pd.DataFrame(10., index=dates, columns=['QQQ', 'SGOV', 'GLDM'])
        return Panel(px, px, px * 0)

    def test_evaluate_end_date_is_prefix_of_full_backtest(self):
        from runner import evaluate
        dates = pd.bdate_range('2024-01-02', periods=30)
        overrides = dict(initial_capital=1000., fee_per_order=0., slippage=0.,
                         start_date=str(dates[2].date()), rebalance_freq='2W')
        panel = self.panel(dates)
        full, full_sig = evaluate('adaptive_growth', overrides, panel)
        cutoff = str(dates[14].date())
        short, short_sig = evaluate('adaptive_growth', {**overrides, 'end_date': cutoff}, panel)
        self.assertEqual(short.params['end_date'], cutoff)
        self.assertEqual(full.params['end_date'], '')
        self.assertEqual(short.nav.index[-1], dates[14])
        self.assertEqual(short.metrics['end'], cutoff)
        self.assertLessEqual(short_sig.weights.index.max(), dates[14])
        self.assertGreater(full_sig.weights.index.max(), dates[14])
        pd.testing.assert_series_equal(short.nav, full.nav.loc[:dates[14]])
        pd.testing.assert_frame_equal(short.trades, full.trades.loc[
            pd.to_datetime(full.trades.date) <= dates[14]].reset_index(drop=True))
        with self.assertRaises(ValueError):
            evaluate('adaptive_growth', {**overrides, 'end_date': str(dates[1].date())}, panel)

    def test_replay_end_date_matches_prefix_and_validates_range(self):
        from paper import engine
        dates = pd.bdate_range('2024-01-29', periods=16)
        panel = self.panel(dates)
        conf = dict(strategy_key='adaptive_growth', rebalance_freq='ME', initial_capital=1000.,
                    initial_mode='cash', overrides={'slippage': 0.})
        full, _ = engine.replay(conf, str(dates[0].date()), panel=panel)
        cutoff = str(dates[9].date())
        short, nav = engine.replay(conf, str(dates[0].date()), end_date=cutoff, panel=panel)
        self.assertEqual(short['last_date'], cutoff)
        self.assertEqual(short['nav_history'], full['nav_history'][:len(nav)])
        self.assertEqual(short['trades'], [t for t in full['trades'] if t['date'] <= cutoff])
        with self.assertRaises(ValueError):
            engine.replay(conf, str(dates[2].date()), end_date=str(dates[1].date()), panel=panel)


    def test_replay_monthly_contribution(self):
        from paper import engine
        dates = pd.bdate_range('2024-01-29', periods=70)
        trend = np.linspace(10., 12., len(dates))
        px = pd.DataFrame({'QQQ': trend, 'SGOV': 10., 'GLDM': 10.}, index=dates)
        panel = Panel(px, px, px * 0)
        conf = dict(strategy_key='adaptive_growth', rebalance_freq='ME', initial_capital=1000.,
                    initial_mode='cash', overrides={'fee_per_order': 0., 'slippage': 0.})
        flat, _ = engine.replay(conf, str(dates[0].date()), panel=panel)
        amount = 500.
        richer = {**conf, 'monthly_contribution': amount}
        with_flow, nav = engine.replay(richer, str(dates[0].date()), panel=panel)
        months = dates.to_period('M')
        flows = int((months[1:] != months[:-1]).sum())
        s, plain = engine.summary(with_flow), engine.summary(flat)
        self.assertEqual(s['contributions_usd'], amount * flows)
        self.assertAlmostEqual(s['total_invested_usd'], 1000. + amount * flows)
        self.assertAlmostEqual(s['net_profit_usd'], s['nav'] - s['total_invested_usd'])
        self.assertIn('twr', nav.columns)
        naive = nav['nav'].iloc[-1] / nav['nav'].iloc[0] - 1
        self.assertGreater(naive, s['total_return'] + 0.1)  # 入金不能被算作投资收益
        self.assertAlmostEqual(s['twr_nav'], nav['twr'].iloc[-1])
        self.assertAlmostEqual(s['qqq_return'], plain['qqq_return'], places=5)
        short, short_nav = engine.replay(richer, str(dates[0].date()),
                                         end_date=str(dates[30].date()), panel=panel)
        self.assertEqual(short['nav_history'], with_flow['nav_history'][:len(short_nav)])


class GoldTrendTests(unittest.TestCase):
    def setUp(self):
        self.dates = pd.bdate_range('2024-01-01', periods=160)
        up = np.linspace(10., 20., 120)
        self.px = pd.DataFrame({'GLDM': np.r_[up, np.linspace(19., 10., 40)], 'SGOV': 100.},
                               index=self.dates)

    def test_gold_moves_to_sgov_only_below_average(self):
        from strategies.base import apply_gold_trend
        idx = self.dates[[20, 110, 159]]  # 均线历史不足 / 上涨 / 跌破
        w = pd.DataFrame({'GLDM': .3, 'SGOV': .6, 'XLV': .1}, index=idx)
        out = apply_gold_trend(w, self.px, 100, 'SGOV')
        np.testing.assert_allclose(out['GLDM'], [0., .3, 0.])
        np.testing.assert_allclose(out['SGOV'], [.9, .6, .9])
        np.testing.assert_allclose(out.sum(axis=1), w.sum(axis=1))
        pd.testing.assert_frame_equal(apply_gold_trend(w, self.px, 0, 'SGOV'), w)

    def test_filter_uses_no_future_prices(self):
        from strategies.base import apply_gold_trend
        d = self.dates[[110]]
        w = pd.DataFrame({'GLDM': .5, 'SGOV': .5}, index=d)
        pd.testing.assert_frame_equal(apply_gold_trend(w, self.px, 100, 'SGOV'),
                                      apply_gold_trend(w, self.px.loc[:d[0]], 100, 'SGOV'))


class MarketCalendarTests(unittest.TestCase):
    def test_sessions_around_new_year(self):
        import market_calendar as mc
        ts = pd.Timestamp
        self.assertEqual(mc.next_session('2026-12-31'), ts('2027-01-04'))
        self.assertEqual(mc.last_month_end_session('2027-01-04'), ts('2026-12-31'))
        # 2028-01-01 是周六，美股 2027-12-31 照常开市
        self.assertEqual(mc.last_month_end_session('2028-01-02'), ts('2027-12-31'))

    def test_latest_closed_session_uses_new_york_close(self):
        import market_calendar as mc
        from datetime import datetime, timezone
        at = lambda *a: mc.latest_closed_session(datetime(*a, tzinfo=timezone.utc))
        self.assertEqual(at(2026, 12, 31, 20, 0), pd.Timestamp('2026-12-30'))  # 盘中
        self.assertEqual(at(2026, 12, 31, 22, 0), pd.Timestamp('2026-12-31'))  # 收盘后
        self.assertEqual(at(2027, 1, 1, 22, 0), pd.Timestamp('2026-12-31'))    # 元旦
        self.assertEqual(at(2026, 7, 1, 20, 45), pd.Timestamp('2026-07-01'))   # 夏令时


class DataGuardTests(unittest.TestCase):
    def setUp(self):
        import market_calendar as mc
        self.day = pd.Timestamp('2026-12-31')
        idx = mc.sessions('2025-06-02', self.day)
        self.good = pd.DataFrame({'adj_close': 10., 'close': 10.}, index=idx)

    def check(self, bad):
        import data_guard
        frames = {'QQQ': self.good, 'XLV': bad}
        return data_guard.check(self.day, list(frames), frames.get)

    def test_accepts_good_and_rejects_each_defect(self):
        self.assertEqual(self.check(self.good), {})
        jump, nan = self.good.copy(), self.good.copy()
        jump.iloc[-1] = 5.
        nan.iloc[-1] = np.nan
        for name, bad in {'missing': None, 'stale': self.good.iloc[:-1], 'nan': nan,
                          'gap': self.good.drop(self.good.index[-30]), 'jump': jump,
                          'short': self.good.iloc[-100:]}.items():
            with self.subTest(name):
                self.assertEqual(list(self.check(bad)), ['XLV'])

    def test_required_covers_every_ticker_strategies_can_hold(self):
        import data_guard
        from strategies import adaptive_growth, vol_target_alpha
        need = set(data_guard.required_tickers())
        for mod in (adaptive_growth, vol_target_alpha):
            self.assertLessEqual({*mod.RISK, *mod.TECH, 'SGOV', 'GLDM'}, need)


class ReminderTests(unittest.TestCase):
    def remind(self, last):
        import market_calendar as mc
        import notify
        dates = mc.sessions('2026-10-01', last)
        panel = Panel(*(pd.DataFrame(1., index=dates, columns=['SGOV']) for _ in range(3)))

        def evaluate(key, overrides=None, panel=None):
            from strategies.base import rebalance_dates
            idx = rebalance_dates(panel.dates, 'ME')
            w = pd.DataFrame({'SGOV': np.linspace(.5, .9, len(idx)), 'XLV': .1}, index=idx)
            return None, SignalResult(w, pd.DataFrame())
        return notify.reminder(panel, evaluate)

    def test_only_fires_on_signal_day_or_trade_day(self):
        self.assertIsNone(self.remind('2026-12-30'))
        title, body = self.remind('2026-12-31')
        self.assertIn('2027-01-04 收盘成交', title)
        self.assertIn('2027-01-05 05:00', body)
        self.assertNotIn('成交日已经收盘', body)
        late_title, late = self.remind('2027-01-04')
        self.assertEqual(late_title, title)  # 标题相同，才能避免重复提醒
        self.assertIn('成交日已经收盘', late)
        self.assertIsNone(self.remind('2027-01-05'))


class WholeShareTests(unittest.TestCase):
    def trade(self, *a, fee=2., rate=.001, band=0.):
        return rebalance_shares(*a, fee_per_order=fee, rate=rate, band=band)

    def test_random_orders_are_whole_funded_and_conserve_cash(self):
        rng = np.random.default_rng(0)
        for _ in range(500):
            n = rng.integers(1, 6)
            px, held = rng.uniform(5, 700, n), np.floor(rng.uniform(0, 50, n))
            cash, w = rng.uniform(0, 5000), rng.dirichlet(np.ones(n)) * rng.uniform(.5, 1)
            post, left, order = self.trade(held, px, cash, w)
            np.testing.assert_array_equal(post, np.round(post))
            np.testing.assert_allclose(post, held + order)
            self.assertGreaterEqual(left, 0.)
            self.assertTrue((post >= 0).all())
            cost = 2 * np.count_nonzero(order) + .001 * np.abs(order * px).sum()
            self.assertAlmostEqual(cash - (order * px).sum() - cost, left)

    def test_existing_fraction_sold_only_on_exit(self):
        post, _, order = self.trade([28.8, 4.3], [100., 10.], 0., [0., .9])
        self.assertAlmostEqual(order[0], -28.8)
        self.assertEqual(order[1], round(order[1]))
        self.assertAlmostEqual(post[1] % 1, .3)

    def test_unaffordable_small_target_is_not_an_order_every_time(self):
        # 目标不足 1 股时视为不持有，不会因“名单变化”反复触发调仓
        _, _, order = self.trade([10., 0.], [100., 700.], 5., [.97, .03], band=.1)
        np.testing.assert_array_equal(order, [0., 0.])

    def test_dividends_recovered_and_paid_in_cash(self):
        dates = pd.bdate_range('2024-01-02', periods=4)
        close = pd.DataFrame({'QQQ': [10., 10., 9., 9.]}, index=dates)
        adj = pd.DataFrame({'QQQ': [9., 9., 9., 9.]}, index=dates)  # 第 3 天每股分红约 $1
        for scale in (1., .5):  # 复权价整体重算不影响分红
            np.testing.assert_allclose(cash_dividends(adj * scale, close)['QQQ'], [0., 0., 1., 0.])
        sig = SignalResult(pd.DataFrame({'QQQ': [1.]}, index=dates[:1]), pd.DataFrame())
        res = run_backtest(Panel(adj, close, close), sig, dict(
            initial_capital=1000., fee_per_order=0., commission=0., slippage=0.))
        self.assertAlmostEqual(res.nav.iloc[-1], 1000.)
        self.assertAlmostEqual(res.metrics['dividends_usd'], 100.)

    def test_plan_matches_engine_and_reports_odd_lots(self):
        from plan import build_plan
        px = {'QQQ': 662.52, 'SGOV': 100.46, 'XLV': 179.66}
        df, s = build_plan({'QQQ': 28.8, 'SGOV': 4.3}, 1000., {'SGOV': .9757, 'XLV': .0243}, px,
                           fee_per_order=2., rate=.001, band=.1, reserve=100.)
        row = df.set_index('ticker')
        self.assertEqual(list(df['side'])[0], '卖出')
        self.assertEqual((row.loc['QQQ', 'order_shares'], round(row.loc['QQQ', 'odd_lot'], 6)), (28., .8))
        self.assertTrue((df['order_shares'] % 1 == 0).all())
        self.assertGreater(s['cash_after'], 50.)
        with self.assertRaises(ValueError):
            build_plan({'ABC': 1.}, 0., {'SGOV': 1.}, px, fee_per_order=2., rate=0., band=0.)


if __name__ == '__main__':
    unittest.main()
