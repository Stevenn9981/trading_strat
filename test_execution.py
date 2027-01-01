"""逐标的美元费用和成交时点的回归测试；运行 python -m unittest test_execution。"""
import unittest

import numpy as np
import pandas as pd

from backtest import run_backtest
from data.store import Panel
from execution import rebalance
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
        first_buy, second_buy = (1000. - 2.) / 1.01, (500. - 2.) / 1.01
        after = 2 * first_buy + second_buy
        day_factor = 2. * after / (2 * first_buy + 500.)
        for nav in (res.nav, res.benchmark_nav):
            np.testing.assert_allclose(nav, [1000., first_buy, after, after])
        for nav in (res.twr_nav, res.benchmark_twr_nav):
            np.testing.assert_allclose(nav, [1000., first_buy, first_buy * day_factor, first_buy * day_factor])
        np.testing.assert_allclose(res.trades.amount, [first_buy, second_buy])
        self.assertEqual(list(pd.to_datetime(res.trades.date)), list(pd.to_datetime(list(quotes)[:2])))
        self.assertAlmostEqual(res.daily_returns.loc['2024-01-02'], day_factor - 1.)
        self.assertEqual(res.metrics['benchmark_trade_count'], 2)
        self.assertAlmostEqual(res.metrics['benchmark_transaction_cost_usd'], 4. + .01 * (first_buy + second_buy))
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
        for nav in (res.nav, res.benchmark_nav, res.twr_nav, res.benchmark_twr_nav):
            np.testing.assert_allclose(nav, [1000., 998., 1996., 499.])
        np.testing.assert_allclose(res.daily_returns, [-.002, 1., -.75])
        self.assertEqual(res.metrics['trade_count'], 1)
        self.assertEqual(res.metrics['contribution_count'], 0)
        self.assertEqual(res.metrics['contributions_usd'], 0.)
        self.assertEqual(res.metrics['total_invested_usd'], 1000.)
        self.assertAlmostEqual(res.metrics['net_profit_usd'], -501.)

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


if __name__ == '__main__':
    unittest.main()
