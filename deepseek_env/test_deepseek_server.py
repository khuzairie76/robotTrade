import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from deepseek_env.DeepSeekServer import DeepSeekTrader, app, trading_state, pattern_scores, chart_style_scores


class TestDeepSeekServer(unittest.TestCase):
    def test_prepare_market_analysis_returns_expected_fields(self):
        trader = DeepSeekTrader()
        prices = []
        base_price = 2100.0
        for i in range(60):
            open_price = base_price + ((-1) ** i) * 0.2
            close_price = open_price + (0.1 if i % 3 == 0 else -0.1)
            high_price = max(open_price, close_price) + 0.2
            low_price = min(open_price, close_price) - 0.2
            prices.append([open_price, high_price, low_price, close_price])

        analysis = trader.prepare_market_analysis('XAUUSD', 'H1', prices)

        self.assertIsNotNone(analysis)
        self.assertEqual(analysis['symbol'], 'XAUUSD')
        self.assertEqual(analysis['timeframe'], 'H1')
        self.assertIn('current_price', analysis)
        self.assertIn('pattern', analysis)
        self.assertIn('pattern_confirmed', analysis)
        self.assertIn('trade_style', analysis)
        self.assertIn('structure', analysis)
        self.assertIn('current_support', analysis)
        self.assertIn('current_resistance', analysis)
        self.assertIn('indicators', analysis)
        self.assertIsInstance(analysis['indicators']['RSI'], float)
        self.assertIsInstance(analysis['indicators']['ATR'], float)

    def test_prepare_market_analysis_support_resistance_values(self):
        trader = DeepSeekTrader()
        prices = []
        for i in range(60):
            price = 2000.0 + i * 0.1
            if i % 10 == 5:
                open_price = price
                close_price = price
                high_price = price + 10.0
                low_price = price - 0.2
            elif i % 10 == 0:
                open_price = price
                close_price = price
                high_price = price + 0.2
                low_price = price - 10.0
            else:
                open_price = price
                close_price = price
                high_price = price + 0.3
                low_price = price - 0.3

            prices.append([open_price, high_price, low_price, close_price])

        analysis = trader.prepare_market_analysis('XAUUSD', 'H1', prices)
        self.assertIsInstance(analysis['support_levels'], list)
        self.assertIsInstance(analysis['resistance_levels'], list)
        self.assertGreater(len(analysis['support_levels']), 0)
        self.assertGreater(len(analysis['resistance_levels']), 0)
        self.assertEqual(analysis['current_support'], analysis['support_levels'][0])
        self.assertEqual(analysis['current_resistance'], analysis['resistance_levels'][0])
        self.assertGreaterEqual(analysis['current_resistance'], analysis['current_support'])

    def test_execute_trade_decision_produces_trade_order(self):
        trader = DeepSeekTrader()
        prices = []
        base_price = 2100.0
        for i in range(60):
            open_price = base_price + ((-1) ** i) * 0.2
            close_price = open_price + (0.1 if i % 3 == 0 else -0.1)
            high_price = max(open_price, close_price) + 0.2
            low_price = min(open_price, close_price) - 0.2
            prices.append([open_price, high_price, low_price, close_price])

        analysis = trader.prepare_market_analysis('XAUUSD', 'H1', prices)
        decision = {
            'action': 'BUY',
            'confidence': 70,
            'reasoning': 'test decision',
            'risk_assessment': 'medium',
            'suggested_risk_reward': 1.5,
            'suggested_stop_loss_pips': 30,
            'suggested_take_profit_pips': 45,
            'suggested_exit': 'normal'
        }

        trade_order = trader.execute_trade_decision(decision, analysis, equity=100000)

        self.assertEqual(trade_order['action'], 'BUY')
        self.assertGreater(trade_order['volume'], 0)
        self.assertIn('stop_loss', trade_order)
        self.assertIn('take_profit', trade_order)
        self.assertEqual(trade_order['symbol'], 'XAUUSD')

    def test_trade_result_updates_learning_weights(self):
        client = app.test_client()
        trading_state['consecutive_losses'] = 0
        pattern_scores.clear()
        chart_style_scores.clear()

        payload = {
            'result': 'test',
            'outcome': 'win',
            'pattern': 'Bullish Engulfing',
            'trade_style': 'swing',
            'change_of_character': 'bullish',
            'structure': 'uptrend',
            'pnl': 10
        }
        response = client.post('/api/trade_result', json=payload)
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertEqual(data['status'], 'received')
        self.assertEqual(data['pattern'], 'Bullish Engulfing')
        self.assertEqual(trading_state['consecutive_losses'], 0)
        self.assertGreaterEqual(pattern_scores.get('Bullish Engulfing', 0), 0)
        self.assertGreaterEqual(chart_style_scores.get('swing', 0), 0)
        self.assertGreaterEqual(chart_style_scores.get('bullish', 0), 0)
        self.assertGreaterEqual(chart_style_scores.get('uptrend', 0), 0)

    def test_analyze_endpoint_returns_analysis_with_support_and_resistance(self):
        client = app.test_client()
        prices = []
        base_price = 2100.0
        for i in range(60):
            open_price = base_price + ((-1) ** i) * 0.2
            close_price = open_price + (0.1 if i % 3 == 0 else -0.1)
            high_price = max(open_price, close_price) + 0.2
            low_price = min(open_price, close_price) - 0.2
            prices.append([open_price, high_price, low_price, close_price])

        response = client.post('/api/analyze', json={
            'symbol': 'XAUUSD',
            'timeframe': 'H1',
            'equity': 100000,
            'prices': prices,
            'volumes': [1000 + i * 10 for i in range(len(prices))]
        })

        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertIn('analysis', data)
        self.assertIn('trade_order', data)
        self.assertIn('support_levels', data['analysis'])
        self.assertIn('resistance_levels', data['analysis'])
        self.assertIn('current_support', data['analysis'])
        self.assertIn('current_resistance', data['analysis'])
        self.assertIsInstance(data['analysis']['support_levels'], list)
        self.assertIsInstance(data['analysis']['resistance_levels'], list)
        self.assertGreaterEqual(len(data['analysis']['support_levels']), 0)
        self.assertGreaterEqual(len(data['analysis']['resistance_levels']), 0)

    def test_execute_trade_decision_clamps_extreme_gold_pips(self):
        trader = DeepSeekTrader()
        analysis = {
            'symbol': 'XAUUSD',
            'current_price': 4084.81,
            'indicators': {'ATR': 0.64},
            'pattern_confirmed': False,
            'pattern': 'none',
            'pattern_reason': 'no matching pattern',
            'trade_style': 'scalping',
            'structure': 'uptrend',
            'current_support': 4070.0,
            'current_resistance': 4100.0,
        }
        decision = {
            'action': 'SELL',
            'confidence': 65,
            'reasoning': 'Extreme stop suggested',
            'risk_assessment': 'medium',
            'suggested_risk_reward': 1.5,
            'suggested_stop_loss_pips': 40000,
            'suggested_take_profit_pips': 30000,
            'suggested_exit': 'early'
        }
        trade_order = trader.execute_trade_decision(decision, analysis, equity=100000)
        self.assertEqual(trade_order['action'], 'SELL')
        self.assertGreaterEqual(trade_order['volume'], 0.01)
        self.assertLess(trade_order['stop_loss'], 4200)
        self.assertGreater(trade_order['stop_loss'], 4084.81)
        self.assertLess(trade_order['take_profit'], 4084.81)


if __name__ == '__main__':
    unittest.main()
