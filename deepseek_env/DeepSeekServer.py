#!/usr/bin/env python3
"""
DeepSeek AI Trading Server for MT5 - XAU Optimized
FIXED VERSION: Added get_ai_decision, fixed signal logic, proper error handling
"""

import os
import json
import logging
import re
import time
from datetime import datetime
from flask import Flask, request, jsonify
import numpy as np
import pandas as pd
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

# Configuration
DEEPSEEK_API_KEY = os.getenv('DEEPSEEK_API_KEY', 'your-api-key-here')
DEEPSEEK_BASE_URL = os.getenv('DEEPSEEK_BASE_URL', 'http://localhost:11434/v1')
RISK_PER_TRADE = 0.003
MAX_DAILY_TRADES = 20
SERVER_PORT = 5000
MIN_CONFIDENCE = 65  # Set to 0 for testing, 60 for live trading
MAX_DAILY_LOSS = float(os.getenv('MAX_DAILY_LOSS', '150'))
MAX_DAILY_PROFIT = float(os.getenv('MAX_DAILY_PROFIT', '300'))

# XAU-specific sizing: XAUUSD uses 0.1 pip steps for risk distance.
XAU_PIP_SIZE = 0.1
XAU_FIXED_STOP_PIPS = 30
XAU_FIXED_TP_PIPS = 45
XAU_DEFAULT_RISK_REWARD = 1.5
BREAKEVEN_TRIGGER_PIPS = 20
RANGE_MAX_STOP_PIPS = 100
RANGE_MAX_TP_PIPS = 150
SCALP_MIN_SL_PIPS = 10
SCALP_MAX_SL_PIPS = 35
SCALP_MIN_TP_PIPS = 12
SCALP_MAX_TP_PIPS = 45
SCALP_MIN_PULLBACK_PIPS = 3
SCALP_MAX_PULLBACK_PIPS = 12
XAU_MAX_LIMIT_ENTRY_GAP_PIPS = 35
XAU_RANGE_MAX_TP_PIPS = 80
XAU_DAYTRADE_MAX_TP_PIPS = 90
XAU_SWING_MAX_TP_PIPS = 120
XAU_RANGE_MAX_STOP_PIPS = 70
XAU_DAYTRADE_MAX_STOP_PIPS = 70
XAU_SWING_MAX_STOP_PIPS = 90
XAU_MIN_LOGIC_STOP_PIPS = 18
XAU_MIN_SCALP_LOGIC_STOP_PIPS = 10
XAU_MIN_LOGIC_TP_PIPS = 16
XAU_MIN_STOP_SPREAD_MULTIPLIER = 3.0
XAU_MIN_TP_SPREAD_MULTIPLIER = 4.0
XAU_DEFAULT_MIN_RR = 1.2
XAU_DEFAULT_MAX_RR = 2.2
XAU_SANITY_MIN = float(os.getenv('XAU_SANITY_MIN', '2500'))
XAU_SANITY_MAX = float(os.getenv('XAU_SANITY_MAX', '5000'))
MAX_PRICE_DRIFT_VS_QUOTE = float(os.getenv('MAX_PRICE_DRIFT_VS_QUOTE', '0.03'))

# Signal stability controls (without bar-close locking)
SIGNAL_CONFIRMATION_REQUIRED = 2
OPPOSITE_SIGNAL_COOLDOWN_SEC = 180
FLIP_MIN_CONFIDENCE_DELTA = 6
FAST_TRACK_CONFIDENCE = 75
FAST_TRACK_FLIP_CONFIDENCE = 82
HIGH_CONFIDENCE_BYPASS = 90

# Model name - change to your Ollama model e.g. "deepseek-r1:7b" or "deepseek-coder"
DEEPSEEK_MODEL = os.getenv('DEEPSEEK_MODEL', 'deepseek-r1:7b')
AI_REQUEST_TIMEOUT_SEC = float(os.getenv('AI_REQUEST_TIMEOUT_SEC', '55'))
AI_MAX_TOKENS = int(os.getenv('AI_MAX_TOKENS', '420'))
AI_MAX_RETRIES = int(os.getenv('AI_MAX_RETRIES', '0'))
# Keep decision responses short enough for local inference latency.
AI_DECISION_MAX_TOKENS = int(os.getenv('AI_DECISION_MAX_TOKENS', '320'))
# Force trading is disabled for live auto trading.
FORCE_TRADES = False
# Maximum lots when forcing trades (safety cap)
MAX_FORCE_VOLUME = float(os.getenv('MAX_FORCE_VOLUME', '1.0'))
# Pattern-based weighting model for historical trade outcomes
pattern_scores = {}
chart_style_scores = {}
PATTERN_WEIGHT_DECAY = 0.9
PATTERN_WEIGHT_STEP = 1.0
PATTERN_WEIGHT_CAP = 3.0


def update_pattern_weight(pattern: str, outcome: str):
    if not pattern or pattern.lower() == 'none':
        return
    current = pattern_scores.get(pattern, 0.0)
    if outcome == 'win':
        current = min(current + PATTERN_WEIGHT_STEP, PATTERN_WEIGHT_CAP)
    elif outcome == 'loss':
        current = max(current - PATTERN_WEIGHT_STEP, -PATTERN_WEIGHT_CAP)
    pattern_scores[pattern] = round(current * PATTERN_WEIGHT_DECAY, 2)
    logger.info(f"Pattern weight updated: {pattern} -> {pattern_scores[pattern]} (outcome={outcome})")


def update_chart_style_weight(tag: str, outcome: str):
    if not tag or tag.lower() == 'none':
        return
    current = chart_style_scores.get(tag, 0.0)
    if outcome == 'win':
        current = min(current + PATTERN_WEIGHT_STEP, PATTERN_WEIGHT_CAP)
    elif outcome == 'loss':
        current = max(current - PATTERN_WEIGHT_STEP, -PATTERN_WEIGHT_CAP)
    chart_style_scores[tag] = round(current * PATTERN_WEIGHT_DECAY, 2)
    logger.info(f"Chart style weight updated: {tag} -> {chart_style_scores[tag]} (outcome={outcome})")

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.FileHandler('deepseek_trader.log'), logging.StreamHandler()]
)
logger = logging.getLogger(__name__)

app = Flask(__name__)

# Initialize DeepSeek/Ollama client
try:
    client = OpenAI(
        api_key=DEEPSEEK_API_KEY,
        base_url=DEEPSEEK_BASE_URL,
        max_retries=AI_MAX_RETRIES,
    )
    logger.info(
        f"DeepSeek client initialized | Model: {DEEPSEEK_MODEL} | URL: {DEEPSEEK_BASE_URL} "
        f"| timeout={AI_REQUEST_TIMEOUT_SEC}s | retries={AI_MAX_RETRIES}"
    )
except Exception as e:
    logger.warning(f"DeepSeek not available: {e}")
    client = None

trading_state = {
    'daily_trades': 0,
    'last_trade_date': None,
    'equity': 0.0,
    'day_start_equity': None,
    'daily_equity_pnl': 0.0,
    'daily_realized_pnl': 0.0,
    'daily_cap_blocked': False,
    'daily_cap_reason': None,
    'consecutive_losses': 0,
    'last_trade_outcome': None,
    'last_trade_order': None,
    'pending_action': None,
    'pending_count': 0,
    'last_signal_time': None,
    'last_trade_time': None,
    'last_executed_action': None,
    'last_executed_confidence': 0
}


def _as_float(value, default=0.0):
    try:
        return float(value)
    except Exception:
        return float(default)


def reset_daily_state_if_needed(current_equity=None):
    current_date = datetime.now().date()
    incoming_equity = _as_float(current_equity, 0.0)
    existing_start = _as_float(trading_state.get('day_start_equity'), 0.0)

    if trading_state.get('last_trade_date') == current_date:
        # Backfill same-day anchor when the first reliable equity arrives after startup.
        if incoming_equity > 0 and existing_start <= 0:
            trading_state['day_start_equity'] = incoming_equity
            trading_state['daily_equity_pnl'] = 0.0
        return

    state_equity = _as_float(trading_state.get('equity'), 0.0)
    if incoming_equity > 0:
        start_equity = incoming_equity
    elif state_equity > 0:
        start_equity = state_equity
    elif existing_start > 0:
        start_equity = existing_start
    else:
        start_equity = 0.0

    trading_state['daily_trades'] = 0
    trading_state['day_start_equity'] = start_equity
    trading_state['daily_equity_pnl'] = 0.0
    trading_state['daily_realized_pnl'] = 0.0
    trading_state['daily_cap_blocked'] = False
    trading_state['daily_cap_reason'] = None
    trading_state['last_trade_date'] = current_date


def update_daily_equity_pnl(current_equity):
    equity = _as_float(current_equity, trading_state.get('equity', 0.0))
    start_equity = _as_float(trading_state.get('day_start_equity', equity), equity)
    trading_state['daily_equity_pnl'] = round(equity - start_equity, 2)


def evaluate_daily_cap_status():
    daily_pnl = _as_float(trading_state.get('daily_equity_pnl', 0.0), 0.0)
    reason = None

    if MAX_DAILY_LOSS > 0 and daily_pnl <= -MAX_DAILY_LOSS:
        reason = (
            f"Daily loss cap reached: PnL={daily_pnl:.2f}, "
            f"cap=-{MAX_DAILY_LOSS:.2f}"
        )
    elif MAX_DAILY_PROFIT > 0 and daily_pnl >= MAX_DAILY_PROFIT:
        reason = (
            f"Daily profit cap reached: PnL={daily_pnl:.2f}, "
            f"cap={MAX_DAILY_PROFIT:.2f}"
        )

    trading_state['daily_cap_blocked'] = bool(reason)
    trading_state['daily_cap_reason'] = reason
    return reason


class RiskManager:
    @staticmethod
    def calculate_position_size(equity, entry_price, stop_loss, symbol=None, risk_percent=0.005, confirmed=False, confidence=0):
        # Hard guardrail: never allow risk budget above configured max per trade.
        risk_percent = min(float(risk_percent), float(RISK_PER_TRADE))

        risk_amount = equity * risk_percent
        price_risk = abs(entry_price - stop_loss)
        if price_risk == 0:
            return 0

        contract_size = RiskManager.get_contract_size(symbol)
        return round(risk_amount / (price_risk * contract_size), 2)

    @staticmethod
    def get_contract_size(symbol=None):
        if not symbol:
            return 100000
        symbol = symbol.upper()
        if 'XAU' in symbol or 'GOLD' in symbol:
            return 100
        # Standard Forex/CFD contract sizing assumption for major pairs
        return 100000

    @staticmethod
    def get_pip_size(symbol=None):
        if not symbol:
            return 0.0001
        symbol = symbol.upper()
        if 'XAU' in symbol or 'GOLD' in symbol:
            return XAU_PIP_SIZE
        if symbol.endswith('JPY') or symbol.endswith('JPYUSD') or symbol.endswith('USDJPY'):
            return 0.01
        return 0.0001

    @staticmethod
    def calculate_stop_loss(current_price, atr, direction, is_xau=False):
        if is_xau:
            # Fixed stop for XAUUSD: keeps risk distance consistent.
            # while keeping a consistent risk distance for every trade.
            stop_distance = XAU_FIXED_STOP_PIPS * XAU_PIP_SIZE
        else:
            multiplier = 1.8
            min_stop = 0.00050
            max_stop_distance = current_price * RISK_PER_TRADE
            stop_distance = max(atr * multiplier, min_stop)
            stop_distance = min(stop_distance, max_stop_distance)

        if direction == "BUY":
            return current_price - stop_distance
        else:
            return current_price + stop_distance

    @staticmethod
    def calculate_take_profit(entry_price, stop_loss, direction, risk_reward=2.0, is_xau=False):
        """
        Calculate take profit based on direction.
        For BUY: TP is above entry (reward)
        For SELL: TP is below entry (reward)
        """
        if is_xau:
            tp_distance = XAU_FIXED_TP_PIPS * XAU_PIP_SIZE
        else:
            risk = abs(entry_price - stop_loss)
            tp_distance = risk * risk_reward

        if direction == "BUY":
            return entry_price + tp_distance
        else:  # SELL
            return entry_price - tp_distance

    @staticmethod
    def adjust_stop_loss_for_breakeven(entry_price, stop_loss, direction, current_price, is_xau=False):
        if is_xau:
            trigger_distance = BREAKEVEN_TRIGGER_PIPS * XAU_PIP_SIZE
        else:
            trigger_distance = abs(entry_price - stop_loss) * 0.5

        if direction == 'BUY' and current_price >= entry_price + trigger_distance:
            return entry_price + (0.1 * XAU_PIP_SIZE if is_xau else (abs(entry_price - stop_loss) * 0.1))
        elif direction == 'SELL' and current_price <= entry_price - trigger_distance:
            return entry_price - (0.1 * XAU_PIP_SIZE if is_xau else (abs(entry_price - stop_loss) * 0.1))

        return stop_loss


class MarketAnalyzer:
    @staticmethod
    def calculate_indicators(prices, volumes=None):
        df = pd.DataFrame(prices, columns=['open', 'high', 'low', 'close'])

        df['SMA_10'] = df['close'].rolling(window=10).mean()
        df['SMA_20'] = df['close'].rolling(window=20).mean()
        df['SMA_50'] = df['close'].rolling(window=50).mean()

        df['EMA_12'] = df['close'].ewm(span=12, adjust=False).mean()
        df['EMA_26'] = df['close'].ewm(span=26, adjust=False).mean()
        df['MACD'] = df['EMA_12'] - df['EMA_26']
        df['MACD_signal'] = df['MACD'].ewm(span=9, adjust=False).mean()

        delta = df['close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        df['RSI'] = 100 - (100 / (1 + rs))

        df['BB_middle'] = df['close'].rolling(window=20).mean()
        bb_std = df['close'].rolling(window=20).std()
        df['BB_upper'] = df['BB_middle'] + (bb_std * 2)
        df['BB_lower'] = df['BB_middle'] - (bb_std * 2)

        df['EMA_50'] = df['close'].ewm(span=50, adjust=False).mean()
        df['EMA_100'] = df['close'].ewm(span=100, adjust=False).mean()
        df['trend_strength'] = np.where(df['EMA_100'] != 0,
                                       (df['EMA_50'] - df['EMA_100']) / df['EMA_100'] * 100,
                                       0)
        df['MA_5'] = df['close'].rolling(window=5).mean()
        df['momentum'] = df['close'].diff(5)
        df['stoch_k'] = df['close'].rolling(window=14).apply(
            lambda x: 100 * ((x.iloc[-1] - x.min()) / (x.max() - x.min())) if x.max() != x.min() else 0,
            raw=False
        )
        df['stoch_d'] = df['stoch_k'].rolling(window=3).mean()

        tp = (df['high'] + df['low'] + df['close']) / 3
        tp_sma = tp.rolling(window=14).mean()
        tp_mad = tp.rolling(window=14).apply(lambda x: np.mean(np.abs(x - np.mean(x))), raw=True)
        df['CCI'] = np.where(tp_mad != 0, (tp - tp_sma) / (0.015 * tp_mad), 0)

        if volumes:
            df['volume'] = volumes
            df['volume_SMA'] = df['volume'].rolling(window=20).mean()
            df['volume_ratio'] = df['volume'] / df['volume_SMA']

        bb_range = df['BB_upper'] - df['BB_lower']
        df['bb_position'] = np.where(bb_range != 0,
                                     (df['close'] - df['BB_lower']) / bb_range * 100,
                                     50)

        high_low = df['high'] - df['low']
        high_close = np.abs(df['high'] - df['close'].shift())
        low_close = np.abs(df['low'] - df['close'].shift())
        ranges = pd.concat([high_low, high_close, low_close], axis=1)
        true_range = np.max(ranges, axis=1)
        df['ATR'] = true_range.rolling(14).mean()

        return df.fillna(0)

    @staticmethod
    def _find_swing_points(df):
        highs = df['high']
        lows = df['low']
        swing_highs = []
        swing_lows = []
        for i in range(2, len(df) - 2):
            prev_highs = highs.iloc[i - 2:i]
            next_highs = highs.iloc[i + 1:i + 3]
            if highs.iloc[i] > max(prev_highs.max(), next_highs.max()):
                swing_highs.append((i, highs.iloc[i]))

            prev_lows = lows.iloc[i - 2:i]
            next_lows = lows.iloc[i + 1:i + 3]
            if lows.iloc[i] < min(prev_lows.min(), next_lows.min()):
                swing_lows.append((i, lows.iloc[i]))
        return swing_highs, swing_lows

    @staticmethod
    def calculate_support_resistance(df, max_levels=3):
        swing_highs, swing_lows = MarketAnalyzer._find_swing_points(df)
        resistances = sorted({h for _, h in swing_highs}, reverse=True)[:max_levels]
        supports = sorted({l for _, l in swing_lows})[:max_levels]
        return supports, resistances

    @staticmethod
    def detect_market_structure(df):
        if len(df) < 20:
            return 'neutral'
        ema50 = df['EMA_50'].iloc[-1]
        ema100 = df['EMA_100'].iloc[-1]
        slope = ema50 - df['EMA_50'].iloc[-10]
        if ema50 > ema100 and slope > 0:
            return 'uptrend'
        if ema50 < ema100 and slope < 0:
            return 'downtrend'
        return 'range'

    @staticmethod
    def detect_change_of_character(df):
        if len(df) < 12:
            return 'none'

        swing_highs, swing_lows = MarketAnalyzer._find_swing_points(df)
        if len(swing_highs) < 2 or len(swing_lows) < 2:
            return 'none'

        last_high = swing_highs[-1][1]
        prev_high = swing_highs[-2][1]
        last_low = swing_lows[-1][1]
        prev_low = swing_lows[-2][1]
        current_close = df['close'].iloc[-1]

        if current_close > prev_high and current_close > last_high:
            return 'bullish'
        if current_close < prev_low and current_close < last_low:
            return 'bearish'
        return 'none'

    @staticmethod
    def classify_trade_style(df, is_xau=False):
        if df.empty:
            return 'unknown'

        atr = df['ATR'].iloc[-1]
        price = df['close'].iloc[-1]
        recent_range = float((df['high'].iloc[-10:] - df['low'].iloc[-10:]).mean()) if len(df) >= 10 else price * 0.001
        percent_atr = atr / price if price else 0

        if is_xau:
            if atr < 1.0 or percent_atr < 0.0003:
                return 'scalping'
            if percent_atr < 0.0012:
                return 'daytrade'
            return 'swing'

        if percent_atr < 0.0005 or recent_range < price * 0.00075:
            return 'scalping'
        if percent_atr < 0.0015:
            return 'daytrade'
        return 'swing'


class DeepSeekTrader:
    def __init__(self):
        self.risk_manager = RiskManager()
        self.market_analyzer = MarketAnalyzer()

    def _bar_open(self, bar):
        return bar[0]

    def _bar_high(self, bar):
        return bar[1]

    def _bar_low(self, bar):
        return bar[2]

    def _bar_close(self, bar):
        return bar[3]

    def _bar_body(self, bar):
        return abs(self._bar_close(bar) - self._bar_open(bar))

    def _bar_midpoint(self, bar):
        return (self._bar_high(bar) + self._bar_low(bar)) / 2

    def _avg_body(self, bars, recent_bars=12):
        sample = [self._bar_body(bar) for bar in bars[-(recent_bars + 3):-3]]
        if not sample:
            return 0
        return float(np.mean(sample))

    def _close_avg(self, closes, index, window=5):
        if index + 1 < window:
            return float(np.mean(closes[:index + 1])) if index >= 0 else 0
        return float(np.mean(closes[index - window + 1:index + 1]))

    def detect_candlestick_pattern(self, prices, df):
        if len(prices) < 4:
            return {'pattern': 'none', 'pattern_confirmed': False, 'pattern_reason': 'not enough bars'}

        closes = [bar[3] for bar in prices]
        prev1 = prices[-2]
        prev2 = prices[-3]
        prev3 = prices[-4]
        avg_body = self._avg_body(prices)
        pattern = 'none'
        confirmed = False
        reason = ''

        def rsi_value():
            return float(df['RSI'].iloc[-1]) if 'RSI' in df.columns else 0.0

        def cci_value():
            return float(df['CCI'].iloc[-1]) if 'CCI' in df.columns else 0.0

        # 3 Black Crows / 3 White Soldiers
        if (self._bar_open(prev3) - self._bar_close(prev3) > avg_body and
            self._bar_open(prev2) - self._bar_close(prev2) > avg_body and
            self._bar_open(prev1) - self._bar_close(prev1) > avg_body and
            self._bar_midpoint(prev2) < self._bar_midpoint(prev3) and
            self._bar_midpoint(prev1) < self._bar_midpoint(prev2)):
            pattern = '3 Black Crows'
            if cci_value() > 50:
                confirmed = True
                reason = 'CCI confirmed bearish momentum'
            else:
                reason = 'pattern found, CCI not confirmed'

        elif (self._bar_close(prev3) - self._bar_open(prev3) > avg_body and
              self._bar_close(prev2) - self._bar_open(prev2) > avg_body and
              self._bar_close(prev1) - self._bar_open(prev1) > avg_body and
              self._bar_midpoint(prev2) > self._bar_midpoint(prev3) and
              self._bar_midpoint(prev1) > self._bar_midpoint(prev2)):
            pattern = '3 White Soldiers'
            if cci_value() < -50:
                confirmed = True
                reason = 'CCI confirmed bullish momentum'
            else:
                reason = 'pattern found, CCI not confirmed'

        # Bearish/Bullish Engulfing
        if pattern == 'none':
            ma5 = df['MA_5'].tolist() if 'MA_5' in df.columns else None
            trend_ok = False
            if ma5 is not None and len(ma5) >= 3:
                trend_ok = self._bar_midpoint(prev2) < ma5[-3] if self._bar_close(prev2) < self._bar_open(prev2) else self._bar_midpoint(prev2) > ma5[-3]

            if (self._bar_open(prev2) > self._bar_close(prev2) and
                self._bar_close(prev1) - self._bar_open(prev1) > avg_body and
                self._bar_close(prev1) > self._bar_open(prev2) and
                self._bar_open(prev1) < self._bar_close(prev2) and
                trend_ok):
                pattern = 'Bullish Engulfing'
                if rsi_value() < 40:
                    confirmed = True
                    reason = 'RSI confirmed bullish reversal'
                else:
                    reason = 'pattern found, RSI not confirmed'

            elif (self._bar_open(prev2) < self._bar_close(prev2) and
                  self._bar_open(prev1) - self._bar_close(prev1) > avg_body and
                  self._bar_close(prev1) < self._bar_open(prev2) and
                  self._bar_open(prev1) > self._bar_close(prev2) and
                  trend_ok):
                pattern = 'Bearish Engulfing'
                if rsi_value() > 60:
                    confirmed = True
                    reason = 'RSI confirmed bearish reversal'
                else:
                    reason = 'pattern found, RSI not confirmed'

        # Morning/Evening Star and Doji patterns
        if pattern == 'none':
            body2 = self._bar_body(prev2)
            is_doji = body2 < avg_body * 0.1
            is_small_body = body2 < avg_body * 0.5

            if (self._bar_close(prev3) > self._bar_open(prev3) and
                is_doji and
                self._bar_close(prev2) > self._bar_close(prev3) and
                self._bar_open(prev2) > self._bar_open(prev3) and
                self._bar_open(prev1) < self._bar_close(prev2) and
                self._bar_close(prev1) < self._bar_close(prev2)):
                pattern = 'Evening Doji Star'
                if rsi_value() > 60:
                    confirmed = True
                    reason = 'RSI confirmed bearish continuation'
                else:
                    reason = 'pattern found, RSI not confirmed'

            elif (self._bar_close(prev3) > self._bar_open(prev3) and
                  is_small_body and
                  self._bar_close(prev2) > self._bar_close(prev3) and
                  self._bar_open(prev2) > self._bar_open(prev3) and
                  self._bar_close(prev1) < self._bar_midpoint(prev3)):
                pattern = 'Evening Star'
                if rsi_value() > 60:
                    confirmed = True
                    reason = 'RSI confirmed bearish continuation'
                else:
                    reason = 'pattern found, RSI not confirmed'

            elif (self._bar_open(prev3) > self._bar_close(prev3) and
                  is_doji and
                  self._bar_close(prev2) < self._bar_close(prev3) and
                  self._bar_open(prev2) < self._bar_open(prev3) and
                  self._bar_open(prev1) > self._bar_close(prev2) and
                  self._bar_close(prev1) > self._bar_close(prev2)):
                pattern = 'Morning Doji Star'
                if rsi_value() < 40:
                    confirmed = True
                    reason = 'RSI confirmed bullish reversal'
                else:
                    reason = 'pattern found, RSI not confirmed'

            elif (self._bar_open(prev3) > self._bar_close(prev3) and
                  is_small_body and
                  self._bar_close(prev2) < self._bar_close(prev3) and
                  self._bar_open(prev2) < self._bar_open(prev3) and
                  self._bar_close(prev1) > self._bar_midpoint(prev3)):
                pattern = 'Morning Star'
                if rsi_value() < 40:
                    confirmed = True
                    reason = 'RSI confirmed bullish reversal'
                else:
                    reason = 'pattern found, RSI not confirmed'

        if pattern == 'none':
            return {'pattern': 'none', 'pattern_confirmed': False, 'pattern_reason': 'no matching pattern'}

        return {'pattern': pattern, 'pattern_confirmed': confirmed, 'pattern_reason': reason}

    def prepare_market_analysis(self, symbol, timeframe, prices, volumes=None):
        df = self.market_analyzer.calculate_indicators(prices, volumes)
        latest = df.iloc[-1] if not df.empty else None
        if latest is None:
            return None

        is_xau = 'XAU' in symbol.upper() or 'GOLD' in symbol.upper()
        decimals = 2 if is_xau else 5

        # Detect trend for context
        prev_5 = df['close'].iloc[-6:-1].mean() if len(df) >= 6 else latest['close']
        trend = "UP" if latest['close'] > prev_5 else "DOWN"

        pattern_data = self.detect_candlestick_pattern(prices, df)
        pattern_weight = round(pattern_scores.get(pattern_data['pattern'], 0), 2)
        support_levels, resistance_levels = self.market_analyzer.calculate_support_resistance(df, max_levels=3)
        structure = self.market_analyzer.detect_market_structure(df)
        change_of_character = self.market_analyzer.detect_change_of_character(df)
        trade_style = self.market_analyzer.classify_trade_style(df, is_xau)
        current_price = float(latest['close'])

        # Use nearest actionable S/R around current price, not far historical extremes.
        supports_below = [s for s in support_levels if s < current_price]
        resistances_above = [r for r in resistance_levels if r > current_price]
        current_support = max(supports_below) if supports_below else (max(support_levels) if support_levels else None)
        current_resistance = min(resistances_above) if resistances_above else (min(resistance_levels) if resistance_levels else None)
        support_distance = round(latest['close'] - current_support, 2) if current_support is not None else None
        resistance_distance = round(current_resistance - latest['close'], 2) if current_resistance is not None else None

        return {
            'symbol': symbol,
            'timeframe': timeframe,
            'current_price': latest['close'],
            'is_xau': is_xau,
            'trend': trend,
            'trend_strength': round(latest['trend_strength'], 2),
            'bb_position': round(latest['bb_position'], 1),
            'pattern': pattern_data['pattern'],
            'pattern_confirmed': pattern_data['pattern_confirmed'],
            'pattern_reason': pattern_data['pattern_reason'],
            'pattern_weight': pattern_weight,
            'trade_style': trade_style,
            'structure': structure,
            'change_of_character': change_of_character,
            'support_levels': support_levels,
            'resistance_levels': resistance_levels,
            'current_support': current_support,
            'current_resistance': current_resistance,
            'support_distance': support_distance,
            'resistance_distance': resistance_distance,
            'indicators': {
                'SMA_10': round(latest['SMA_10'], decimals),
                'SMA_20': round(latest['SMA_20'], decimals),
                'SMA_50': round(latest['SMA_50'], decimals),
                'EMA_50': round(latest['EMA_50'], decimals),
                'EMA_100': round(latest['EMA_100'], decimals),
                'RSI': round(latest['RSI'], 2),
                'CCI': round(latest['CCI'], 2),
                'MACD': round(latest['MACD'], decimals),
                'MACD_signal': round(latest['MACD_signal'], decimals),
                'momentum': round(latest['momentum'], decimals),
                'stoch_k': round(latest['stoch_k'], 2),
                'stoch_d': round(latest['stoch_d'], 2),
                'ATR': round(latest['ATR'], decimals),
                'BB_upper': round(latest['BB_upper'], decimals),
                'BB_lower': round(latest['BB_lower'], decimals),
                'volume_ratio': round(latest.get('volume_ratio', 0), 2)
            }
        }

    # ------------------------------------------------------------------ #
    #  BUG FIX: This method was referenced but never implemented.         #
    #  Now it calls DeepSeek/Ollama and parses a structured JSON reply.   #
    # ------------------------------------------------------------------ #
    def get_ai_decision(self, analysis: dict, mtf_context: dict | None = None) -> dict | None:
        """
        Calls the DeepSeek model (via Ollama or API) and asks it to return
        a structured trade decision as JSON.
        Returns a decision dict or None on failure.
        """
        if client is None:
            return None

        ind = analysis['indicators']

        def _extract_confidence_from_text(text: str) -> int | None:
            if not text:
                return None

            # Prefer explicit "confidence" mentions over generic percentages.
            match = re.search(r"confidence[^0-9]{0,20}(\d{1,3})(?:\s*%)?", text, re.IGNORECASE)
            if not match:
                match = re.search(r"\b(\d{1,3})\s*%", text)
            if not match:
                return None

            try:
                value = int(match.group(1))
            except Exception:
                return None

            return max(0, min(100, value))

        def _build_prompt(compact: bool = False) -> str:
            mtf_line = ""
            if mtf_context:
                mtf_line = (
                    f" mtf_bias={mtf_context.get('higher_bias')}"
                    f" breakout={mtf_context.get('breakout')}"
                    f" range={mtf_context.get('range_setup')}"
                )

            if compact:
                return (
                    "Return ONLY one line in this exact format (no extra text): "
                    "ACTION|CONFIDENCE|SL_PIPS|TP_PIPS|RR|RISK|REASON. "
                    "ACTION must be BUY/SELL/HOLD. "
                    f"sym={analysis['symbol']} tf={analysis['timeframe']} px={analysis['current_price']} "
                    f"trend={analysis['trend']} struct={analysis['structure']} style={analysis['trade_style']} "
                    f"rsi={ind['RSI']} macd={ind['MACD']} macds={ind['MACD_signal']} atr={ind['ATR']}"
                    f"{mtf_line}. "
                    "Rules: action in BUY/SELL/HOLD; HOLD if confidence<60; XAU stop 20-70 pips; "
                    "tp near 1.2-2.0R; REASON <= 50 chars."
                )

            return (
                "Return ONLY one line in this exact format (no extra text): "
                "ACTION|CONFIDENCE|SL_PIPS|TP_PIPS|RR|RISK|REASON. "
                "ACTION must be BUY/SELL/HOLD. "
                f"symbol={analysis['symbol']} timeframe={analysis['timeframe']} price={analysis['current_price']} "
                f"trend={analysis['trend']} structure={analysis['structure']} style={analysis['trade_style']} "
                f"choch={analysis['change_of_character']} pattern={analysis['pattern']} "
                f"pattern_confirmed={analysis['pattern_confirmed']} "
                f"support_dist={analysis['support_distance']} resistance_dist={analysis['resistance_distance']} "
                f"rsi={ind['RSI']} cci={analysis['indicators'].get('CCI', 0)} macd={ind['MACD']} "
                f"macd_signal={ind['MACD_signal']} atr={ind['ATR']} vol_ratio={ind['volume_ratio']}"
                f"{mtf_line}. "
                "Rules: action BUY/SELL/HOLD; if confidence<60 prefer HOLD; "
                "for XAU keep stop 20-70 pips and TP around 1.2-2.0R; REASON <= 60 chars."
            )

        try:
            started_at = time.monotonic()
            effective_max_tokens = max(160, min(AI_MAX_TOKENS, AI_DECISION_MAX_TOKENS))
            retry_max_tokens = min(900, max(AI_MAX_TOKENS, AI_DECISION_MAX_TOKENS))
            if retry_max_tokens <= effective_max_tokens:
                retry_max_tokens = min(900, effective_max_tokens + 160)

            def _call_model(prompt_text: str, token_budget: int):
                one_shot_client = client.with_options(
                    timeout=AI_REQUEST_TIMEOUT_SEC,
                    max_retries=0,
                )
                return one_shot_client.chat.completions.create(
                    model=DEEPSEEK_MODEL,
                    messages=[
                        {"role": "system", "content": "Output exactly one terse line in requested format. No chain-of-thought."},
                        {"role": "user", "content": prompt_text}
                    ],
                    temperature=0.1,
                    max_tokens=token_budget,
                    extra_body={"think": False},
                )

            response = _call_model(_build_prompt(compact=False), effective_max_tokens)

            finish_reason = response.choices[0].finish_reason if response.choices else None
            logger.info(f"Finish reason: {finish_reason}")

            if finish_reason == 'length':
                logger.warning(
                    f"AI output truncated at {effective_max_tokens} tokens; retrying with compact prompt and budget={retry_max_tokens}"
                )
                response = _call_model(_build_prompt(compact=True), retry_max_tokens)
                finish_reason = response.choices[0].finish_reason if response.choices else None
                logger.info(f"Finish reason after compact retry: {finish_reason}")

            if not response.choices:
                logger.error("No choices in response")
                return None

            choice = response.choices[0]
            message = choice.message

            # Try to get response from content first, then reasoning
            raw = message.content if message.content else ""

            # If content is empty but reasoning exists, try to extract JSON from reasoning
            if not raw.strip() and hasattr(message, 'reasoning') and message.reasoning:
                logger.info("Content is empty, trying reasoning field...")
                raw = message.reasoning

            if not raw:
                logger.error("Both content and reasoning are empty")
                trend = str(analysis.get('trend', 'DOWN')).upper()
                action = 'HOLD'
                confidence = 55
                if trend == 'UP':
                    action = 'BUY'
                    confidence = 62
                elif trend == 'DOWN':
                    action = 'SELL'
                    confidence = 62

                # Keep this in AI path to avoid unnecessary rule fallback churn on empty model payloads.
                return {
                    'action': action,
                    'confidence': confidence,
                    'reasoning': 'AI empty payload fallback',
                    'risk_assessment': 'medium',
                    'suggested_risk_reward': 1.5,
                    'suggested_stop_loss_pips': 30,
                    'suggested_take_profit_pips': 45,
                }

            raw = raw.strip()
            safe_preview = str(raw[:300]).encode('ascii', errors='replace').decode('ascii')
            logger.info(f"Response length: {len(raw)} chars, first 300: {safe_preview}")

            # Strip markdown fences if the model added them
            if raw.startswith("```"):
                raw = raw.split("```")[1]
                if raw.startswith("json"):
                    raw = raw[4:]
            raw = raw.strip()

            # Parse preferred one-line pipe format first; fallback to JSON extraction if model deviates.
            decision = None
            line = raw.splitlines()[0].strip() if raw else ""
            if '|' in line:
                parts = [p.strip() for p in line.split('|', 6)]
                if len(parts) == 7:
                    decision = {
                        'action': parts[0],
                        'confidence': int(float(parts[1])) if parts[1] else 55,
                        'suggested_stop_loss_pips': float(parts[2]) if parts[2] else 30,
                        'suggested_take_profit_pips': float(parts[3]) if parts[3] else 45,
                        'suggested_risk_reward': float(parts[4]) if parts[4] else 1.5,
                        'risk_assessment': parts[5] or 'medium',
                        'reasoning': parts[6] or 'AI terse output'
                    }

            if decision is None:
                try:
                    decision = json.loads(raw)
                except json.JSONDecodeError:
                    match = re.search(r"\{.*\}", raw, re.DOTALL)
                    if match:
                        logger.info("Attempting to parse JSON from extracted object")
                        decision = json.loads(match.group(0))
                    else:
                        match_action = re.search(r"\b(BUY|SELL|HOLD)\b", raw, re.IGNORECASE)
                        parsed_conf = _extract_confidence_from_text(raw)
                        if match_action:
                            decision = {
                                'action': match_action.group(1).upper(),
                                'confidence': parsed_conf if parsed_conf is not None else 55,
                                'reasoning': 'Recovered from terse/non-JSON model output',
                                'risk_assessment': 'medium',
                                'suggested_risk_reward': 1.5,
                                'suggested_stop_loss_pips': 30,
                                'suggested_take_profit_pips': 45,
                            }
                        else:
                            raise

            if 'action' not in decision:
                logger.warning(f"AI response missing action key: {decision}")
                return None

            decision.setdefault('confidence', 55)
            decision.setdefault('reasoning', 'AI returned partial decision')
            decision.setdefault('risk_assessment', 'medium')
            decision.setdefault('suggested_risk_reward', 1.5)
            decision.setdefault('suggested_stop_loss_pips', 30)
            decision.setdefault('suggested_take_profit_pips', 45)

            # Normalise action to uppercase
            decision["action"] = decision["action"].upper()
            if decision["action"] == "SCALP":
                structure = analysis.get('structure', 'neutral')
                trend = analysis.get('trend', 'DOWN')
                rsi = float(analysis.get('indicators', {}).get('RSI', 50) or 50)
                macd = float(analysis.get('indicators', {}).get('MACD', 0) or 0)
                macd_signal = float(analysis.get('indicators', {}).get('MACD_signal', 0) or 0)
                support_distance = analysis.get('support_distance')
                resistance_distance = analysis.get('resistance_distance')

                scalp_side = "HOLD"
                if structure == 'range' and support_distance is not None and resistance_distance is not None:
                    scalp_side = "BUY" if support_distance <= resistance_distance else "SELL"
                elif trend == 'UP' and rsi < 72:
                    scalp_side = "BUY"
                elif trend == 'DOWN' and rsi > 28:
                    scalp_side = "SELL"
                elif macd >= macd_signal:
                    scalp_side = "BUY"
                else:
                    scalp_side = "SELL"

                decision["action"] = scalp_side
                decision["execution_profile"] = "SCALP"
                decision["reasoning"] = f"{decision.get('reasoning', '')} | scalp resolved to {scalp_side}".strip(' |')

            if decision["action"] not in ("BUY", "SELL", "HOLD"):
                decision["action"] = "HOLD"

            safe_reasoning = str(decision['reasoning']).encode('ascii', errors='replace').decode('ascii')
            elapsed_sec = time.monotonic() - started_at
            logger.info(
                f"AI decision: {decision['action']} | Confidence: {decision['confidence']}% | "
                f"elapsed={elapsed_sec:.2f}s | {safe_reasoning}"
            )
            return decision

        except (json.JSONDecodeError, ValueError) as e:
            safe_raw = str(raw).encode('ascii', errors='replace').decode('ascii')
            logger.error(f"Failed to parse AI JSON response: {e} | raw: {safe_raw[:1200]}")
            trend = str(analysis.get('trend', 'DOWN')).upper()
            action = 'HOLD'
            confidence = 55
            if trend == 'UP':
                action = 'BUY'
                confidence = 62
            elif trend == 'DOWN':
                action = 'SELL'
                confidence = 62
            return {
                'action': action,
                'confidence': confidence,
                'reasoning': 'AI parse fallback',
                'risk_assessment': 'medium',
                'suggested_risk_reward': 1.5,
                'suggested_stop_loss_pips': 30,
                'suggested_take_profit_pips': 45,
            }
        except Exception as e:
            logger.error(f"AI call failed (timeout={AI_REQUEST_TIMEOUT_SEC}s, retries=0): {e}")
            return None

    def evaluate_snr_context(self, analysis: dict) -> dict:
        price = analysis.get('current_price')
        support = analysis.get('current_support')
        resistance = analysis.get('current_resistance')
        indicators = analysis.get('indicators', {})
        atr = float(indicators.get('ATR', 0) or 0)
        rsi = float(indicators.get('RSI', 50) or 50)
        vol_ratio = float(indicators.get('volume_ratio', 1) or 1)

        breakout_up = resistance is not None and price > resistance and rsi >= 55 and vol_ratio >= 1.0
        breakout_down = support is not None and price < support and rsi <= 45 and vol_ratio >= 1.0

        near_threshold = max(atr * 0.35, 50)
        support_distance = analysis.get('support_distance')
        resistance_distance = analysis.get('resistance_distance')
        near_support = support_distance is not None and support_distance <= near_threshold
        near_resistance = resistance_distance is not None and resistance_distance <= near_threshold

        range_buy = analysis.get('structure') == 'range' and near_support and rsi <= 48
        range_sell = analysis.get('structure') == 'range' and near_resistance and rsi >= 52

        return {
            'breakout_up': bool(breakout_up),
            'breakout_down': bool(breakout_down),
            'range_buy': bool(range_buy),
            'range_sell': bool(range_sell)
        }

    def build_mtf_context(self, mtf_analyses: dict | None) -> dict | None:
        if not mtf_analyses:
            return None

        dad = mtf_analyses.get('dad')
        mother = mtf_analyses.get('mother')
        baby = mtf_analyses.get('baby')
        trigger = mtf_analyses.get('trigger')

        def tf_score(a: dict | None) -> int:
            if not a:
                return 0
            score = 0
            trend = a.get('trend')
            structure = a.get('structure')
            choch = a.get('change_of_character')
            if trend == 'UP':
                score += 1
            elif trend == 'DOWN':
                score -= 1
            if structure == 'uptrend':
                score += 2
            elif structure == 'downtrend':
                score -= 2
            if choch == 'bullish':
                score += 1
            elif choch == 'bearish':
                score -= 1
            return score

        higher_score = tf_score(dad) + tf_score(mother)
        if higher_score >= 2:
            higher_bias = 'BUY'
        elif higher_score <= -2:
            higher_bias = 'SELL'
        else:
            higher_bias = 'NEUTRAL'

        trigger_ctx = self.evaluate_snr_context(trigger) if trigger else {
            'breakout_up': False,
            'breakout_down': False,
            'range_buy': False,
            'range_sell': False
        }

        return {
            'dad': {
                'timeframe': dad.get('timeframe') if dad else None,
                'trend': dad.get('trend') if dad else None,
                'structure': dad.get('structure') if dad else None
            },
            'mother': {
                'timeframe': mother.get('timeframe') if mother else None,
                'trend': mother.get('trend') if mother else None,
                'structure': mother.get('structure') if mother else None
            },
            'baby': {
                'timeframe': baby.get('timeframe') if baby else None,
                'trend': baby.get('trend') if baby else None,
                'structure': baby.get('structure') if baby else None
            },
            'trigger': {
                'timeframe': trigger.get('timeframe') if trigger else None,
                'trend': trigger.get('trend') if trigger else None,
                'structure': trigger.get('structure') if trigger else None
            },
            'higher_bias': higher_bias,
            'breakout': {
                'up': trigger_ctx['breakout_up'],
                'down': trigger_ctx['breakout_down']
            },
            'range_setup': {
                'buy': trigger_ctx['range_buy'],
                'sell': trigger_ctx['range_sell']
            }
        }

    def apply_mtf_filters(self, decision: dict, mtf_context: dict | None) -> dict:
        if not mtf_context:
            return decision

        action = decision.get('action')
        if action not in ('BUY', 'SELL'):
            return decision

        confidence = int(decision.get('confidence', 0) or 0)
        if confidence >= HIGH_CONFIDENCE_BYPASS:
            decision['reasoning'] = f"{decision.get('reasoning', '')} | high-confidence bypass".strip(' |')
            return decision

        higher_bias = mtf_context.get('higher_bias', 'NEUTRAL')
        breakout = mtf_context.get('breakout', {})
        range_setup = mtf_context.get('range_setup', {})
        is_scalp = decision.get('execution_profile') == 'SCALP'

        if action == 'BUY' and range_setup.get('buy'):
            decision['confidence'] = min(95, int(decision.get('confidence', 0)) + 5)
            decision['reasoning'] = f"{decision.get('reasoning', '')} | range-support setup"
            return decision
        if action == 'SELL' and range_setup.get('sell'):
            decision['confidence'] = min(95, int(decision.get('confidence', 0)) + 5)
            decision['reasoning'] = f"{decision.get('reasoning', '')} | range-resistance setup"
            return decision

        # Scalp profile can take selective counter-bias trades; reduce confidence instead of hard-blocking.
        if is_scalp:
            if (action == 'BUY' and higher_bias == 'SELL' and not breakout.get('up')) or \
               (action == 'SELL' and higher_bias == 'BUY' and not breakout.get('down')):
                decision['confidence'] = max(35, int(decision.get('confidence', 0)) - 10)
                decision['reasoning'] = f"{decision.get('reasoning', '')} | scalp counter-bias caution"
            return decision

        if action == 'BUY' and higher_bias == 'SELL' and not breakout.get('up'):
            return {
                'action': 'HOLD',
                'confidence': 35,
                'reasoning': 'MTF filter blocked BUY against Dad/Mother bearish bias without bullish breakout',
                'risk_assessment': 'high',
                'suggested_risk_reward': decision.get('suggested_risk_reward', 1.5),
                'suggested_stop_loss_pips': decision.get('suggested_stop_loss_pips', 300),
                'suggested_take_profit_pips': decision.get('suggested_take_profit_pips', 450)
            }
        if action == 'SELL' and higher_bias == 'BUY' and not breakout.get('down'):
            return {
                'action': 'HOLD',
                'confidence': 35,
                'reasoning': 'MTF filter blocked SELL against Dad/Mother bullish bias without bearish breakout',
                'risk_assessment': 'high',
                'suggested_risk_reward': decision.get('suggested_risk_reward', 1.5),
                'suggested_stop_loss_pips': decision.get('suggested_stop_loss_pips', 300),
                'suggested_take_profit_pips': decision.get('suggested_take_profit_pips', 450)
            }

        return decision

    def apply_signal_stability_filters(self, decision: dict, market_data: dict | None = None, mtf_context: dict | None = None) -> dict:
        action = decision.get('action')
        if action not in ('BUY', 'SELL'):
            return decision
        is_scalp = decision.get('execution_profile') == 'SCALP'
        confidence = int(decision.get('confidence', 0) or 0)

        if confidence >= HIGH_CONFIDENCE_BYPASS:
            decision['reasoning'] = f"{decision.get('reasoning', '')} | high-confidence bypass".strip(' |')
            return decision

        trend = (market_data or {}).get('trend', 'NEUTRAL')
        resolved_mtf = mtf_context or (market_data or {}).get('mtf_context') or {}
        higher_bias = resolved_mtf.get('higher_bias', 'NEUTRAL')

        trend_aligned = (action == 'BUY' and trend == 'UP') or (action == 'SELL' and trend == 'DOWN')
        bias_aligned = (action == 'BUY' and higher_bias == 'BUY') or (action == 'SELL' and higher_bias == 'SELL')
        fast_track = confidence >= FAST_TRACK_CONFIDENCE and trend_aligned and (bias_aligned or higher_bias == 'NEUTRAL')

        now = datetime.now()
        pending_action = trading_state.get('pending_action')
        pending_count = int(trading_state.get('pending_count', 0) or 0)

        if pending_action == action:
            pending_count += 1
        else:
            pending_action = action
            pending_count = 1

        trading_state['pending_action'] = pending_action
        trading_state['pending_count'] = pending_count
        trading_state['last_signal_time'] = now.isoformat()

        required_confirmations = 1 if is_scalp or fast_track else SIGNAL_CONFIRMATION_REQUIRED
        if pending_count < required_confirmations:
            return {
                'action': 'HOLD',
                'confidence': 30,
                'reasoning': f'Waiting confirmation {pending_count}/{required_confirmations} for {action}',
                'risk_assessment': 'high',
                'suggested_risk_reward': decision.get('suggested_risk_reward', 1.5),
                'suggested_stop_loss_pips': decision.get('suggested_stop_loss_pips', 300),
                'suggested_take_profit_pips': decision.get('suggested_take_profit_pips', 450)
            }

        last_action = trading_state.get('last_executed_action')
        last_conf = int(trading_state.get('last_executed_confidence', 0) or 0)
        last_trade_time = trading_state.get('last_trade_time')

        if last_action and last_action != action:
            if last_trade_time:
                try:
                    elapsed = (now - datetime.fromisoformat(last_trade_time)).total_seconds()
                except Exception:
                    elapsed = OPPOSITE_SIGNAL_COOLDOWN_SEC + 1
                if elapsed < OPPOSITE_SIGNAL_COOLDOWN_SEC:
                    if confidence >= FAST_TRACK_FLIP_CONFIDENCE and trend_aligned and bias_aligned:
                        decision['reasoning'] = f"{decision.get('reasoning', '')} | cooldown override: strong aligned flip".strip(' |')
                    else:
                        return {
                            'action': 'HOLD',
                            'confidence': 30,
                            'reasoning': f'Opposite signal cooldown active ({int(elapsed)}s/{OPPOSITE_SIGNAL_COOLDOWN_SEC}s)',
                            'risk_assessment': 'high',
                            'suggested_risk_reward': decision.get('suggested_risk_reward', 1.5),
                            'suggested_stop_loss_pips': decision.get('suggested_stop_loss_pips', 300),
                            'suggested_take_profit_pips': decision.get('suggested_take_profit_pips', 450)
                        }

            required_conf = last_conf + FLIP_MIN_CONFIDENCE_DELTA
            if confidence < required_conf:
                if not (confidence >= FAST_TRACK_FLIP_CONFIDENCE and trend_aligned and bias_aligned):
                    return {
                        'action': 'HOLD',
                        'confidence': confidence,
                        'reasoning': f'Flip blocked: confidence {decision.get("confidence", 0)} < required {required_conf}',
                        'risk_assessment': 'high',
                        'suggested_risk_reward': decision.get('suggested_risk_reward', 1.5),
                        'suggested_stop_loss_pips': decision.get('suggested_stop_loss_pips', 300),
                        'suggested_take_profit_pips': decision.get('suggested_take_profit_pips', 450)
                    }
                decision['reasoning'] = f"{decision.get('reasoning', '')} | flip confidence override".strip(' |')

        return decision

    def calculate_entry_plan(self, decision: dict, market_data: dict, stop_loss: float, take_profit: float) -> dict:
        current_price = market_data.get('current_price')
        atr = float(market_data.get('indicators', {}).get('ATR', 0) or 0)
        structure = market_data.get('structure', 'neutral')
        current_support = market_data.get('current_support')
        current_resistance = market_data.get('current_resistance')
        action = decision.get('action')
        is_xau = bool(market_data.get('is_xau', False))
        is_scalp_profile = decision.get('execution_profile') == 'SCALP'
        symbol = market_data.get('symbol', '')
        pip_size = self.risk_manager.get_pip_size(symbol)

        if action not in ('BUY', 'SELL') or current_price is None:
            return {
                'entry_price': current_price,
                'entry_mode': 'MARKET',
                'entry_status': 'HOLD',
                'entry_reason': 'No actionable entry plan'
            }

        if is_scalp_profile:
            # SCALP can use pullback LIMIT entries, but keep them very close to market.
            base_pullback = atr * (0.06 if is_xau else 0.10)
            min_pullback = SCALP_MIN_PULLBACK_PIPS * pip_size
            max_pullback = SCALP_MAX_PULLBACK_PIPS * pip_size
            pullback = max(min_pullback, min(max_pullback, base_pullback))

            support = market_data.get('current_support')
            resistance = market_data.get('current_resistance')
            decimals = 2 if is_xau else 5

            if action == 'BUY':
                entry_price = current_price - pullback
                if support is not None:
                    entry_price = max(entry_price, support + (pullback * 0.35))
            else:
                entry_price = current_price + pullback
                if resistance is not None:
                    entry_price = min(entry_price, resistance - (pullback * 0.35))

            return {
                'entry_price': round(entry_price, decimals),
                'entry_mode': 'LIMIT',
                'entry_status': 'PLACE_LIMIT',
                'entry_reason': f'SCALP bounded pullback limit ({round(pullback / pip_size, 1)} pips)'
            }

        entry_buffer = max(atr * 0.12, 2 if is_xau else current_price * 0.00008)
        pullback_buffer = max(atr * 0.2, 3.5 if is_xau else current_price * 0.00012)
        market_distance = abs(current_price - take_profit) if take_profit else abs(current_price - stop_loss)
        strong_breakout = bool(market_data.get('change_of_character') in ('bullish', 'bearish')) or bool(market_data.get('pattern_confirmed'))
        high_momentum = bool(market_data.get('trend') == 'UP' and action == 'BUY' or market_data.get('trend') == 'DOWN' and action == 'SELL')
        tight_entry = market_distance <= (atr * 0.25 if atr > 0 else (3 if is_xau else current_price * 0.0001))
        mtf_context = market_data.get('mtf_context') or {}
        breakout_bias = mtf_context.get('breakout', {})
        higher_bias = mtf_context.get('higher_bias', 'NEUTRAL')

        fakeout = False
        if structure == 'range' and current_support is not None and current_resistance is not None:
            mid_range = (current_support + current_resistance) / 2
            above_mid = current_price > mid_range
            below_mid = current_price < mid_range
            if action == 'BUY':
                fakeout = (
                    (breakout_bias.get('down') and not strong_breakout) or
                    (current_price > current_resistance - entry_buffer and not strong_breakout and not high_momentum) or
                    (higher_bias == 'SELL' and above_mid and not tight_entry)
                )
            else:
                fakeout = (
                    (breakout_bias.get('up') and not strong_breakout) or
                    (current_price < current_support + entry_buffer and not strong_breakout and not high_momentum) or
                    (higher_bias == 'BUY' and below_mid and not tight_entry)
                )

        if fakeout:
            return {
                'entry_price': round(current_price, 2 if is_xau else 5),
                'entry_mode': 'MARKET',
                'entry_status': 'CANCEL_PENDING',
                'entry_reason': 'Fakeout or invalidation detected from AI analysis'
            }

        # Range trades should aim for the edge of the range, not the current price.
        if structure == 'range':
            if action == 'BUY' and current_support is not None:
                entry_price = current_support + entry_buffer
                if tight_entry and current_price <= entry_price + entry_buffer:
                    return {
                        'entry_price': round(current_price, 2 if is_xau else 5),
                        'entry_mode': 'MARKET',
                        'entry_status': 'ENTER_NOW',
                        'entry_reason': 'Range buy already inside entry zone'
                    }
                return {
                    'entry_price': round(entry_price, 2 if is_xau else 5),
                    'entry_mode': 'LIMIT',
                    'entry_status': 'PLACE_LIMIT',
                    'entry_reason': 'Range buy near support'
                }
            if action == 'SELL' and current_resistance is not None:
                entry_price = current_resistance - entry_buffer
                if tight_entry and current_price >= entry_price - entry_buffer:
                    return {
                        'entry_price': round(current_price, 2 if is_xau else 5),
                        'entry_mode': 'MARKET',
                        'entry_status': 'ENTER_NOW',
                        'entry_reason': 'Range sell already inside entry zone'
                    }
                return {
                    'entry_price': round(entry_price, 2 if is_xau else 5),
                    'entry_mode': 'LIMIT',
                    'entry_status': 'PLACE_LIMIT',
                    'entry_reason': 'Range sell near resistance'
                }

        # Trend trades use a pullback entry rather than immediate market entry.
        if structure == 'uptrend' and action == 'BUY':
            entry_price = current_price - pullback_buffer
            if current_support is not None:
                entry_price = max(entry_price, current_support + entry_buffer)
            if strong_breakout or high_momentum or current_price <= entry_price + entry_buffer:
                return {
                    'entry_price': round(current_price, 2 if is_xau else 5),
                    'entry_mode': 'MARKET',
                    'entry_status': 'ENTER_NOW',
                    'entry_reason': 'Uptrend momentum favors immediate entry'
                }
            return {
                'entry_price': round(entry_price, 2 if is_xau else 5),
                'entry_mode': 'LIMIT',
                'entry_status': 'PLACE_LIMIT',
                'entry_reason': 'Uptrend pullback entry'
            }

        if structure == 'downtrend' and action == 'SELL':
            entry_price = current_price + pullback_buffer
            if current_resistance is not None:
                entry_price = min(entry_price, current_resistance - entry_buffer)
            if strong_breakout or high_momentum or current_price >= entry_price - entry_buffer:
                return {
                    'entry_price': round(current_price, 2 if is_xau else 5),
                    'entry_mode': 'MARKET',
                    'entry_status': 'ENTER_NOW',
                    'entry_reason': 'Downtrend momentum favors immediate entry'
                }
            return {
                'entry_price': round(entry_price, 2 if is_xau else 5),
                'entry_mode': 'LIMIT',
                'entry_status': 'PLACE_LIMIT',
                'entry_reason': 'Downtrend pullback entry'
            }

        # For everything else, keep the entry close to market but still avoid chasing.
        if action == 'BUY':
            entry_price = current_price - min(pullback_buffer, stop_loss and abs(current_price - stop_loss) * 0.25 or pullback_buffer)
        else:
            entry_price = current_price + min(pullback_buffer, stop_loss and abs(current_price - stop_loss) * 0.25 or pullback_buffer)

        if tight_entry or strong_breakout:
            return {
                'entry_price': round(current_price, 2 if is_xau else 5),
                'entry_mode': 'MARKET',
                'entry_status': 'ENTER_NOW',
                'entry_reason': 'Market condition favors immediate entry'
            }

        return {
            'entry_price': round(entry_price, 2 if is_xau else 5),
            'entry_mode': 'LIMIT',
            'entry_status': 'PLACE_LIMIT',
            'entry_reason': 'Default pullback entry'
        }

    # ------------------------------------------------------------------ #
    #  BUG FIX: Original conditions were mutually exclusive (RSI<30 AND   #
    #  price>SMA20 almost never both true). Now using independent checks. #
    # ------------------------------------------------------------------ #
    def default_trading_signal(self, analysis: dict) -> dict:
        """
        Rule-based fallback used when AI is unavailable.
        Uses a scoring approach so individual signals can still fire.
        """
        rsi = analysis['indicators']['RSI']
        macd = analysis['indicators']['MACD']
        macd_signal = analysis['indicators']['MACD_signal']
        price = analysis['current_price']
        sma_10 = analysis['indicators']['SMA_10']
        sma_20 = analysis['indicators']['SMA_20']
        bb_upper = analysis['indicators']['BB_upper']
        bb_lower = analysis['indicators']['BB_lower']

        buy_score = 0
        sell_score = 0

        # RSI signals
        if rsi < 30:
            buy_score += 2   # Oversold
        elif rsi < 45:
            buy_score += 1
        if rsi > 70:
            sell_score += 2  # Overbought
        elif rsi > 55:
            sell_score += 1

        # MACD crossover
        if macd > macd_signal:
            buy_score += 1
        else:
            sell_score += 1

        # Price vs moving averages
        if price > sma_10 > sma_20:
            buy_score += 2   # Bullish alignment
        elif price < sma_10 < sma_20:
            sell_score += 2  # Bearish alignment

        # Bollinger Band touches
        if price <= bb_lower:
            buy_score += 1
        if price >= bb_upper:
            sell_score += 1

        # Short-term momentum
        if analysis.get('trend') == "UP":
            buy_score += 1
        else:
            sell_score += 1

        volume_ratio = analysis['indicators'].get('volume_ratio', 1)
        logger.info(f"Default signal scores - BUY: {buy_score} | SELL: {sell_score} | volume_ratio: {volume_ratio}")

        if volume_ratio > 1.5 and price > sma_20 and buy_score > sell_score:
            buy_score += 1
        if volume_ratio > 1.5 and price < sma_20 and sell_score > buy_score:
            sell_score += 1

        pattern = analysis.get('pattern', 'none')
        confirmed = analysis.get('pattern_confirmed', False)
        pattern_reason = analysis.get('pattern_reason', '')
        pattern_weight = analysis.get('pattern_weight', 0)
        is_buy_pattern = 'buy' in pattern.lower() or 'white' in pattern.lower() or 'morning' in pattern.lower()

        if pattern_weight:
            if pattern_weight > 0:
                bonus = min(2, int(round(pattern_weight)))
                if is_buy_pattern:
                    buy_score += bonus
                else:
                    sell_score += bonus
            else:
                penalty = min(2, int(round(abs(pattern_weight))))
                if is_buy_pattern:
                    sell_score += penalty
                else:
                    buy_score += penalty
            logger.info(f"Pattern weighting applied: {pattern} weight={pattern_weight} buy_score={buy_score} sell_score={sell_score}")

        if pattern != 'none':
            if confirmed:
                is_buy = 'buy' in pattern.lower() or 'white' in pattern.lower() or 'morning' in pattern.lower()
                is_short_target = 'star' in pattern.lower() or 'doji' in pattern.lower()
                tp_pips = 300 if is_short_target else 450
                risk_reward = 1.35 if is_short_target else 1.5
                result = {"confidence": 75,
                          "reasoning": f"Confirmed pattern: {pattern} ({pattern_reason})",
                          "risk_assessment": "medium",
                          "suggested_risk_reward": risk_reward,
                          "suggested_stop_loss_pips": 300,
                          "suggested_take_profit_pips": tp_pips}
                result["action"] = "BUY" if is_buy else "SELL"
                return result
            else:
                if is_buy_pattern:
                    buy_score += 2
                else:
                    sell_score += 2

        if buy_score >= 4 and buy_score > sell_score:
            confidence = min(40 + (buy_score * 5), 80)
            return {"action": "BUY", "confidence": confidence,
                    "reasoning": f"Rule-based BUY score {buy_score} {('('+pattern+')' if pattern!='none' else '')}",
                    "risk_assessment": "medium", "suggested_risk_reward": 1.5,
                    "suggested_stop_loss_pips": 300,
                    "suggested_take_profit_pips": 450}

        elif sell_score >= 4 and sell_score > buy_score:
            confidence = min(40 + (sell_score * 5), 80)
            return {"action": "SELL", "confidence": confidence,
                    "reasoning": f"Rule-based SELL score {sell_score} {('('+pattern+')' if pattern!='none' else '')}",
                    "risk_assessment": "medium", "suggested_risk_reward": 1.5,
                    "suggested_stop_loss_pips": 300,
                    "suggested_take_profit_pips": 450}

        return {"action": "HOLD", "confidence": 30,
                "reasoning": f"No clear signal from rules {('('+pattern+')' if pattern!='none' else '')}",
                "risk_assessment": "high", "suggested_risk_reward": 1.5,
                "suggested_stop_loss_pips": 300,
                "suggested_take_profit_pips": 450}

    def execute_trade_decision(self, decision: dict, market_data: dict, equity: float) -> dict:
        forced = False
        is_scalp_profile = decision.get('execution_profile') == 'SCALP'
        high_confidence_bypass = (
            decision.get('action') in ('BUY', 'SELL') and
            int(decision.get('confidence', 0) or 0) >= HIGH_CONFIDENCE_BYPASS
        )

        reset_daily_state_if_needed(equity)
        update_daily_equity_pnl(equity)
        cap_reason = evaluate_daily_cap_status()
        if cap_reason and not FORCE_TRADES:
            return {
                "action": "HOLD",
                "reason": cap_reason
            }

        # Respect daily limit unless forcing trades
        if trading_state['daily_trades'] >= MAX_DAILY_TRADES and not FORCE_TRADES:
            return {"action": "HOLD", "reason": "Daily trade limit reached"}

        # If AI/rule returned HOLD, optionally force an actionable side based on trend
        if decision['action'] == "HOLD":
            if FORCE_TRADES:
                forced = True
                chosen = market_data.get('trend', 'DOWN')
                decision['action'] = 'BUY' if chosen == 'UP' else 'SELL'
                decision['reasoning'] = f"FORCED by server (trend={chosen})"
            else:
                return {"action": "HOLD", "reason": decision.get('reasoning', 'No signal')}

        # Boost fallback confidence when patterns are confirmed
        if market_data.get('pattern_confirmed') and decision['action'] in ('BUY', 'SELL') and not high_confidence_bypass:
            if decision['confidence'] < 70:
                decision['confidence'] = min(85, decision['confidence'] + 15)
                suffix = "confirmed pattern boost"
                decision['reasoning'] = f"{decision.get('reasoning','').strip()} | {suffix}".strip(' |')

        # Bypass confidence threshold when forcing trades
        if decision['confidence'] < MIN_CONFIDENCE and not FORCE_TRADES and not high_confidence_bypass:
            return {"action": "HOLD", "reason": f"Confidence {decision['confidence']}% below threshold {MIN_CONFIDENCE}%"}

        current_price = market_data['current_price']
        atr = market_data['indicators']['ATR']
        symbol = market_data.get('symbol', '')
        is_xau = 'XAU' in symbol.upper() or 'GOLD' in symbol.upper()
        trade_style = market_data.get('trade_style', 'unknown')
        structure = market_data.get('structure', 'neutral')

        logger.info(f"XAU trade detection: symbol={symbol} is_xau={is_xau}")

        suggested_sl_pips = decision.get('suggested_stop_loss_pips')
        suggested_tp_pips = decision.get('suggested_take_profit_pips')
        pip_size = self.risk_manager.get_pip_size(symbol)
        bid = market_data.get('bid')
        ask = market_data.get('ask')
        spread = market_data.get('spread')
        if not isinstance(spread, (int, float)):
            if isinstance(bid, (int, float)) and isinstance(ask, (int, float)):
                spread = abs(float(ask) - float(bid))
            else:
                spread = 0.0

        if is_scalp_profile and is_xau:
            try:
                suggested_sl_pips = float(suggested_sl_pips)
            except Exception:
                suggested_sl_pips = XAU_FIXED_STOP_PIPS
            try:
                suggested_tp_pips = float(suggested_tp_pips)
            except Exception:
                suggested_tp_pips = XAU_FIXED_TP_PIPS

            suggested_sl_pips = max(SCALP_MIN_SL_PIPS, min(SCALP_MAX_SL_PIPS, suggested_sl_pips))
            suggested_tp_pips = max(SCALP_MIN_TP_PIPS, min(SCALP_MAX_TP_PIPS, suggested_tp_pips))

            decision['suggested_stop_loss_pips'] = suggested_sl_pips
            decision['suggested_take_profit_pips'] = suggested_tp_pips
            logger.info(
                f"SCALP profile clamps applied: SL pips={suggested_sl_pips} TP pips={suggested_tp_pips}"
            )

        # Clamp unreasonable XAU pip suggestions so bad AI output doesn't create extreme stops.
        if is_xau:
            if isinstance(suggested_sl_pips, (int, float)):
                if suggested_sl_pips < 10 or suggested_sl_pips > 100:
                    logger.warning(f"Clamping XAU suggested stop loss pips from {suggested_sl_pips} to 30")
                    suggested_sl_pips = 30

            tp_cap = 150
            if is_scalp_profile or trade_style == 'scalping':
                tp_cap = min(tp_cap, SCALP_MAX_TP_PIPS)
            elif structure == 'range':
                tp_cap = min(tp_cap, XAU_RANGE_MAX_TP_PIPS)
            elif trade_style == 'daytrade':
                tp_cap = min(tp_cap, XAU_DAYTRADE_MAX_TP_PIPS)
            elif trade_style == 'swing':
                tp_cap = min(tp_cap, XAU_SWING_MAX_TP_PIPS)

            if isinstance(suggested_tp_pips, (int, float)):
                if suggested_tp_pips < 20:
                    logger.warning(f"Clamping XAU suggested take profit pips from {suggested_tp_pips} to 20")
                    suggested_tp_pips = 20
                elif suggested_tp_pips > tp_cap:
                    logger.warning(
                        f"Clamping XAU suggested take profit pips from {suggested_tp_pips} to {tp_cap} "
                        f"(style={trade_style}, structure={structure})"
                    )
                    suggested_tp_pips = tp_cap

        if suggested_sl_pips and isinstance(suggested_sl_pips, (int, float)):
            stop_loss_distance = suggested_sl_pips * pip_size
            stop_loss = current_price - stop_loss_distance if decision['action'] == 'BUY' else current_price + stop_loss_distance
        else:
            stop_loss = self.risk_manager.calculate_stop_loss(current_price, atr, decision['action'], is_xau)

        if is_xau and market_data.get('pattern_confirmed', False):
            stop_loss = self.risk_manager.adjust_stop_loss_for_breakeven(
                current_price, stop_loss, decision['action'], current_price, is_xau
            )

        position_size = self.risk_manager.calculate_position_size(
            equity,
            current_price,
            stop_loss,
            market_data.get('symbol'),
            RISK_PER_TRADE,
            confirmed=market_data.get('pattern_confirmed', False),
            confidence=decision.get('confidence', 0)
        )
        # Do not allow zero-volume trades if stop loss distance is extremely large.
        if position_size <= 0:
            logger.warning(f"Position size calculated as {position_size}; using minimum lot 0.01")
            position_size = 0.01

        if suggested_tp_pips and isinstance(suggested_tp_pips, (int, float)):
            tp_distance = suggested_tp_pips * pip_size
            take_profit = current_price + tp_distance if decision['action'] == 'BUY' else current_price - tp_distance
        else:
            pattern = market_data.get('pattern', 'none').lower()
            confirmed = market_data.get('pattern_confirmed', False)
            use_risk_reward = decision.get('suggested_risk_reward', XAU_DEFAULT_RISK_REWARD)
            current_support = market_data.get('current_support')
            current_resistance = market_data.get('current_resistance')

            if is_xau and confirmed:
                if 'star' in pattern or 'doji' in pattern:
                    use_risk_reward = 1.35
                elif 'engulfing' in pattern or 'white soldiers' in pattern or 'black crows' in pattern:
                    use_risk_reward = 1.5
                else:
                    use_risk_reward = 1.4

            if structure == 'uptrend' and decision['action'] == 'BUY':
                use_risk_reward = max(use_risk_reward, 1.6)
            if structure == 'downtrend' and decision['action'] == 'SELL':
                use_risk_reward = max(use_risk_reward, 1.6)

            if trade_style == 'scalping':
                use_risk_reward = min(use_risk_reward, 1.3)

            if is_xau and current_resistance is not None and decision['action'] == 'BUY':
                if current_resistance > current_price + abs(current_price - stop_loss) * 1.5:
                    use_risk_reward = max(use_risk_reward, 1.7)
            if is_xau and current_support is not None and decision['action'] == 'SELL':
                if current_support < current_price - abs(current_price - stop_loss) * 1.5:
                    use_risk_reward = max(use_risk_reward, 1.7)

            take_profit = self.risk_manager.calculate_take_profit(
                current_price,
                stop_loss,
                decision['action'],
                use_risk_reward,
                is_xau
            )

        # Final AI + logic layer: keep AI intent, but reject impractical SL/TP geometry.
        if is_xau and decision['action'] in ('BUY', 'SELL'):
            action = decision['action']
            structure = market_data.get('structure', 'neutral')
            trade_style = market_data.get('trade_style', 'unknown')
            current_support = market_data.get('current_support')
            current_resistance = market_data.get('current_resistance')
            stop_distance = abs(current_price - stop_loss)
            tp_distance = abs(take_profit - current_price)

            spread_floor_stop = float(spread) * XAU_MIN_STOP_SPREAD_MULTIPLIER
            spread_floor_tp = float(spread) * XAU_MIN_TP_SPREAD_MULTIPLIER
            atr_floor_stop = max(float(atr) * (0.22 if is_scalp_profile else 0.35), 0.0)
            style_floor_stop_pips = XAU_MIN_SCALP_LOGIC_STOP_PIPS if (is_scalp_profile or trade_style == 'scalping') else XAU_MIN_LOGIC_STOP_PIPS
            min_stop_distance = max(style_floor_stop_pips * pip_size, spread_floor_stop, atr_floor_stop)

            if stop_distance < min_stop_distance:
                logger.info(
                    f"Widening XAU stop distance from {stop_distance / pip_size:.1f} to "
                    f"{min_stop_distance / pip_size:.1f} pips (spread/ATR/style floor)"
                )
                stop_distance = min_stop_distance

            # Place stop beyond nearby S/R with a small buffer when possible.
            sr_buffer = max(4 * pip_size, float(atr) * 0.08)
            if action == 'BUY' and isinstance(current_support, (int, float)) and current_support < current_price:
                support_stop_distance = current_price - (float(current_support) - sr_buffer)
                if support_stop_distance > stop_distance:
                    stop_distance = support_stop_distance
                    logger.info(f"BUY stop widened to sit below support by buffer: {stop_distance / pip_size:.1f} pips")
            if action == 'SELL' and isinstance(current_resistance, (int, float)) and current_resistance > current_price:
                resistance_stop_distance = (float(current_resistance) + sr_buffer) - current_price
                if resistance_stop_distance > stop_distance:
                    stop_distance = resistance_stop_distance
                    logger.info(f"SELL stop widened to sit above resistance by buffer: {stop_distance / pip_size:.1f} pips")

            # Hard cap stop distance by trade style so SL cannot become unreasonably wide.
            max_stop_pips = RANGE_MAX_STOP_PIPS
            if is_scalp_profile or trade_style == 'scalping':
                max_stop_pips = SCALP_MAX_SL_PIPS
            elif structure == 'range':
                max_stop_pips = XAU_RANGE_MAX_STOP_PIPS
            elif trade_style == 'daytrade':
                max_stop_pips = XAU_DAYTRADE_MAX_STOP_PIPS
            elif trade_style == 'swing':
                max_stop_pips = XAU_SWING_MAX_STOP_PIPS

            max_stop_distance = max_stop_pips * pip_size
            if stop_distance > max_stop_distance:
                logger.warning(
                    f"Capping XAU stop distance from {stop_distance / pip_size:.1f} to "
                    f"{max_stop_pips:.1f} pips (style={trade_style}, structure={structure})"
                )
                stop_distance = max_stop_distance

            min_rr = XAU_DEFAULT_MIN_RR
            max_rr = XAU_DEFAULT_MAX_RR
            if structure == 'range':
                min_rr = 1.1
                max_rr = 1.8
            if is_scalp_profile or trade_style == 'scalping':
                min_rr = 1.05
                max_rr = 1.5
            elif structure in ('uptrend', 'downtrend') and market_data.get('pattern_confirmed'):
                min_rr = 1.3
                max_rr = 2.4

            min_tp_distance = max(
                XAU_MIN_LOGIC_TP_PIPS * pip_size,
                spread_floor_tp,
                stop_distance * min_rr
            )
            max_tp_distance = stop_distance * max_rr

            if tp_distance < min_tp_distance:
                logger.info(
                    f"Raising XAU TP distance from {tp_distance / pip_size:.1f} to "
                    f"{min_tp_distance / pip_size:.1f} pips (min RR / spread floor)"
                )
                tp_distance = min_tp_distance
            elif tp_distance > max_tp_distance:
                logger.info(
                    f"Reducing XAU TP distance from {tp_distance / pip_size:.1f} to "
                    f"{max_tp_distance / pip_size:.1f} pips (max RR cap)"
                )
                tp_distance = max_tp_distance

            # In ranges, prefer taking profit slightly before opposite boundary.
            if structure == 'range' and not is_scalp_profile:
                edge_buffer = max(5 * pip_size, float(atr) * 0.10)
                if action == 'BUY' and isinstance(current_resistance, (int, float)) and current_resistance > current_price:
                    range_tp_distance = (float(current_resistance) - edge_buffer) - current_price
                    if range_tp_distance > 0:
                        tp_distance = min(tp_distance, range_tp_distance)
                if action == 'SELL' and isinstance(current_support, (int, float)) and current_support < current_price:
                    range_tp_distance = current_price - (float(current_support) + edge_buffer)
                    if range_tp_distance > 0:
                        tp_distance = min(tp_distance, range_tp_distance)

            # Re-apply a floor in case range cap reduced TP too aggressively.
            floor_after_range = max(spread_floor_tp, stop_distance * min_rr)
            if tp_distance < floor_after_range:
                tp_distance = floor_after_range

            if action == 'BUY':
                stop_loss = current_price - stop_distance
                take_profit = current_price + tp_distance
            else:
                stop_loss = current_price + stop_distance
                take_profit = current_price - tp_distance

        # Range-aware exits: anchor SL/TP to support/resistance when structure is ranging.
        if market_data.get('structure') == 'range' and not is_scalp_profile:
            current_support = market_data.get('current_support')
            current_resistance = market_data.get('current_resistance')
            range_buffer = max(atr * 0.25, 4 if is_xau else current_price * 0.0002)
            min_stop_distance = max(atr * 0.15, 3 if is_xau else current_price * 0.0001)
            min_tp_distance = max(min_stop_distance * 1.1, 4.5 if is_xau else current_price * 0.00012)
            max_stop_distance = RANGE_MAX_STOP_PIPS * pip_size if is_xau else current_price * 0.001
            max_tp_distance = RANGE_MAX_TP_PIPS * pip_size if is_xau else current_price * 0.0015

            if decision['action'] == 'BUY' and current_support is not None and current_resistance is not None:
                proposed_sl = current_support - range_buffer
                proposed_tp = current_resistance - range_buffer
                if proposed_sl < current_price - min_stop_distance:
                    stop_loss = max(proposed_sl, current_price - min(max_stop_distance, abs(current_price - stop_loss)))
                if proposed_tp > current_price + min_tp_distance:
                    take_profit = min(proposed_tp, current_price + max_tp_distance)

            if decision['action'] == 'SELL' and current_support is not None and current_resistance is not None:
                proposed_sl = current_resistance + range_buffer
                proposed_tp = current_support + range_buffer
                if proposed_sl > current_price + min_stop_distance:
                    stop_loss = min(proposed_sl, current_price + min(max_stop_distance, abs(current_price - stop_loss)))
                if proposed_tp < current_price - min_tp_distance:
                    take_profit = max(proposed_tp, current_price - max_tp_distance)

            logger.info(
                f"Range exits applied: action={decision['action']} support={current_support} "
                f"resistance={current_resistance} SL={stop_loss} TP={take_profit}"
            )

        if is_xau:
            final_tp_cap = 150
            if is_scalp_profile or trade_style == 'scalping':
                final_tp_cap = min(final_tp_cap, SCALP_MAX_TP_PIPS)
            elif structure == 'range':
                final_tp_cap = min(final_tp_cap, XAU_RANGE_MAX_TP_PIPS)
            elif trade_style == 'daytrade':
                final_tp_cap = min(final_tp_cap, XAU_DAYTRADE_MAX_TP_PIPS)
            elif trade_style == 'swing':
                final_tp_cap = min(final_tp_cap, XAU_SWING_MAX_TP_PIPS)

            tp_dist_pips = abs(take_profit - current_price) / pip_size if pip_size > 0 else 0
            if tp_dist_pips > final_tp_cap:
                logger.warning(
                    f"Final XAU TP distance cap: {tp_dist_pips:.1f} -> {final_tp_cap} pips "
                    f"(style={trade_style}, structure={structure})"
                )
                tp_distance = final_tp_cap * pip_size
                take_profit = current_price + tp_distance if decision['action'] == 'BUY' else current_price - tp_distance

        decimals = 2 if is_xau else 5
        if FORCE_TRADES and MAX_FORCE_VOLUME and position_size > MAX_FORCE_VOLUME:
            logger.info(f"Capping forced position size {position_size} -> {MAX_FORCE_VOLUME}")
            position_size = MAX_FORCE_VOLUME

        trade_order = {
            "action": decision['action'],
            "symbol": market_data['symbol'],
            "volume": position_size,
            "price": round(current_price, decimals),
            "stop_loss": round(stop_loss, decimals),
            "take_profit": round(take_profit, decimals),
            "confidence": decision['confidence'],
            "reasoning": decision.get('reasoning', ''),
            "forced": forced,
            "suggested_stop_loss_pips": suggested_sl_pips,
            "suggested_take_profit_pips": suggested_tp_pips,
            "pattern": market_data.get('pattern'),
            "pattern_confirmed": market_data.get('pattern_confirmed'),
            "pattern_reason": market_data.get('pattern_reason'),
            "pattern_weight": market_data.get('pattern_weight', 0),
            "trade_style": market_data.get('trade_style'),
            "structure": market_data.get('structure'),
            "change_of_character": market_data.get('change_of_character'),
            "current_support": market_data.get('current_support'),
            "current_resistance": market_data.get('current_resistance'),
            "support_distance": market_data.get('support_distance'),
            "resistance_distance": market_data.get('resistance_distance'),
            "timestamp": datetime.now().isoformat()
        }

        entry_plan = self.calculate_entry_plan(decision, market_data, stop_loss, take_profit)

        # Final safety: block absurd XAU pending entries even if upstream logic suggests them.
        if is_xau and entry_plan.get('entry_mode') == 'LIMIT':
            planned_entry = entry_plan.get('entry_price')
            if isinstance(planned_entry, (int, float)):
                max_gap = XAU_MAX_LIMIT_ENTRY_GAP_PIPS * pip_size
                gap = abs(float(planned_entry) - current_price)
                if gap > max_gap:
                    logger.warning(
                        f"XAU LIMIT entry too far from market ({gap / pip_size:.1f} pips) - forcing MARKET entry"
                    )
                    entry_plan['entry_price'] = round(current_price, 2)
                    entry_plan['entry_mode'] = 'MARKET'
                    entry_plan['entry_status'] = 'ENTER_NOW'
                    entry_plan['entry_reason'] = (
                        f"Limit gap capped at {XAU_MAX_LIMIT_ENTRY_GAP_PIPS} pips; switched to market"
                    )

        trade_order['entry_price'] = entry_plan['entry_price']
        trade_order['entry_mode'] = entry_plan['entry_mode']
        trade_order['entry_status'] = entry_plan.get('entry_status', 'PLACE_LIMIT')
        trade_order['entry_reason'] = entry_plan['entry_reason']

        # Final risk enforcement: size with final entry and final stop, then hard-cap at max 0.5% risk.
        risk_entry_price = entry_plan.get('entry_price')
        if not isinstance(risk_entry_price, (int, float)):
            risk_entry_price = current_price
        risk_entry_price = float(risk_entry_price)

        price_risk = abs(risk_entry_price - stop_loss)
        contract_size = self.risk_manager.get_contract_size(symbol)
        max_risk_amount = float(equity) * float(RISK_PER_TRADE)

        if price_risk <= 0 or contract_size <= 0:
            return {
                "action": "HOLD",
                "reason": "Invalid risk geometry (entry/stop)"
            }

        max_volume_by_risk = max_risk_amount / (price_risk * contract_size)

        base_position_size = self.risk_manager.calculate_position_size(
            equity,
            risk_entry_price,
            stop_loss,
            market_data.get('symbol'),
            RISK_PER_TRADE,
            confirmed=market_data.get('pattern_confirmed', False),
            confidence=decision.get('confidence', 0)
        )
        position_size = min(base_position_size, max_volume_by_risk)

        # If minimum tradable lot would violate max risk, skip the trade.
        assumed_min_lot = 0.01
        min_lot_risk_amount = price_risk * contract_size * assumed_min_lot
        if position_size < assumed_min_lot:
            if min_lot_risk_amount > max_risk_amount:
                logger.warning(
                    f"Skipping trade: min lot risk {min_lot_risk_amount:.2f} exceeds cap {max_risk_amount:.2f} "
                    f"(entry={risk_entry_price}, stop={stop_loss})"
                )
                return {
                    "action": "HOLD",
                    "reason": "Stop too wide for 0.5% risk cap at minimum lot"
                }
            position_size = assumed_min_lot

        # Keep a sensible precision for MT5 volume handling.
        position_size = round(position_size, 2)
        max_volume_by_risk = round(max_volume_by_risk, 4)

        if FORCE_TRADES and MAX_FORCE_VOLUME and position_size > MAX_FORCE_VOLUME:
            logger.info(f"Capping forced position size {position_size} -> {MAX_FORCE_VOLUME}")
            position_size = MAX_FORCE_VOLUME

        trade_order['volume'] = position_size

        trading_state['daily_trades'] += 1
        trading_state['last_trade_order'] = trade_order
        trading_state['last_trade_time'] = datetime.now().isoformat()
        trading_state['last_executed_action'] = decision['action']
        trading_state['last_executed_confidence'] = int(decision.get('confidence', 0) or 0)
        trading_state['pending_action'] = None
        trading_state['pending_count'] = 0
        logger.info(f"TRADE ORDER: {decision['action']} {position_size} lots | "
                    f"{market_data['symbol']} @ {current_price} | "
                    f"SL: {stop_loss} | TP: {take_profit} | "
                    f"Confidence: {decision['confidence']}% | forced={forced}")
        logger.info(
            f"Risk check: cap=${max_risk_amount:.2f} risk_entry={risk_entry_price:.2f} "
            f"stop={stop_loss:.2f} max_lots={max_volume_by_risk:.4f} final_lots={position_size:.2f}"
        )

        return trade_order


trader = DeepSeekTrader()


@app.route('/api/health', methods=['GET'])
def health_check():
    ai_status = "unavailable"
    if client:
        try:
            client.chat.completions.create(
                model=DEEPSEEK_MODEL,
                messages=[{"role": "user", "content": "Reply OK"}],
                max_tokens=5,
            )
            ai_status = "connected"
        except Exception as e:
            ai_status = f"error: {str(e)}"

    return jsonify({
        "status": "online",
        "timestamp": datetime.now().isoformat(),
        "ai_model": DEEPSEEK_MODEL,
        "ai_status": ai_status,
        "force_trades": FORCE_TRADES,
        "max_force_volume": MAX_FORCE_VOLUME,
        "daily_trades": trading_state['daily_trades'],
        "max_daily_trades": MAX_DAILY_TRADES,
        "min_confidence": MIN_CONFIDENCE,
        "max_daily_loss": MAX_DAILY_LOSS,
        "max_daily_profit": MAX_DAILY_PROFIT,
        "day_start_equity": trading_state.get('day_start_equity'),
        "daily_equity_pnl": trading_state.get('daily_equity_pnl', 0.0),
        "daily_realized_pnl": trading_state.get('daily_realized_pnl', 0.0),
        "daily_cap_blocked": trading_state.get('daily_cap_blocked', False),
        "daily_cap_reason": trading_state.get('daily_cap_reason')
    })


@app.route('/api/analyze', methods=['POST'])
def analyze_market():
    try:
        data = request.json
        symbol = data.get('symbol', 'XAUUSD')
        timeframe = data.get('timeframe', 'H1')
        prices = data.get('prices', [])
        volumes = data.get('volumes', None)
        equity = data.get('equity', 100000)

        trading_state['equity'] = equity
        reset_daily_state_if_needed(equity)
        update_daily_equity_pnl(equity)
        evaluate_daily_cap_status()

        # DIAGNOSTIC: Check what prices we're receiving
        if prices:
            logger.info(f"Raw prices received: {len(prices)} bars")
            logger.info(f"First bar (should be oldest): {prices[0]}")
            logger.info(f"Last bar (should be newest): {prices[-1]}")
            last_bar = prices[-1]
            if isinstance(last_bar, (list, tuple)) and len(last_bar) >= 4:
                logger.info(f"Last bar close: {last_bar[3]}")
            else:
                logger.warning("Last bar format is invalid for OHLC payload")

        if not prices or len(prices) < 50:
            logger.warning(f"Insufficient price data: {len(prices)} bars")
            return jsonify({"trade_order": {"action": "HOLD", "reason": f"Need 50+ bars, got {len(prices)}"}})

        # Defensive sanity checks to reject synthetic or mismatched price feeds.
        try:
            last_close = float(prices[-1][3])
        except Exception:
            return jsonify({"trade_order": {"action": "HOLD", "reason": "Invalid price payload format"}})

        symbol_upper = str(symbol).upper()
        is_xau_symbol = ('XAU' in symbol_upper or 'GOLD' in symbol_upper)
        if is_xau_symbol and (last_close < XAU_SANITY_MIN or last_close > XAU_SANITY_MAX):
            logger.warning(
                f"Rejected payload: XAU close out of sanity band ({last_close}) not in [{XAU_SANITY_MIN}, {XAU_SANITY_MAX}]"
            )
            return jsonify({"trade_order": {"action": "HOLD", "reason": "Rejected: XAU price outside sanity band"}})

        bid = data.get('bid')
        ask = data.get('ask')
        if isinstance(bid, (int, float)) and isinstance(ask, (int, float)) and bid > 0 and ask > 0:
            mid = (float(bid) + float(ask)) / 2.0
            drift = abs(last_close - mid) / mid if mid > 0 else 0
            if drift > MAX_PRICE_DRIFT_VS_QUOTE:
                logger.warning(
                    f"Rejected payload: close-vs-quote drift too high close={last_close} mid={mid} drift={drift:.3%}"
                )
                return jsonify({"trade_order": {"action": "HOLD", "reason": "Rejected: close/quote drift too high"}})

        prices_ordered = prices
        volumes_ordered = volumes

        analysis = trader.prepare_market_analysis(symbol, timeframe, prices_ordered, volumes_ordered)
        if not analysis:
            return jsonify({"trade_order": {"action": "HOLD", "reason": "Analysis failed"}})

        if isinstance(bid, (int, float)):
            analysis['bid'] = float(bid)
        if isinstance(ask, (int, float)):
            analysis['ask'] = float(ask)
        if isinstance(bid, (int, float)) and isinstance(ask, (int, float)):
            analysis['spread'] = abs(float(ask) - float(bid))

        logger.info(f"Analysis for {symbol} @ {analysis['current_price']} | "
                    f"RSI: {analysis['indicators']['RSI']} | "
                    f"MACD: {analysis['indicators']['MACD']} | "
                    f"Trend: {analysis['trend']}")

        mtf_input = data.get('mtf', {}) or {}
        mtf_analyses = {}
        for key in ('dad', 'mother', 'baby', 'trigger'):
            tf_payload = mtf_input.get(key, {}) or {}
            tf_prices = tf_payload.get('prices', []) or []
            tf_volumes = tf_payload.get('volumes', None)
            tf_name = tf_payload.get('timeframe', key.upper())
            if len(tf_prices) >= 50:
                tf_analysis = trader.prepare_market_analysis(symbol, tf_name, tf_prices, tf_volumes)
                if tf_analysis:
                    mtf_analyses[key] = tf_analysis

        mtf_context = trader.build_mtf_context(mtf_analyses)
        if mtf_context:
            logger.info(f"MTF context: higher_bias={mtf_context.get('higher_bias')} breakout={mtf_context.get('breakout')} range={mtf_context.get('range_setup')}")
            analysis['mtf_context'] = mtf_context

        decision = None
        if client:
            decision = trader.get_ai_decision(analysis, mtf_context)

        if decision is None:
            logger.info("Falling back to rule-based signal")
            decision = trader.default_trading_signal(analysis)

        raw_action = decision.get('action')
        raw_conf = decision.get('confidence')

        decision = trader.apply_mtf_filters(decision, mtf_context)
        if decision.get('action') != raw_action:
            logger.info(
                f"Decision updated by MTF filter: {raw_action}->{decision.get('action')} "
                f"| conf {raw_conf}->{decision.get('confidence')} | reason={decision.get('reasoning')}"
            )

        pre_stability_action = decision.get('action')
        pre_stability_conf = decision.get('confidence')
        decision = trader.apply_signal_stability_filters(decision, analysis, mtf_context)
        if decision.get('action') != pre_stability_action:
            logger.info(
                f"Decision updated by stability filter: {pre_stability_action}->{decision.get('action')} "
                f"| conf {pre_stability_conf}->{decision.get('confidence')} | reason={decision.get('reasoning')}"
            )

        trade_order = trader.execute_trade_decision(decision, analysis, equity)

        logger.info(f"Final order for {symbol}: {trade_order.get('action')} | "
                    f"Confidence: {decision.get('confidence')}%")

        return jsonify({
            "analysis": analysis,
            "mtf_context": mtf_context,
            "trade_order": trade_order,
            "risk_controls": {
                "max_daily_loss": MAX_DAILY_LOSS,
                "max_daily_profit": MAX_DAILY_PROFIT,
                "day_start_equity": trading_state.get('day_start_equity'),
                "daily_equity_pnl": trading_state.get('daily_equity_pnl', 0.0),
                "daily_cap_blocked": trading_state.get('daily_cap_blocked', False),
                "daily_cap_reason": trading_state.get('daily_cap_reason')
            }
        })

    except Exception as e:
        logger.error(f"Error in analyze_market: {e}", exc_info=True)
        return jsonify({"trade_order": {"action": "HOLD", "reason": f"Server error: {str(e)}"}})


@app.route('/api/trade_result', methods=['POST'])
def trade_result():
    try:
        data = request.json
        reset_daily_state_if_needed(trading_state.get('equity'))
        outcome = data.get('outcome')
        pattern = data.get('pattern')
        realized_pnl = data.get('pnl', data.get('profit', data.get('net_profit')))

        if isinstance(realized_pnl, (int, float, str)) and str(realized_pnl).strip() != '':
            realized_pnl_value = _as_float(realized_pnl, 0.0)
            trading_state['daily_realized_pnl'] = round(
                _as_float(trading_state.get('daily_realized_pnl', 0.0)) + realized_pnl_value,
                2
            )

        if outcome in ('loss', 'win'):
            trading_state['last_trade_outcome'] = outcome
            if outcome == 'loss':
                trading_state['consecutive_losses'] = trading_state.get('consecutive_losses', 0) + 1
            else:
                trading_state['consecutive_losses'] = 0

        if pattern and outcome in ('loss', 'win'):
            update_pattern_weight(pattern, outcome)

        trade_style = data.get('trade_style')
        change_of_character = data.get('change_of_character')
        structure = data.get('structure')

        if trade_style and outcome in ('loss', 'win'):
            update_chart_style_weight(trade_style, outcome)
        if change_of_character and outcome in ('loss', 'win'):
            update_chart_style_weight(change_of_character, outcome)
        if structure and outcome in ('loss', 'win'):
            update_chart_style_weight(structure, outcome)

        update_daily_equity_pnl(trading_state.get('equity'))
        evaluate_daily_cap_status()

        logger.info(f"Trade result received: {data} | consecutive_losses={trading_state['consecutive_losses']} | pattern_weight={pattern_scores.get(pattern, 0) if pattern else 'N/A'} | chart_style_scores={chart_style_scores}")
        return jsonify({
            "status": "received",
            "consecutive_losses": trading_state['consecutive_losses'],
            "pattern": pattern,
            "pattern_weight": pattern_scores.get(pattern, 0),
            "chart_style_scores": chart_style_scores,
            "daily_realized_pnl": trading_state.get('daily_realized_pnl', 0.0),
            "daily_equity_pnl": trading_state.get('daily_equity_pnl', 0.0),
            "daily_cap_blocked": trading_state.get('daily_cap_blocked', False),
            "daily_cap_reason": trading_state.get('daily_cap_reason')
        })
    except Exception as e:
        logger.error(f"Trade result handling failed: {e}", exc_info=True)
        return jsonify({"error": str(e)}), 500


def parse_bool(value):
    if value is None:
        return None
    return str(value).strip().lower() in ('1', 'true', 'yes', 'on')


def force_trade_disabled_response():
    return jsonify({
        'force_trades': False,
        'max_force_volume': MAX_FORCE_VOLUME,
        'message': 'Force trading is disabled in live auto-trade mode'
    }), 403


@app.route('/api/admin/force', methods=['GET', 'POST'])
def admin_force():
    global FORCE_TRADES, MAX_FORCE_VOLUME
    logger.info(f"Admin request method={request.method} args={request.args} body={request.get_data(as_text=True)}")

    if request.method == 'GET':
        enable = request.args.get('enable')
        max_volume = request.args.get('max_volume')
        if enable is not None or max_volume is not None:
            return force_trade_disabled_response()

        return jsonify({
            'force_trades': FORCE_TRADES,
            'max_force_volume': MAX_FORCE_VOLUME,
            'daily_trades': trading_state.get('daily_trades', 0)
        })

    data = request.get_json(silent=True) or {}
    if 'enable' not in data:
        return jsonify({'error': 'missing enable field (true/false)'}), 400

    if parse_bool(data.get('enable')):
        return force_trade_disabled_response()

    try:
        if 'max_volume' in data:
            MAX_FORCE_VOLUME = float(data.get('max_volume'))
        logger.info(f"Admin: force trade remains disabled, max_force_volume={MAX_FORCE_VOLUME}")
        return jsonify({'force_trades': False, 'max_force_volume': MAX_FORCE_VOLUME})
    except Exception as e:
        logger.error(f"Admin set failed: {e}")
        return jsonify({'error': str(e)}), 400


@app.route('/api/admin/force/enable', methods=['GET'])
def admin_force_enable():
    return force_trade_disabled_response()


@app.route('/api/admin/force/disable', methods=['GET'])
def admin_force_disable():
    global FORCE_TRADES
    FORCE_TRADES = False
    logger.info(f"Admin: set FORCE_TRADES={FORCE_TRADES} via explicit disable route")
    return jsonify({'force_trades': FORCE_TRADES, 'max_force_volume': MAX_FORCE_VOLUME})


@app.route('/api/admin/force/<string:state>', methods=['GET'])
def admin_force_state(state):
    state_lower = str(state).strip().lower()
    if state_lower in ('enable', 'on', 'true', '1'):
        return force_trade_disabled_response()
    elif state_lower in ('disable', 'off', 'false', '0'):
        return jsonify({'force_trades': False, 'max_force_volume': MAX_FORCE_VOLUME})
    else:
        return jsonify({'error': f'Invalid state: {state}'}), 400


if __name__ == '__main__':
    logger.info(f"Starting Trading Server on port {SERVER_PORT}")
    logger.info(f"AI Model: {DEEPSEEK_MODEL} via {DEEPSEEK_BASE_URL}")
    logger.info(f"Min confidence threshold: {MIN_CONFIDENCE}%")
    logger.info(
        f"Daily caps | loss: {MAX_DAILY_LOSS} | profit: {MAX_DAILY_PROFIT} "
        f"(0 disables each cap)"
    )
    app.run(host='0.0.0.0', port=SERVER_PORT, debug=False, threaded=True)
