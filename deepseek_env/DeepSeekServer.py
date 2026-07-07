#!/usr/bin/env python3
"""
DeepSeek AI Trading Server for MT5 - XAU Optimized
FIXED VERSION: Added get_ai_decision, fixed signal logic, proper error handling
"""

import os
import json
import re
import time
import logging
from datetime import datetime
from flask import Flask, request, jsonify
import numpy as np
import pandas as pd
from openai import OpenAI
from dotenv import load_dotenv

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE_DIR, '.env'), override=True)

# Configuration
DEEPSEEK_API_KEY = os.getenv('DEEPSEEK_API_KEY', 'your-api-key-here')
DEEPSEEK_BASE_URL = os.getenv('DEEPSEEK_BASE_URL', 'http://localhost:11434/v1')
RISK_PER_TRADE = 0.003
MAX_DAILY_TRADES = 20
DAILY_PROFIT_CAP = float(os.getenv('DAILY_PROFIT_CAP', '2000'))
DAILY_LOSS_CAP = float(os.getenv('DAILY_LOSS_CAP', '1500'))
LOSS_PAUSE_TRIGGER = int(os.getenv('LOSS_PAUSE_TRIGGER', '3'))
LOSS_PAUSE_MINUTES = int(os.getenv('LOSS_PAUSE_MINUTES', '90'))
SERVER_PORT = 5004
MIN_CONFIDENCE = int(os.getenv('MIN_CONFIDENCE', '70'))
AI_HTTP_TIMEOUT_SEC = float(os.getenv('AI_HTTP_TIMEOUT_SEC', '45'))
AI_DECISION_BUDGET_SEC = float(os.getenv('AI_DECISION_BUDGET_SEC', '65'))
AI_MIN_RETRY_TIMEOUT_SEC = float(os.getenv('AI_MIN_RETRY_TIMEOUT_SEC', '8'))
HEALTH_AI_PROBE = os.getenv('HEALTH_AI_PROBE', '0').lower() in ('1', 'true', 'yes', 'on')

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
XAU_SR_ANCHOR_MAX_ATR_MULTIPLIER = 6.0
XAU_SR_FALLBACK_MAX_DISTANCE_PIPS = 70
LOGIC_SR_STOP_MAX_ATR_MULTIPLIER = 3.5
LOGIC_SR_STOP_MAX_DISTANCE_PIPS = 80
XAU_SANITY_MIN = float(os.getenv('XAU_SANITY_MIN', '2500'))
XAU_SANITY_MAX = float(os.getenv('XAU_SANITY_MAX', '5000'))
MAX_PRICE_DRIFT_VS_QUOTE = float(os.getenv('MAX_PRICE_DRIFT_VS_QUOTE', '0.03'))

# Signal stability controls (without bar-close locking)
SIGNAL_CONFIRMATION_REQUIRED = int(os.getenv('SIGNAL_CONFIRMATION_REQUIRED', '2'))
OPPOSITE_SIGNAL_COOLDOWN_SEC = 300
FLIP_MIN_CONFIDENCE_DELTA = 6
FAST_TRACK_CONFIDENCE = 80
FAST_TRACK_FLIP_CONFIDENCE = 85
MAX_FLIP_REQUIRED_CONFIDENCE = int(os.getenv('MAX_FLIP_REQUIRED_CONFIDENCE', '82'))

# Entry quality gate controls
QUALITY_GATE_BASE = int(os.getenv('QUALITY_GATE_BASE', '4'))
QUALITY_GATE_CONFIDENCE_MIN = int(os.getenv('QUALITY_GATE_CONFIDENCE_MIN', '80'))
QUALITY_GATE_REQUIRE_BREAKOUT = os.getenv('QUALITY_GATE_REQUIRE_BREAKOUT', '1').lower() in ('1', 'true', 'yes', 'on')
AI_FAILSAFE_HOLD = os.getenv('AI_FAILSAFE_HOLD', '1').lower() in ('1', 'true', 'yes', 'on')

# Model name - change to your Ollama model e.g. "deepseek-r1:7b" or "deepseek-coder"
DEEPSEEK_MODEL = os.getenv('DEEPSEEK_MODEL', 'deepseek-r1:7b')
# Force trading is disabled for live auto trading.
FORCE_TRADES = False
# Maximum lots when forcing trades (safety cap)
MAX_FORCE_VOLUME = float(os.getenv('MAX_FORCE_VOLUME', '1.0'))
# Martingale trade sizing when enabled after consecutive losses.
MARTINGALE_ENABLED = True
MARTINGALE_MULTIPLIER = 1.5
MARTINGALE_MAX_LEVEL = 3
MARTINGALE_MAX_VOLUME = float(os.getenv('MARTINGALE_MAX_VOLUME', '1.0'))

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


def extract_first_json_object(raw_text: str):
    """Extract and parse the first valid JSON object found in text."""
    if not raw_text:
        return None

    text = raw_text.strip()
    if text.startswith("```"):
        blocks = text.split("```")
        if len(blocks) > 1:
            text = blocks[1]
            if text.startswith("json"):
                text = text[4:]
            text = text.strip()

    decoder = json.JSONDecoder()
    for start in range(len(text)):
        if text[start] != '{':
            continue
        try:
            obj, _ = decoder.raw_decode(text[start:])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    return None


def normalize_ai_decision(decision: dict) -> dict | None:
    required = {
        "action", "confidence", "reasoning", "risk_assessment",
        "suggested_risk_reward", "suggested_stop_loss_pips", "suggested_take_profit_pips"
    }
    if not isinstance(decision, dict) or not required.issubset(decision.keys()):
        return None

    normalized = dict(decision)
    normalized['action'] = str(normalized.get('action', 'HOLD')).upper()
    if normalized['action'] not in ('BUY', 'SELL', 'HOLD', 'SCALP'):
        normalized['action'] = 'HOLD'

    try:
        normalized['confidence'] = int(float(normalized.get('confidence', 0) or 0))
    except Exception:
        normalized['confidence'] = 0
    normalized['confidence'] = max(0, min(100, normalized['confidence']))

    try:
        normalized['suggested_risk_reward'] = float(normalized.get('suggested_risk_reward', XAU_DEFAULT_RISK_REWARD) or XAU_DEFAULT_RISK_REWARD)
    except Exception:
        normalized['suggested_risk_reward'] = XAU_DEFAULT_RISK_REWARD

    try:
        normalized['suggested_stop_loss_pips'] = int(float(normalized.get('suggested_stop_loss_pips', XAU_FIXED_STOP_PIPS) or XAU_FIXED_STOP_PIPS))
    except Exception:
        normalized['suggested_stop_loss_pips'] = XAU_FIXED_STOP_PIPS

    try:
        normalized['suggested_take_profit_pips'] = int(float(normalized.get('suggested_take_profit_pips', XAU_FIXED_TP_PIPS) or XAU_FIXED_TP_PIPS))
    except Exception:
        normalized['suggested_take_profit_pips'] = XAU_FIXED_TP_PIPS

    normalized['reasoning'] = str(normalized.get('reasoning', '')).strip()[:600]
    risk_text = str(normalized.get('risk_assessment', 'medium')).lower().strip()
    normalized['risk_assessment'] = risk_text if risk_text in ('low', 'medium', 'high') else 'medium'

    return normalized


def infer_decision_from_text(raw_text: str) -> dict | None:
    """Best-effort parser for plain-text model replies when JSON extraction fails."""
    if not raw_text:
        return None

    text = str(raw_text).strip()
    upper = text.upper()

    action = None
    # Prefer explicit action labels first.
    action_match = re.search(r'\bACTION\s*[:=]\s*(BUY|SELL|HOLD|SCALP)\b', upper)
    if action_match:
        action = action_match.group(1)
    else:
        # Otherwise use first strong token occurrence.
        token_match = re.search(r'\b(BUY|SELL|HOLD|SCALP)\b', upper)
        if token_match:
            action = token_match.group(1)

    if action is None:
        bullish_hits = len(re.findall(r'\b(BULLISH|UPTREND|TREND\s*[:=]\s*UP|BUYING\s*PRESSURE|LONG)\b', upper))
        bearish_hits = len(re.findall(r'\b(BEARISH|DOWNTREND|TREND\s*[:=]\s*DOWN|SELLING\s*PRESSURE|SHORT)\b', upper))
        indecision_hits = len(re.findall(r'\b(NEUTRAL|RANGE|SIDEWAYS|WAIT|NO\s+TRADE|UNCERTAIN)\b', upper))

        if indecision_hits > 0 and bullish_hits == bearish_hits:
            action = 'HOLD'
        elif bullish_hits > bearish_hits:
            action = 'BUY'
        elif bearish_hits > bullish_hits:
            action = 'SELL'
        else:
            return None

    confidence = 40
    conf_match = re.search(r'\bCONFIDENCE\s*[:=]?\s*(\d{1,3})\b', upper)
    if conf_match:
        try:
            confidence = max(0, min(100, int(conf_match.group(1))))
        except Exception:
            confidence = 40
    elif action == 'HOLD':
        confidence = 35

    rr = XAU_DEFAULT_RISK_REWARD
    rr_match = re.search(r'\b(?:RISK[_\s-]*REWARD|RR)\s*[:=]?\s*([0-9]+(?:\.[0-9]+)?)\b', upper)
    if rr_match:
        try:
            rr = float(rr_match.group(1))
        except Exception:
            rr = XAU_DEFAULT_RISK_REWARD

    sl = XAU_FIXED_STOP_PIPS
    tp = XAU_FIXED_TP_PIPS
    sl_match = re.search(r'\b(?:STOP[_\s-]*LOSS|SL)\s*[:=]?\s*(\d{1,4})\b', upper)
    tp_match = re.search(r'\b(?:TAKE[_\s-]*PROFIT|TP)\s*[:=]?\s*(\d{1,4})\b', upper)
    if sl_match:
        try:
            sl = int(sl_match.group(1))
        except Exception:
            sl = XAU_FIXED_STOP_PIPS
    if tp_match:
        try:
            tp = int(tp_match.group(1))
        except Exception:
            tp = XAU_FIXED_TP_PIPS

    risk_assessment = 'medium'
    if 'RISK_ASSESSMENT:LOW' in upper or 'RISK ASSESSMENT: LOW' in upper:
        risk_assessment = 'low'
    elif 'RISK_ASSESSMENT:HIGH' in upper or 'RISK ASSESSMENT: HIGH' in upper:
        risk_assessment = 'high'

    return normalize_ai_decision({
        'action': action,
        'confidence': confidence,
        'reasoning': text,
        'risk_assessment': risk_assessment,
        'suggested_risk_reward': rr,
        'suggested_stop_loss_pips': sl,
        'suggested_take_profit_pips': tp
    })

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
        timeout=AI_HTTP_TIMEOUT_SEC,
        max_retries=0,
    )
    logger.info(f"DeepSeek client initialized | Model: {DEEPSEEK_MODEL} | URL: {DEEPSEEK_BASE_URL}")
except Exception as e:
    logger.warning(f"DeepSeek not available: {e}")
    client = None

trading_state = {
    'daily_trades': 0,
    'last_trade_date': None,
    'daily_realized_pnl': 0.0,
    'daily_cap_blocked': False,
    'daily_cap_reason': None,
    'equity': 100000.0,
    'consecutive_losses': 0,
    'last_loss_time': None,
    'last_trade_outcome': None,
    'last_trade_order': None,
    'pending_action': None,
    'pending_count': 0,
    'last_signal_time': None,
    'last_trade_time': None,
    'last_executed_action': None,
    'last_executed_confidence': 0
}


def reset_daily_state_if_needed():
    current_date = datetime.now().date()
    if trading_state.get('last_trade_date') != current_date:
        trading_state['daily_trades'] = 0
        trading_state['daily_realized_pnl'] = 0.0
        trading_state['daily_cap_blocked'] = False
        trading_state['daily_cap_reason'] = None
        trading_state['last_trade_date'] = current_date


def get_daily_cap_reason() -> str | None:
    daily_pnl = float(trading_state.get('daily_realized_pnl', 0.0) or 0.0)
    if DAILY_PROFIT_CAP > 0 and daily_pnl >= DAILY_PROFIT_CAP:
        return f"Daily profit cap reached ({daily_pnl:.2f} >= {DAILY_PROFIT_CAP:.2f})"
    if DAILY_LOSS_CAP > 0 and daily_pnl <= -abs(DAILY_LOSS_CAP):
        return f"Daily loss cap reached ({daily_pnl:.2f} <= {-abs(DAILY_LOSS_CAP):.2f})"
    return None


def refresh_daily_cap_state() -> str | None:
    reason = get_daily_cap_reason()
    trading_state['daily_cap_blocked'] = reason is not None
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
    def apply_martingale_multiplier(position_size: float) -> float:
        if not MARTINGALE_ENABLED or trading_state.get('consecutive_losses', 0) == 0:
            return position_size
        level = min(trading_state['consecutive_losses'], MARTINGALE_MAX_LEVEL)
        adjusted = round(position_size * (MARTINGALE_MULTIPLIER ** level), 2)
        return min(adjusted, MARTINGALE_MAX_VOLUME)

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
        if df is None or df.empty:
            return [], []

        current_price = float(df['close'].iloc[-1])
        recent_window = min(len(df), 80)
        local_df = df.tail(recent_window).reset_index(drop=True)
        swing_highs, swing_lows = MarketAnalyzer._find_swing_points(local_df)

        resistance_candidates = sorted(
            {float(h) for _, h in swing_highs if float(h) > current_price},
            key=lambda level: level - current_price
        )
        support_candidates = sorted(
            {float(l) for _, l in swing_lows if float(l) < current_price},
            key=lambda level: current_price - level
        )

        # Fallback to recent local range boundaries if swing points are sparse.
        local_high = float(local_df['high'].max())
        local_low = float(local_df['low'].min())
        if local_high > current_price and all(abs(local_high - x) > 1e-8 for x in resistance_candidates):
            resistance_candidates.append(local_high)
        if local_low < current_price and all(abs(local_low - x) > 1e-8 for x in support_candidates):
            support_candidates.append(local_low)

        resistances = resistance_candidates[:max_levels]
        supports = support_candidates[:max_levels]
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

    def _is_clean_breakout(self, action: str, market_data: dict) -> bool:
        mtf = market_data.get('mtf_context') or {}
        breakout = mtf.get('breakout', {})
        indicators = market_data.get('indicators', {})
        rsi = float(indicators.get('RSI', 50) or 50)
        momentum = float(indicators.get('momentum', 0) or 0)
        trend = market_data.get('trend', 'NEUTRAL')

        if action == 'BUY':
            return bool(breakout.get('up') or breakout.get('near_up')) and trend == 'UP' and rsi >= 55 and momentum >= 0
        if action == 'SELL':
            return bool(breakout.get('down') or breakout.get('near_down')) and trend == 'DOWN' and rsi <= 45 and momentum <= 0
        return False

    def _setup_quality_snapshot(self, action: str, decision: dict, market_data: dict) -> dict:
        if action not in ('BUY', 'SELL'):
            return {
                'score': 0,
                'min_required': 999,
                'hard_block': True,
                'hard_reason': 'Non-actionable decision',
                'flags': ['non_actionable']
            }

        indicators = market_data.get('indicators', {})
        structure = market_data.get('structure', 'neutral')
        trend = market_data.get('trend', 'NEUTRAL')
        mtf = market_data.get('mtf_context') or {}
        higher_bias = str(mtf.get('higher_bias', 'NEUTRAL')).upper()
        trade_style = market_data.get('trade_style', 'unknown')
        pattern_confirmed = bool(market_data.get('pattern_confirmed', False))
        pattern_weight = float(market_data.get('pattern_weight', 0) or 0)
        confidence = int(decision.get('confidence', 0) or 0)
        rsi = float(indicators.get('RSI', 50) or 50)
        macd = float(indicators.get('MACD', 0) or 0)
        macd_signal = float(indicators.get('MACD_signal', 0) or 0)
        momentum = float(indicators.get('momentum', 0) or 0)
        volume_ratio = float(indicators.get('volume_ratio', 1) or 1)
        clean_breakout = self._is_clean_breakout(action, market_data)

        trend_aligned = (action == 'BUY' and trend == 'UP') or (action == 'SELL' and trend == 'DOWN')
        bias_aligned = (action == 'BUY' and higher_bias in ('BUY', 'BULLISH', 'UP')) or (
            action == 'SELL' and higher_bias in ('SELL', 'BEARISH', 'DOWN')
        )
        momentum_aligned = (action == 'BUY' and (macd >= macd_signal or momentum > 0)) or (
            action == 'SELL' and (macd <= macd_signal or momentum < 0)
        )
        rsi_ok = (action == 'BUY' and rsi <= 70) or (action == 'SELL' and rsi >= 30)

        chart_style_bias = 0.0
        for tag in (trade_style, structure, market_data.get('change_of_character')):
            if tag:
                chart_style_bias += float(chart_style_scores.get(tag, 0) or 0)

        score = 0
        flags = []

        if trend_aligned:
            score += 2
            flags.append('trend_aligned')
        if bias_aligned:
            score += 2
            flags.append('mtf_bias_aligned')
        if clean_breakout:
            score += 2
            flags.append('clean_breakout')
        if pattern_confirmed:
            score += 2
            flags.append('pattern_confirmed')
        if momentum_aligned:
            score += 1
            flags.append('momentum_aligned')
        if rsi_ok:
            score += 1
            flags.append('rsi_acceptable')
        if volume_ratio >= 1.0:
            score += 1
            flags.append('volume_supportive')

        if confidence >= max(QUALITY_GATE_CONFIDENCE_MIN, MIN_CONFIDENCE + 8):
            score += 1
            flags.append('confidence_strong')

        if pattern_weight <= -1.0:
            score -= 1
            flags.append('pattern_history_negative')
        elif pattern_weight >= 1.0:
            score += 1
            flags.append('pattern_history_positive')

        if chart_style_bias <= -1.5:
            score -= 2
            flags.append('style_history_negative')
        elif chart_style_bias >= 1.5:
            score += 1
            flags.append('style_history_positive')

        if action == 'BUY' and rsi >= 78 and not clean_breakout:
            score -= 2
            flags.append('buy_overextended')
        if action == 'SELL' and rsi <= 22 and not clean_breakout:
            score -= 2
            flags.append('sell_overextended')

        min_quality = QUALITY_GATE_BASE
        if confidence < QUALITY_GATE_CONFIDENCE_MIN:
            min_quality += 1
        if trade_style == 'scalping':
            min_quality += 1
        if QUALITY_GATE_REQUIRE_BREAKOUT and not clean_breakout and not pattern_confirmed:
            min_quality += 1
        if not trend_aligned and not clean_breakout:
            min_quality += 1
        if higher_bias in ('BUY', 'SELL', 'BULLISH', 'BEARISH', 'UP', 'DOWN') and not bias_aligned and not clean_breakout:
            min_quality += 1

        if trend_aligned and bias_aligned and (clean_breakout or pattern_confirmed):
            min_quality = max(3, min_quality - 1)

        hard_block = False
        hard_reason = ''

        if confidence < MIN_CONFIDENCE:
            hard_block = True
            hard_reason = f'Confidence {confidence}% below threshold {MIN_CONFIDENCE}%'
            flags.append('hard_block_confidence')
        elif higher_bias in ('BUY', 'SELL') and not bias_aligned and not clean_breakout and confidence < max(MIN_CONFIDENCE + 10, QUALITY_GATE_CONFIDENCE_MIN):
            hard_block = True
            hard_reason = f'Counter-bias setup without breakout (bias={higher_bias}, conf={confidence}%)'
            flags.append('hard_block_counter_bias')

        return {
            'score': int(score),
            'min_required': int(min_quality),
            'hard_block': bool(hard_block),
            'hard_reason': hard_reason,
            'flags': flags,
            'confidence': confidence,
            'trend_aligned': trend_aligned,
            'bias_aligned': bias_aligned,
            'clean_breakout': clean_breakout,
            'pattern_confirmed': pattern_confirmed,
            'pattern_weight': pattern_weight,
            'chart_style_bias': round(chart_style_bias, 2)
        }

    def _structure_quality_score(self, action: str, decision: dict, market_data: dict) -> int:
        snapshot = self._setup_quality_snapshot(action, decision, market_data)
        return int(snapshot.get('score', 0))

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
        atr_value = float(latest.get('ATR', 0) or 0)

        sr_cap_distance = max(
            atr_value * XAU_SR_ANCHOR_MAX_ATR_MULTIPLIER,
            XAU_SR_FALLBACK_MAX_DISTANCE_PIPS * XAU_PIP_SIZE if is_xau else current_price * 0.0012
        )

        # Use nearest actionable S/R around current price, not far historical extremes.
        supports_below = [s for s in support_levels if s < current_price]
        resistances_above = [r for r in resistance_levels if r > current_price]
        near_supports = [s for s in supports_below if (current_price - s) <= sr_cap_distance]
        near_resistances = [r for r in resistances_above if (r - current_price) <= sr_cap_distance]

        current_support = max(near_supports) if near_supports else None
        current_resistance = min(near_resistances) if near_resistances else None

        if current_support is None and supports_below:
            logger.info(
                f"Ignoring far support anchors for {symbol}: nearest={(current_price - max(supports_below)):.2f} "
                f"> cap={sr_cap_distance:.2f}"
            )
        if current_resistance is None and resistances_above:
            logger.info(
                f"Ignoring far resistance anchors for {symbol}: nearest={(min(resistances_above) - current_price):.2f} "
                f"> cap={sr_cap_distance:.2f}"
            )

        # If ATR-cap removed all anchors, use local recent range as practical fallback.
        if current_support is None:
            recent_support = float(df['low'].tail(30).min())
            if recent_support < current_price:
                current_support = recent_support
                logger.info(
                    f"Fallback support for {symbol} from last 30 bars: {current_support:.2f} "
                    f"(distance={(current_price - current_support):.2f})"
                )

        if current_resistance is None:
            recent_resistance = float(df['high'].tail(30).max())
            if recent_resistance > current_price:
                current_resistance = recent_resistance
                logger.info(
                    f"Fallback resistance for {symbol} from last 30 bars: {current_resistance:.2f} "
                    f"(distance={(current_resistance - current_price):.2f})"
                )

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
            'sr_distance_cap': round(sr_cap_distance, 2),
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
        mtf_prompt = ""
        if mtf_context:
            mtf_prompt = f"""

    Multi-timeframe hierarchy (Dad/Mother/Baby/Trigger):
    Dad (D1): {mtf_context.get('dad')}
    Mother (H4): {mtf_context.get('mother')}
    Baby (H1): {mtf_context.get('baby')}
    Trigger (M15): {mtf_context.get('trigger')}
    Higher-timeframe bias: {mtf_context.get('higher_bias')}
    Breakout status: {mtf_context.get('breakout')}
    Range setup: {mtf_context.get('range_setup')}
    """

        prompt = f"""Return ONLY minified JSON (single object, no markdown, no prose).
    Schema: {{"action":"BUY|SELL|HOLD","confidence":0-100,"reasoning":"<=18 words","risk_assessment":"low|medium|high","suggested_risk_reward":float,"suggested_stop_loss_pips":int,"suggested_take_profit_pips":int}}

    Symbol={analysis['symbol']} TF={analysis['timeframe']} Price={analysis['current_price']}
    Trend={analysis['trend']} Structure={analysis['structure']} Style={analysis['trade_style']} CHOCH={analysis['change_of_character']}
    Pattern={analysis['pattern']} Confirmed={analysis['pattern_confirmed']}
    Support={analysis['current_support']} Resistance={analysis['current_resistance']} DistS={analysis['support_distance']} DistR={analysis['resistance_distance']}
    RSI={ind['RSI']} CCI={analysis['indicators'].get('CCI', 0)} MACD={ind['MACD']} MACDsig={ind['MACD_signal']} ATR={ind['ATR']} VolRatio={ind['volume_ratio']}
    Bias={mtf_context.get('higher_bias') if mtf_context else 'N/A'} Breakout={mtf_context.get('breakout') if mtf_context else 'N/A'}

    Rules: prefer HOLD if uncertain; avoid counter-bias entries without breakout; target practical XAU SL/TP and coherent RR."""

        try:
            decision_started_at = time.monotonic()
            request_kwargs = {
                'model': DEEPSEEK_MODEL,
                'messages': [
                    {"role": "system", "content": "Return valid JSON only. No markdown. No explanations."},
                    {"role": "user", "content": prompt}
                ],
                'temperature': 0.0,
                'max_tokens': 180,
                'timeout': AI_HTTP_TIMEOUT_SEC,
                'response_format': {'type': 'json_object'}
            }

            try:
                response = client.chat.completions.create(**request_kwargs)
            except Exception as rf_err:
                err_text = str(rf_err).lower()
                if 'timed out' in err_text or 'timeout' in err_text:
                    logger.error(f"Primary AI request timed out; skipping response_format fallback: {rf_err}")
                    return None
                logger.warning(f"Structured response_format unsupported or failed: {rf_err}; retrying without it")
                request_kwargs.pop('response_format', None)
                response = client.chat.completions.create(**request_kwargs)

            logger.info(f"Finish reason: {response.choices[0].finish_reason}")
            if str(response.choices[0].finish_reason).lower() == 'length':
                logger.warning("Model response hit token limit; JSON may be truncated")

            if not response.choices:
                logger.error("No choices in response")
                return None

            choice = response.choices[0]
            message = choice.message

            content_raw = message.content if message.content else ""
            reasoning_raw = message.reasoning if hasattr(message, 'reasoning') and message.reasoning else ""
            if not content_raw and not reasoning_raw:
                logger.error("Both content and reasoning are empty")
                return None

            preview_source = content_raw if content_raw else reasoning_raw
            preview_limit = 1200
            safe_preview = str(preview_source[:preview_limit]).encode('ascii', errors='replace').decode('ascii')
            logger.info(f"Response length: {len(preview_source)} chars, first {preview_limit}: {safe_preview}")

            decision = extract_first_json_object(content_raw)
            if decision is None and reasoning_raw:
                logger.info("No JSON in content; trying reasoning field")
                decision = extract_first_json_object(reasoning_raw)
            if decision is None:
                primary_salvage = infer_decision_from_text("\n".join([str(content_raw or ""), str(reasoning_raw or "")]))
                if primary_salvage is not None:
                    decision = primary_salvage
                    logger.info("Recovered decision from primary non-JSON text; skipping retry")

            if decision is None:
                elapsed = time.monotonic() - decision_started_at
                remaining_budget = AI_DECISION_BUDGET_SEC - elapsed
                if remaining_budget < AI_MIN_RETRY_TIMEOUT_SEC:
                    logger.warning(
                        f"Skipping retry due decision time budget (elapsed={elapsed:.1f}s, "
                        f"budget={AI_DECISION_BUDGET_SEC:.1f}s)"
                    )
                    return None

                retry_timeout = min(AI_HTTP_TIMEOUT_SEC, max(AI_MIN_RETRY_TIMEOUT_SEC, remaining_budget))
                logger.warning(
                    f"No valid JSON object found in model response; retrying with compact JSON-only prompt "
                    f"(timeout={retry_timeout:.1f}s)"
                )
                retry_prompt = f"""Return ONLY valid JSON for XAUUSD with no explanation.

Symbol: {analysis['symbol']}
Timeframe: {analysis['timeframe']}
Price: {analysis['current_price']}
Trend: {analysis['trend']}
Structure: {analysis['structure']}
Pattern: {analysis['pattern']}
Pattern Confirmed: {analysis['pattern_confirmed']}
RSI: {ind['RSI']}
MACD: {ind['MACD']} | Signal: {ind['MACD_signal']}
SMA10: {ind['SMA_10']} | SMA20: {ind['SMA_20']}
Support: {analysis['current_support']}
Resistance: {analysis['current_resistance']}
Higher Bias: {mtf_context.get('higher_bias') if mtf_context else 'N/A'}
Breakout: {mtf_context.get('breakout') if mtf_context else 'N/A'}

Use the same JSON schema, keep reasoning complete but concise, and prefer HOLD if unsure."""
                retry_kwargs = {
                    'model': DEEPSEEK_MODEL,
                    'messages': [
                        {"role": "system", "content": "Output minified JSON only. No prose."},
                        {"role": "user", "content": retry_prompt}
                    ],
                    'temperature': 0.0,
                    'max_tokens': 120,
                    'timeout': retry_timeout,
                    'response_format': {'type': 'json_object'}
                }
                try:
                    retry_response = client.chat.completions.create(**retry_kwargs)
                except Exception as retry_rf_err:
                    retry_err_text = str(retry_rf_err).lower()
                    if 'timed out' in retry_err_text or 'timeout' in retry_err_text:
                        logger.error(f"Retry AI request timed out; skipping response_format fallback: {retry_rf_err}")
                        return None
                    logger.warning(f"Retry response_format unsupported or failed: {retry_rf_err}; retrying without it")
                    retry_kwargs.pop('response_format', None)
                    retry_response = client.chat.completions.create(**retry_kwargs)

                if retry_response.choices:
                    retry_choice = retry_response.choices[0]
                    retry_message = retry_choice.message
                    retry_content = retry_message.content if retry_message.content else ""
                    retry_reasoning = retry_message.reasoning if hasattr(retry_message, 'reasoning') and retry_message.reasoning else ""
                    retry_preview_source = retry_content if retry_content else retry_reasoning
                    safe_retry_preview = str(retry_preview_source[:220]).encode('ascii', errors='replace').decode('ascii')
                    logger.info(f"Retry response length: {len(retry_preview_source)} chars, first 220: {safe_retry_preview}")
                    decision = extract_first_json_object(retry_content)
                    if decision is None and retry_reasoning:
                        decision = extract_first_json_object(retry_reasoning)

                if decision is None:
                    # Final salvage: parse plain text into a safe structured decision.
                    salvage_parts = []
                    for candidate in (
                        content_raw,
                        reasoning_raw,
                        retry_content if 'retry_content' in locals() else "",
                        retry_reasoning if 'retry_reasoning' in locals() else ""
                    ):
                        if candidate:
                            salvage_parts.append(str(candidate))
                    salvage_source = "\n".join(salvage_parts)
                    decision = infer_decision_from_text(salvage_source)
                    if decision is not None:
                        logger.info("Recovered decision from non-JSON text fallback")

                if decision is None:
                    logger.error("No valid JSON object found in model response after retry")
                    return None

            decision = normalize_ai_decision(decision)
            if decision is None:
                logger.warning(f"AI response missing fields: {decision}")
                return None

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
            logger.info(f"AI decision: {decision['action']} | Confidence: {decision['confidence']}% | {safe_reasoning}")
            return decision

        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse AI JSON response: {e}")
            return None
        except Exception as e:
            logger.error(f"AI call failed: {e}")
            return None

    def evaluate_snr_context(self, analysis: dict) -> dict:
        price = analysis.get('current_price')
        support = analysis.get('current_support')
        resistance = analysis.get('current_resistance')
        indicators = analysis.get('indicators', {})
        atr = float(indicators.get('ATR', 0) or 0)
        rsi = float(indicators.get('RSI', 50) or 50)
        vol_ratio = float(indicators.get('volume_ratio', 1) or 1)
        macd = float(indicators.get('MACD', 0) or 0)
        macd_signal = float(indicators.get('MACD_signal', 0) or 0)
        momentum = float(indicators.get('momentum', 0) or 0)
        is_xau = bool(analysis.get('is_xau', False))
        pip_size = XAU_PIP_SIZE if is_xau else 0.0001

        breakout_margin = max(atr * 0.08, 6 * pip_size)
        bullish_momentum = (rsi >= 56 and (macd >= macd_signal or momentum > 0) and vol_ratio >= 0.9)
        bearish_momentum = (rsi <= 44 and (macd <= macd_signal or momentum < 0) and vol_ratio >= 0.9)

        breakout_up = resistance is not None and price > resistance and bullish_momentum
        breakout_down = support is not None and price < support and bearish_momentum
        near_breakout_up = resistance is not None and price >= (resistance - breakout_margin) and bullish_momentum
        near_breakout_down = support is not None and price <= (support + breakout_margin) and bearish_momentum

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
            'near_breakout_up': bool(near_breakout_up),
            'near_breakout_down': bool(near_breakout_down),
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
                'down': trigger_ctx['breakout_down'],
                'near_up': trigger_ctx.get('near_breakout_up', False),
                'near_down': trigger_ctx.get('near_breakout_down', False)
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

        higher_bias = mtf_context.get('higher_bias', 'NEUTRAL')
        breakout = mtf_context.get('breakout', {})
        range_setup = mtf_context.get('range_setup', {})
        is_scalp = decision.get('execution_profile') == 'SCALP'
        confidence = int(decision.get('confidence', 0) or 0)

        breakout_up_ok = bool(breakout.get('up') or (breakout.get('near_up') and confidence >= 62))
        breakout_down_ok = bool(breakout.get('down') or (breakout.get('near_down') and confidence >= 62))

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
            if (action == 'BUY' and higher_bias == 'SELL' and not breakout_up_ok) or \
               (action == 'SELL' and higher_bias == 'BUY' and not breakout_down_ok):
                decision['confidence'] = max(35, int(decision.get('confidence', 0)) - 10)
                decision['reasoning'] = f"{decision.get('reasoning', '')} | scalp counter-bias caution"
            return decision

        if action == 'BUY' and higher_bias == 'SELL' and not breakout_up_ok:
            return {
                'action': 'HOLD',
                'confidence': 35,
                'reasoning': 'MTF filter blocked BUY against Dad/Mother bearish bias without bullish breakout',
                'risk_assessment': 'high',
                'suggested_risk_reward': decision.get('suggested_risk_reward', 1.5),
                'suggested_stop_loss_pips': decision.get('suggested_stop_loss_pips', 300),
                'suggested_take_profit_pips': decision.get('suggested_take_profit_pips', 450)
            }
        if action == 'SELL' and higher_bias == 'BUY' and not breakout_down_ok:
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

        trend = (market_data or {}).get('trend', 'NEUTRAL')
        resolved_mtf = mtf_context or (market_data or {}).get('mtf_context') or {}
        higher_bias = resolved_mtf.get('higher_bias', 'NEUTRAL')
        breakout = resolved_mtf.get('breakout', {})

        trend_aligned = (action == 'BUY' and trend == 'UP') or (action == 'SELL' and trend == 'DOWN')
        bias_aligned = (action == 'BUY' and higher_bias == 'BUY') or (action == 'SELL' and higher_bias == 'SELL')
        breakout_aligned = (action == 'BUY' and (breakout.get('up') or breakout.get('near_up'))) or \
                           (action == 'SELL' and (breakout.get('down') or breakout.get('near_down')))
        fast_track = confidence >= FAST_TRACK_CONFIDENCE and trend_aligned and (
            bias_aligned or higher_bias == 'NEUTRAL' or breakout_aligned
        )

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
                    if confidence >= FAST_TRACK_FLIP_CONFIDENCE and trend_aligned and (bias_aligned or breakout_aligned):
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

            required_conf = min(last_conf + FLIP_MIN_CONFIDENCE_DELTA, MAX_FLIP_REQUIRED_CONFIDENCE)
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
        indicators = market_data.get('indicators', {})
        macd = float(indicators.get('MACD', 0) or 0)
        macd_signal = float(indicators.get('MACD_signal', 0) or 0)
        momentum = float(indicators.get('momentum', 0) or 0)
        volume_ratio = float(indicators.get('volume_ratio', 1) or 1)
        trend_aligned = bool((market_data.get('trend') == 'UP' and action == 'BUY') or (market_data.get('trend') == 'DOWN' and action == 'SELL'))
        momentum_aligned = bool((action == 'BUY' and (macd >= macd_signal and momentum >= 0)) or (action == 'SELL' and (macd <= macd_signal and momentum <= 0)))
        high_momentum = bool(trend_aligned and momentum_aligned and volume_ratio >= 1.0)
        clean_breakout = self._is_clean_breakout(action, market_data)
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
            if clean_breakout or (strong_breakout and high_momentum and tight_entry) or current_price <= entry_price + (entry_buffer * 0.5):
                return {
                    'entry_price': round(current_price, 2 if is_xau else 5),
                    'entry_mode': 'MARKET',
                    'entry_status': 'ENTER_NOW',
                    'entry_reason': 'Uptrend breakout or high-momentum continuation'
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
            if clean_breakout or (strong_breakout and high_momentum and tight_entry) or current_price >= entry_price - (entry_buffer * 0.5):
                return {
                    'entry_price': round(current_price, 2 if is_xau else 5),
                    'entry_mode': 'MARKET',
                    'entry_status': 'ENTER_NOW',
                    'entry_reason': 'Downtrend breakout or high-momentum continuation'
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

        if clean_breakout or (tight_entry and high_momentum and strong_breakout):
            return {
                'entry_price': round(current_price, 2 if is_xau else 5),
                'entry_mode': 'MARKET',
                'entry_status': 'ENTER_NOW',
                'entry_reason': 'Breakout continuation setup'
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
        action = decision.get('action')
        trend = market_data.get('trend', 'NEUTRAL')
        resolved_mtf = market_data.get('mtf_context') or {}
        higher_bias = resolved_mtf.get('higher_bias', 'NEUTRAL')
        trend_aligned = (action == 'BUY' and trend == 'UP') or (action == 'SELL' and trend == 'DOWN')
        bias_aligned = (action == 'BUY' and higher_bias == 'BUY') or (action == 'SELL' and higher_bias == 'SELL')
        clean_breakout = self._is_clean_breakout(action, market_data)

        cap_reason = refresh_daily_cap_state()
        if cap_reason and not FORCE_TRADES:
            return {"action": "HOLD", "reason": cap_reason}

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

        # Keep confidence truthful: never force low-confidence setups through the floor.
        if market_data.get('pattern_confirmed') and decision['action'] in ('BUY', 'SELL'):
            if decision['confidence'] >= MIN_CONFIDENCE:
                decision['confidence'] = min(95, int(decision['confidence']) + 4)
                decision['reasoning'] = f"{decision.get('reasoning', '').strip()} | confirmed pattern context".strip(' |')

        # Pause after a loss streak unless a clean breakout setup appears.
        action = decision.get('action')
        if action in ('BUY', 'SELL') and not FORCE_TRADES:
            streak = int(trading_state.get('consecutive_losses', 0) or 0)
            if streak >= LOSS_PAUSE_TRIGGER:
                clean_breakout = self._is_clean_breakout(action, market_data)
                if not clean_breakout:
                    last_loss_time = trading_state.get('last_loss_time')
                    pause_sec = max(0, LOSS_PAUSE_MINUTES) * 60
                    remaining = pause_sec
                    if last_loss_time and pause_sec > 0:
                        try:
                            elapsed = (datetime.now() - datetime.fromisoformat(last_loss_time)).total_seconds()
                            remaining = max(0, int(pause_sec - elapsed))
                        except Exception:
                            remaining = pause_sec

                    if pause_sec == 0 or remaining > 0:
                        reason = (
                            f"Loss pause active: consecutive_losses={streak} "
                            f"(remaining {remaining}s) without clean breakout"
                        )
                        return {"action": "HOLD", "reason": reason}

        current_price = market_data['current_price']
        atr = market_data['indicators']['ATR']
        symbol = market_data.get('symbol', '')
        is_xau = 'XAU' in symbol.upper() or 'GOLD' in symbol.upper()
        trade_style = market_data.get('trade_style', 'unknown')
        structure = market_data.get('structure', 'neutral')

        # Anti-chase guard: avoid fresh SELL into overbought strength unless breakout confirms downside.
        if decision.get('action') == 'SELL' and is_xau and not FORCE_TRADES:
            indicators = market_data.get('indicators', {})
            rsi = float(indicators.get('RSI', 50) or 50)
            sma10 = float(indicators.get('SMA_10', current_price) or current_price)
            sma20 = float(indicators.get('SMA_20', current_price) or current_price)
            bb_mid = float(indicators.get('BB_middle', current_price) or current_price)
            short_midpoint = (sma10 + sma20) / 2 if (sma10 or sma20) else bb_mid
            if short_midpoint == 0:
                short_midpoint = bb_mid if bb_mid else current_price

            bearish_breakout = self._is_clean_breakout('SELL', market_data)
            if rsi > 68 and current_price > short_midpoint and not bearish_breakout:
                return {
                    "action": "HOLD",
                    "reason": (
                        f"Anti-chase SELL guard: RSI={rsi:.2f}, price={current_price:.2f} above "
                        f"short-mid={short_midpoint:.2f} without bearish breakout"
                    )
                }

        # Anti-chase BUY guard: avoid buying into extreme overbought extension without bullish breakout.
        if decision.get('action') == 'BUY' and is_xau and not FORCE_TRADES:
            indicators = market_data.get('indicators', {})
            rsi = float(indicators.get('RSI', 50) or 50)
            sma10 = float(indicators.get('SMA_10', current_price) or current_price)
            sma20 = float(indicators.get('SMA_20', current_price) or current_price)
            bb_mid = float(indicators.get('BB_middle', current_price) or current_price)
            short_midpoint = (sma10 + sma20) / 2 if (sma10 or sma20) else bb_mid
            if short_midpoint == 0:
                short_midpoint = bb_mid if bb_mid else current_price

            bullish_breakout = self._is_clean_breakout('BUY', market_data)
            if rsi > 82 and current_price > short_midpoint and not bullish_breakout:
                return {
                    "action": "HOLD",
                    "reason": (
                        f"Anti-chase BUY guard: RSI={rsi:.2f}, price={current_price:.2f} above "
                        f"short-mid={short_midpoint:.2f} without bullish breakout"
                    )
                }

        # Winrate gate: enforce confluence with transparent quality diagnostics.
        quality_snapshot = self._setup_quality_snapshot(decision.get('action'), decision, market_data)
        quality_score = int(quality_snapshot.get('score', 0))
        min_quality = int(quality_snapshot.get('min_required', QUALITY_GATE_BASE))

        if not FORCE_TRADES and quality_snapshot.get('hard_block'):
            return {
                "action": "HOLD",
                "reason": quality_snapshot.get('hard_reason') or 'Hard quality block',
                "quality": quality_snapshot
            }

        if quality_score < min_quality:
            logger.info(
                f"Quality gate blocked {decision.get('action')}: score={quality_score} min={min_quality} "
                f"flags={quality_snapshot.get('flags')}"
            )
            return {
                "action": "HOLD",
                "reason": (
                    f"Quality gate blocked {decision.get('action')} with score={quality_score} "
                    f"below min={min_quality}"
                ),
                "quality": quality_snapshot
            }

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

        geometry_distorted = False
        distortion_reasons = []

        # Clamp unreasonable XAU pip suggestions so bad AI output doesn't create extreme stops.
        if is_xau:
            if isinstance(suggested_sl_pips, (int, float)):
                if suggested_sl_pips < 10 or suggested_sl_pips > 100:
                    logger.warning(f"Clamping XAU suggested stop loss pips from {suggested_sl_pips} to 30")
                    geometry_distorted = True
                    distortion_reasons.append('sl_clamped')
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
                    geometry_distorted = True
                    distortion_reasons.append('tp_clamped')
                    suggested_tp_pips = 20
                elif suggested_tp_pips > tp_cap:
                    logger.warning(
                        f"Clamping XAU suggested take profit pips from {suggested_tp_pips} to {tp_cap} "
                        f"(style={trade_style}, structure={structure})"
                    )
                    geometry_distorted = True
                    distortion_reasons.append('tp_clamped')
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
        position_size = self.risk_manager.apply_martingale_multiplier(position_size)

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
            sr_stop_cap = max(
                float(atr) * (2.2 if is_scalp_profile else LOGIC_SR_STOP_MAX_ATR_MULTIPLIER),
                (35 if is_scalp_profile else LOGIC_SR_STOP_MAX_DISTANCE_PIPS) * pip_size
            )
            if action == 'BUY' and isinstance(current_support, (int, float)) and current_support < current_price:
                support_stop_distance = current_price - (float(current_support) - sr_buffer)
                if support_stop_distance > stop_distance:
                    if support_stop_distance <= sr_stop_cap:
                        stop_distance = support_stop_distance
                        logger.info(f"BUY stop widened to sit below support by buffer: {stop_distance / pip_size:.1f} pips")
                    else:
                        logger.warning(
                            f"Skipping far BUY support anchor ({support_stop_distance / pip_size:.1f} pips) "
                            f"> cap ({sr_stop_cap / pip_size:.1f} pips)"
                        )
            if action == 'SELL' and isinstance(current_resistance, (int, float)) and current_resistance > current_price:
                resistance_stop_distance = (float(current_resistance) + sr_buffer) - current_price
                if resistance_stop_distance > stop_distance:
                    if resistance_stop_distance <= sr_stop_cap:
                        stop_distance = resistance_stop_distance
                        logger.info(f"SELL stop widened to sit above resistance by buffer: {stop_distance / pip_size:.1f} pips")
                    else:
                        logger.warning(
                            f"Skipping far SELL resistance anchor ({resistance_stop_distance / pip_size:.1f} pips) "
                            f"> cap ({sr_stop_cap / pip_size:.1f} pips)"
                        )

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
            "quality": quality_snapshot,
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
                        f"XAU LIMIT entry too far from market ({gap / pip_size:.1f} pips) - rejecting immediate entry"
                    )
                    return {
                        "action": "HOLD",
                        "reason": (
                            f"Entry rejected: LIMIT gap {gap / pip_size:.1f} pips exceeds max "
                            f"{XAU_MAX_LIMIT_ENTRY_GAP_PIPS:.1f} pips"
                        )
                    }

        if geometry_distorted and decision.get('action') in ('BUY', 'SELL') and not FORCE_TRADES:
            geometry_quality = self._setup_quality_snapshot(decision.get('action'), decision, market_data)
            quality_score = int(geometry_quality.get('score', 0))
            if quality_score < 3:
                logger.warning(
                    f"Rejecting distorted geometry trade: reasons={distortion_reasons} quality_score={quality_score}"
                )
                return {
                    "action": "HOLD",
                    "reason": (
                        f"Rejected distorted geometry ({','.join(distortion_reasons)}) "
                        f"with low structure score={quality_score}"
                    ),
                    "quality": geometry_quality
                }
            old_conf = int(decision.get('confidence', 0) or 0)
            decision['confidence'] = max(30, old_conf - 20)
            decision['reasoning'] = (
                f"{decision.get('reasoning', '')} | geometry distorted ({','.join(distortion_reasons)}) "
                f"confidence {old_conf}->{decision['confidence']}"
            ).strip(' |')

            # If distortion penalty drops confidence below threshold, block the trade.
            if decision['confidence'] < MIN_CONFIDENCE and not FORCE_TRADES:
                return {
                    "action": "HOLD",
                    "reason": (
                        f"Entry rejected after geometry penalty: confidence {decision['confidence']}% "
                        f"below threshold {MIN_CONFIDENCE}%"
                    )
                }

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
        martingale_position_size = self.risk_manager.apply_martingale_multiplier(base_position_size)
        position_size = min(martingale_position_size, max_volume_by_risk)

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

        if martingale_position_size > max_volume_by_risk:
            logger.info(
                f"Martingale clipped by risk cap: {martingale_position_size:.4f} -> {position_size:.4f} lots"
            )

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
    reset_daily_state_if_needed()
    refresh_daily_cap_state()

    ai_status = "connected" if client else "unavailable"
    probe_requested = HEALTH_AI_PROBE or str(request.args.get('probe', '0')).lower() in ('1', 'true', 'yes', 'on')

    if client and probe_requested:
        try:
            client.chat.completions.create(
                model=DEEPSEEK_MODEL,
                messages=[{"role": "user", "content": "Reply OK"}],
                max_tokens=5,
                timeout=min(AI_HTTP_TIMEOUT_SEC, 5),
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
        "daily_realized_pnl": round(float(trading_state.get('daily_realized_pnl', 0.0) or 0.0), 2),
        "daily_profit_cap": DAILY_PROFIT_CAP,
        "daily_loss_cap": DAILY_LOSS_CAP,
        "daily_cap_blocked": bool(trading_state.get('daily_cap_blocked')),
        "daily_cap_reason": trading_state.get('daily_cap_reason'),
        "min_confidence": MIN_CONFIDENCE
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

        # DIAGNOSTIC: Check what prices we're receiving
        if prices:
            logger.info(f"Raw prices received: {len(prices)} bars")
            logger.info(f"First bar (should be oldest): {prices[0]}")
            logger.info(f"Last bar (should be newest): {prices[-1]}")
            logger.info(f"Last bar close: {prices[-1][3]}")

        reset_daily_state_if_needed()
        refresh_daily_cap_state()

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
            if AI_FAILSAFE_HOLD:
                logger.info("AI parse failed; using fail-safe HOLD instead of rule fallback")
                decision = {
                    "action": "HOLD",
                    "confidence": 30,
                    "reasoning": "AI parse failed; fail-safe hold",
                    "risk_assessment": "high",
                    "suggested_risk_reward": 1.5,
                    "suggested_stop_loss_pips": XAU_FIXED_STOP_PIPS,
                    "suggested_take_profit_pips": XAU_FIXED_TP_PIPS
                }
            else:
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
            "trade_order": trade_order
        })

    except Exception as e:
        logger.error(f"Error in analyze_market: {e}", exc_info=True)
        return jsonify({"trade_order": {"action": "HOLD", "reason": f"Server error: {str(e)}"}})


@app.route('/api/trade_result', methods=['POST'])
def trade_result():
    try:
        reset_daily_state_if_needed()
        data = request.json or {}
        report_type = str(data.get('result', 'unknown')).lower()
        outcome = str(data.get('outcome', '')).lower()
        pattern = data.get('pattern')

        if outcome in ('loss', 'win'):
            trading_state['last_trade_outcome'] = outcome
            if outcome == 'loss':
                trading_state['consecutive_losses'] = trading_state.get('consecutive_losses', 0) + 1
                trading_state['last_loss_time'] = datetime.now().isoformat()
            else:
                trading_state['consecutive_losses'] = 0
                trading_state['last_loss_time'] = None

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

        pnl = data.get('pnl')
        pnl_value = None
        try:
            pnl_value = float(pnl)
        except (TypeError, ValueError):
            pnl_value = None

        if report_type == 'close' and pnl_value is not None:
            trading_state['daily_realized_pnl'] = float(trading_state.get('daily_realized_pnl', 0.0) or 0.0) + pnl_value

        cap_reason = refresh_daily_cap_state()

        hold_seconds = data.get('hold_seconds')
        close_price = data.get('close_price')
        logger.info(
            f"Trade result received: type={report_type} outcome={outcome} pnl={pnl_value if pnl_value is not None else pnl} hold={hold_seconds}s close={close_price} "
            f"| daily_realized_pnl={trading_state.get('daily_realized_pnl', 0.0):.2f} "
            f"| daily_cap_reason={cap_reason} "
            f"| consecutive_losses={trading_state['consecutive_losses']} "
            f"| pattern_weight={pattern_scores.get(pattern, 0) if pattern else 'N/A'} "
            f"| chart_style_scores={chart_style_scores}"
        )
        return jsonify({
            "status": "received",
            "report_type": report_type,
            "accepted_outcome": outcome in ('loss', 'win', 'breakeven'),
            "consecutive_losses": trading_state['consecutive_losses'],
            "daily_realized_pnl": round(float(trading_state.get('daily_realized_pnl', 0.0) or 0.0), 2),
            "daily_profit_cap": DAILY_PROFIT_CAP,
            "daily_loss_cap": DAILY_LOSS_CAP,
            "daily_cap_blocked": bool(trading_state.get('daily_cap_blocked')),
            "daily_cap_reason": trading_state.get('daily_cap_reason'),
            "pattern": pattern,
            "pattern_weight": pattern_scores.get(pattern, 0),
            "chart_style_scores": chart_style_scores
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
    app.run(host='0.0.0.0', port=SERVER_PORT, debug=False, threaded=True)
