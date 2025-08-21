# --- Adaptive Position Sizing & Portfolio Optimization ---
def calculate_position_size(balance, risk_per_trade, stop_loss_pct):
    """Example: Kelly criterion or volatility targeting."""
    # Kelly: f* = p - (1-p)/b, here use risk_per_trade as fraction
    return balance * risk_per_trade / max(stop_loss_pct, 0.01)

def optimize_portfolio(symbols, expected_returns, cov_matrix):
    """Stub: Use cvxpy or PyPortfolioOpt for optimal allocation."""
    # Example: return {symbol: weight for symbol, weight in zip(symbols, [0.1]*len(symbols))}
    return {symbol: 1.0/len(symbols) for symbol in symbols}
import numpy as np
import logging
from datetime import datetime, timedelta
import threading
from collections import defaultdict
import time

class RiskManager:
    def calculate_trailing_stop(self, entry_price, current_price, side, trailing_pct):
        """Calculate trailing stop price based on current price and trailing percent."""
        try:
            if side == 'BUY':
                trailing_stop = max(entry_price, current_price * (1 - trailing_pct / 100.0))
            else:
                trailing_stop = min(entry_price, current_price * (1 + trailing_pct / 100.0))
            return round(trailing_stop, 6)
        except Exception as e:
            logging.error(f"Error calculating trailing stop: {e}")
            return None

    def calculate_dynamic_take_profit(self, entry_price, current_price, side, base_tp_pct, dynamic_factor=1.0):
        """Calculate dynamic take-profit price based on market movement."""
        try:
            # Example: increase TP if price moves strongly in favor
            if side == 'BUY':
                move_pct = (current_price - entry_price) / entry_price * 100
                take_profit = entry_price * (1 + (base_tp_pct + dynamic_factor * move_pct) / 100.0)
            else:
                move_pct = (entry_price - current_price) / entry_price * 100
                take_profit = entry_price * (1 - (base_tp_pct + dynamic_factor * move_pct) / 100.0)
            return round(take_profit, 6)
        except Exception as e:
            logging.error(f"Error calculating dynamic take-profit: {e}")
            return None

    def close_partial_position(self, symbol, close_qty, close_price, exit_signal):
        """Close part of an open position."""
        with self._lock:
            if symbol in self.active_positions and self.active_positions[symbol]:
                pos = self.active_positions[symbol][0]
                if close_qty < pos['quantity']:
                    pos['quantity'] -= close_qty
                    closed = pos.copy()
                    closed['quantity'] = close_qty
                    closed['close_price'] = close_price
                    closed['exit_signal'] = exit_signal
                    closed['close_time'] = time.time()
                    self.position_history.append(closed)
                    logging.info(f"Partial position closed: {symbol} qty={close_qty}")
                else:
                    self.close_position_tracking(symbol, close_price, exit_signal)
    def __init__(self, config):
        self.max_loss_pct = config['max_loss_per_trade_pct']
        self.position_size_pct = config['position_size_pct']
        self.min_leverage = config['min_leverage']
        self.max_leverage = config['max_leverage']
        self.stop_loss_percent = config.get('stop_loss_percent', 5)
        self.take_profit_percent = config.get('take_profit_percent', 15)
        self.max_positions = config.get('max_positions', 3)
        self.cooldown_seconds = config.get('cooldown_seconds', 60)
        
        # Position tracking
        self.active_positions = defaultdict(list)  # symbol -> list of positions
        self.position_history = []
        # Thread-safety
        self._lock = threading.Lock()
        self._last_entry_times = {}
        
    def calculate_position_size(self, balance_usdt, current_price, leverage):
        """Calculate position size based on balance"""
        return (balance_usdt * self.max_position_pct) / current_price
    
    def should_enter(self, pred_accuracy, threshold):
        """Enhanced entry criteria with confidence bands"""
        try:
            # Add confidence bands for better decision making
            if pred_accuracy > threshold + 0.1:  # High confidence
                return True, "HIGH"
            elif pred_accuracy > threshold:  # Medium confidence
                return True, "MEDIUM"
            else:  # Low confidence
                return False, "LOW"
                
        except Exception as e:
            logging.error(f"Error in entry criteria: {e}")
            return False, "ERROR"
    
    def calculate_stop_loss_price(self, entry_price, side, stop_loss_pct):
        """Calculate stop-loss price"""
        try:
            if side == 'BUY':
                stop_loss = entry_price * (1 - stop_loss_pct / 100.0)
            else:  # SELL
                stop_loss = entry_price * (1 + stop_loss_pct / 100.0)
            
            return round(stop_loss, 6)
            
        except Exception as e:
            logging.error(f"Error calculating stop-loss: {e}")
            return None
    
    def calculate_take_profit_price(self, entry_price, side, take_profit_pct):
        """Calculate take-profit price"""
        try:
            if side == 'BUY':
                take_profit = entry_price * (1 + take_profit_pct / 100.0)
            else:  # SELL
                take_profit = entry_price * (1 - take_profit_pct / 100.0)
            
            return round(take_profit, 6)
            
        except Exception as e:
            logging.error(f"Error calculating take-profit: {e}")
            return None
    
    def should_stop_loss(self, entry_price, current_price, side):
        """Check if stop-loss should be triggered"""
        try:
            if side == 'BUY':
                loss_pct = (entry_price - current_price) / entry_price * 100
            else:  # SELL
                loss_pct = (current_price - entry_price) / entry_price * 100
                
            return loss_pct >= self.stop_loss_percent
            
        except Exception as e:
            logging.error(f"Error checking stop-loss: {e}")
            return False
    
    def should_take_profit(self, entry_price, current_price, side):
        """Check if take-profit should be triggered"""
        try:
            if side == 'BUY':
                profit_pct = (current_price - entry_price) / entry_price * 100
            else:  # SELL
                profit_pct = (entry_price - current_price) / entry_price * 100
                
            return profit_pct >= self.take_profit_percent
            
        except Exception as e:
            logging.error(f"Error checking take-profit: {e}")
            return False
    
    def add_position(self, symbol, side, entry_price, quantity, leverage, stop_loss, take_profit, bracket_orders):
        position = {
            'symbol': symbol,
            'side': side,
            'entry_price': entry_price,
            'quantity': quantity,
            'leverage': leverage,
            'stop_loss': stop_loss,
            'take_profit': take_profit,
            'bracket_orders': bracket_orders,
            'open_time': time.time()
        }
        with self._lock:
            self.active_positions[symbol].append(position)
            self.position_history.append(position)
            self._last_entry_times[symbol] = time.time()
        logging.info(f"Position added to tracking: {symbol} {side} {quantity}")
    
    def update_position(self, symbol, current_price):
        """Update position and check for exit signals"""
        try:
            with self._lock:
                if symbol not in self.active_positions or not self.active_positions[symbol]:
                    return None, None
                position = dict(self.active_positions[symbol][0])  # Check the first position in the list
            entry_price = position['entry_price']
            side = position['side']
            
            # Check stop-loss
            if self.should_stop_loss(entry_price, current_price, side):
                logging.info(f"Stop-loss triggered for {symbol} at {current_price}")
                return 'STOP_LOSS', position
            
            # Check take-profit
            if self.should_take_profit(entry_price, current_price, side):
                logging.info(f"Take-profit triggered for {symbol} at {current_price}")
                return 'TAKE_PROFIT', position
            
            return None, None
            
        except Exception as e:
            logging.error(f"Error updating position: {e}")
            return None, None
    
    def close_position_tracking(self, symbol, close_price, exit_signal):
        if symbol in self.active_positions and self.active_positions[symbol]:
            pos = self.active_positions[symbol].pop(0)
            pos['close_price'] = close_price
            pos['exit_signal'] = exit_signal
            pos['close_time'] = time.time()
            with self._lock:
                self.position_history.append(pos)
    
    def get_position_summary(self):
        """Get summary of all positions"""
        try:
            with self._lock:
                active_count = sum(len(positions) for positions in self.active_positions.values())
                total_pnl = sum([pos.get('pnl_pct', 0) for pos in self.position_history])
            
            return {
                'active_positions': active_count,
                'total_positions': len(self.position_history),
                'total_pnl_pct': total_pnl,
                'active_symbols': list(self.active_positions.keys())
            }
            
        except Exception as e:
            logging.error(f"Error getting position summary: {e}")
            return {}

    def can_open_new_position(self, symbol):
        """Check if we can open a new position considering max positions and duplicate symbols."""
        try:
            now = time.time()
            with self._lock:
                # Enforce max total positions
                if len(self.active_positions) >= self.max_positions:
                    return False, "MAX_POSITIONS"
                # Avoid duplicate symbol
                if symbol in self.active_positions and len(self.active_positions[symbol]) > 0:
                    return False, "ALREADY_OPEN"
                # Enforce cooldown
                last_time = self._last_entry_times.get(symbol, 0)
                if now - last_time < self.cooldown_seconds:
                    wait = int(self.cooldown_seconds - (now - last_time))
                    return False, f"COOLDOWN_ACTIVE ({wait}s left)"
            return True, "OK"
        except Exception as e:
            logging.error(f"Error in can_open_new_position: {e}")
            return False, "ERROR"
