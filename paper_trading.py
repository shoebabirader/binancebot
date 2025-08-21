import logging
import threading

class PaperBroker:
    def __init__(self, starting_usdt: float = 1000.0, fee_bps: float = 2.0):
        self.usdt = starting_usdt
        self.positions = {}  # symbol -> {side, qty, entry}
        self.fee = fee_bps / 10000.0
        self._lock = threading.Lock()

    def get_account_balance(self):
        return {'USDT': {'wallet_balance': self.usdt, 'available_balance': self.usdt, 'unrealized_pnl': 0}}

    def get_current_price(self, symbol):
        """Get current price for paper trading - uses last known price or simulated data"""
        try:
            # If position exists, use entry price as fallback
            if symbol in self.positions:
                return self.positions[symbol]['entry']
            
            # Import here to avoid circular imports
            try:
                from data_collector import DataCollector
                collector = DataCollector()
                klines = collector.get_klines(symbol, "5m", 1)
                if klines is not None and not klines.empty:
                    return float(klines.iloc[-1]['close'])
            except Exception:
                pass
            
            # Fallback to reasonable simulated price based on symbol
            symbol_prices = {
                'BTCUSDT': 45000.0,
                'ETHUSDT': 3000.0,
                'ADAUSDT': 0.45,
                'XRPUSDT': 0.50,
                'DOGEUSDT': 0.08,
                'LINKUSDT': 15.0,
                'DOTUSDT': 7.0,
                'SUIUSDT': 1.0,
                'API3USDT': 2.0,
                'AIOTUSDT': 0.1,
                '1000PEPEUSDT': 0.00001
            }
            return symbol_prices.get(symbol, 1.0)
            
        except Exception as e:
            logging.warning(f"Paper trading: Could not get price for {symbol}, using fallback: {e}")
            return 1.0

    def place_order_sim(self, symbol: str, side: str, quantity: float, price: float, confidence=None, stop_loss=None, take_profit=None, leverage=None):
        import csv, os
        from datetime import datetime
        cost = price * quantity
        fee = cost * self.fee
        if side == 'BUY':
            if self.usdt < cost + fee:
                logging.warning("Paper: insufficient USDT")
                return False
            self.usdt -= (cost + fee)
        # Track all info for position
        self.positions[symbol] = {
            'side': side,
            'qty': quantity,
            'entry': price,
            'confidence': confidence,
            'stop_loss': stop_loss,
            'take_profit': take_profit,
            'leverage': leverage,
            'entry_time': datetime.now(),
            'fee': fee
        }
        # Log entry to trades.csv
        csv_file = 'trades.csv'
        write_header = not os.path.exists(csv_file)
        row = [self.positions[symbol]['entry_time'], symbol, side, price, quantity, confidence, stop_loss, take_profit, leverage, '', '', '', '']
        try:
            with self._lock:
                with open(csv_file, mode='a', newline='') as f:
                    writer = csv.writer(f)
                    if write_header:
                        writer.writerow(['timestamp','symbol','signal','entry_price','amount','confidence','stop_loss','take_profit','leverage','exit_price','exit_time','pnl','fee'])
                    writer.writerow(row)
        except Exception as e:
            logging.error(f"Failed to write paper trade to CSV: {e}")
        return True

    def close_position_sim(self, symbol: str, price: float):
        import csv, os
        from datetime import datetime
        pos = self.positions.get(symbol)
        if not pos:
            return False
        qty = pos['qty']
        entry = pos['entry']
        confidence = pos.get('confidence')
        stop_loss = pos.get('stop_loss')
        take_profit = pos.get('take_profit')
        leverage = pos.get('leverage')
        entry_time = pos.get('entry_time')
        entry_fee = pos.get('fee', 0)
        exit_time = datetime.now()
        exit_fee = price * qty * self.fee
        total_fee = entry_fee + exit_fee
        if pos['side'] == 'BUY':
            pnl = (price - entry) * qty - total_fee
            self.usdt += (price * qty - exit_fee)
        else:
            pnl = (entry - price) * qty - total_fee
            self.usdt += (price * qty - exit_fee)  # simplistic
        # Log close to trades.csv (update last entry with exit info)
        csv_file = 'trades.csv'
        # Read all rows, update the last open for this symbol
        import pandas as pd
        try:
            with self._lock:
                df = pd.read_csv(csv_file)
                # Find last open row for this symbol and side
                mask = (df['symbol'] == symbol) & (df['signal'] == pos['side']) & (df['exit_price'].isna())
                idx = df[mask].last_valid_index()
                if idx is not None:
                    df.at[idx, 'exit_price'] = price
                    df.at[idx, 'exit_time'] = exit_time
                    df.at[idx, 'pnl'] = pnl
                    df.at[idx, 'fee'] = total_fee
                    df.to_csv(csv_file, index=False)
        except Exception as e:
            logging.error(f"Failed to update paper close to CSV: {e}")
        del self.positions[symbol]
        logging.info(f"Paper: closed {symbol} {pos['side']} PnL {pnl:.4f}")
        return True


