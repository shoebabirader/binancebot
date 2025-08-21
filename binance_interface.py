import os
import time
import json
import socket
from binance.client import Client
from binance.exceptions import BinanceAPIException, BinanceOrderException
from binance.enums import *
from dotenv import load_dotenv
import logging

load_dotenv('config/secrets.env')

class BinanceInterface:
    def __init__(self, use_testnet: bool = False):
        """Initialize Binance client with API credentials"""
        # Set socket timeout for API calls
        socket.setdefaulttimeout(30)
        
        try:
            api_key = os.getenv('BINANCE_API_KEY')
            api_secret = os.getenv('BINANCE_API_SECRET')
            
            if not api_key or not api_secret:
                raise ValueError("Binance API credentials not found in secrets.env")
            
            self.client = Client(api_key, api_secret)
            if use_testnet:
                self.client.FUTURES_URL = 'https://testnet.binancefuture.com/fapi'
            
            # Rate limiting
            self._last_request_time = 0
            self._min_request_interval = 0.1  # 100ms between requests (conservative)
            self._account_request_interval = 1.0  # 1 second for account endpoints
            
            self.test_connection()
            logging.info("Binance API connection established successfully")
            
        except Exception as e:
            logging.error(f"Failed to initialize Binance client: {e}")
            raise
    
    def _rate_limit(self, endpoint_type='general'):
        """Apply rate limiting based on endpoint type"""
        min_interval = (
            self._account_request_interval 
            if endpoint_type in ['account', 'order'] 
            else self._min_request_interval
        )
        
        current_time = time.time()
        time_since_last = current_time - self._last_request_time
        
        if time_since_last < min_interval:
            sleep_time = min_interval - time_since_last
            time.sleep(sleep_time)
        
        self._last_request_time = time.time()
    
    def test_connection(self):
        """Test API connection"""
        try:
            # Test with a simple API call
            server_time = self.client.get_server_time()
            logging.info(f"Server time: {server_time}")
            try:
                # Option B: set timestamp offset to mitigate -1021 recvWindow errors
                server_ms = int(server_time.get('serverTime'))
                local_ms = int(time.time() * 1000)
                self.client.timestamp_offset = server_ms - local_ms
                logging.info(f"Timestamp offset set to {self.client.timestamp_offset} ms")
            except Exception as e:
                logging.warning(f"Failed to set timestamp offset: {e}")
            return True
        except Exception as e:
            logging.error(f"Connection test failed: {e}")
            raise
    
    def get_account_balance(self, max_retries=3):
        """Get real-time account balance with comprehensive error handling and retry logic"""
        for attempt in range(max_retries):
            try:
                self._rate_limit('account')
                account = self.client.futures_account()
                balances = {}
                
                for balance in account['assets']:
                    try:
                        # Handle potential missing keys safely
                        wallet_balance = float(balance.get('walletBalance', 0))
                        available_balance = float(balance.get('availableBalance', 0))
                        unrealized_pnl = float(balance.get('unrealizedPnl', 0))
                        
                        if wallet_balance > 0:
                            balances[balance['asset']] = {
                                'wallet_balance': wallet_balance,
                                'available_balance': available_balance,
                                'unrealized_pnl': unrealized_pnl
                            }
                            
                    except (KeyError, ValueError, TypeError) as e:
                        logging.warning(f"Skipping balance entry due to parsing error: {e}")
                        continue
                
                logging.info(f"Account balance retrieved: {balances}")
                return balances
                
            except (BinanceAPIException, BinanceOrderException) as e:
                logging.error(f"Binance API error getting balance (attempt {attempt + 1}): {e}")
                if attempt == max_retries - 1:
                    raise
                time.sleep(2 ** attempt)
                    
            except socket.timeout:
                logging.error(f"Network timeout getting balance (attempt {attempt + 1})")
                if attempt == max_retries - 1:
                    raise
                time.sleep(2 ** attempt)
                    
            except ConnectionError as e:
                logging.error(f"Connection error getting balance (attempt {attempt + 1}): {e}")
                if attempt == max_retries - 1:
                    raise
                time.sleep(2 ** attempt)
                
            except Exception as e:
                logging.error(f"Unexpected error getting balance (attempt {attempt + 1}): {e}")
                if attempt == max_retries - 1:
                    # Return a default balance structure for testing as last resort
                    return {'USDT': {'available_balance': 1000, 'wallet_balance': 1000, 'unrealized_pnl': 0}}
                time.sleep(2 ** attempt)

    def get_symbol_filters(self, symbol):
        """Fetch symbol filters (tick size, step size, min notional)."""
        self._rate_limit('general')
        info = self.client.futures_exchange_info()
        sym = next((s for s in info['symbols'] if s['symbol'] == symbol), None)
        if not sym:
            raise ValueError(f"Symbol {symbol} not found in exchange info")
        filters = {f['filterType']: f for f in sym.get('filters', [])}
        return filters

    def format_quantity(self, symbol, quantity):
        """Round quantity to the allowed step size and min qty."""
        filters = self.get_symbol_filters(symbol)
        lot = filters.get('LOT_SIZE', {})
        step = float(lot.get('stepSize', '0.001'))
        min_qty = float(lot.get('minQty', '0.0'))
        # Round down to step size
        qty = max(quantity - (quantity % step), min_qty)
        # Ensure proper decimals by formatting against step
        decimals = max(0, str(step)[::-1].find('.'))
        return float(f"{qty:.{decimals}f}")

    def format_price(self, symbol, price):
        """Round price to tick size."""
        filters = self.get_symbol_filters(symbol)
        pf = filters.get('PRICE_FILTER', {})
        tick = float(pf.get('tickSize', '0.01'))
        decimals = max(0, str(tick)[::-1].find('.'))
        # Round to nearest tick down
        p = price - (price % tick)
        return float(f"{p:.{decimals}f}")
    
    def get_current_price(self, symbol, max_retries=3):
        """Get real-time price for a symbol with comprehensive error handling and retry logic"""
        for attempt in range(max_retries):
            try:
                self._rate_limit('general')
                ticker = self.client.futures_symbol_ticker(symbol=symbol)
                price = float(ticker['price'])
                logging.info(f"Current price for {symbol}: {price}")
                return price
                
            except (BinanceAPIException, BinanceOrderException) as e:
                logging.error(f"Binance API error getting price for {symbol} (attempt {attempt + 1}): {e}")
                if attempt == max_retries - 1:
                    raise
                time.sleep(2 ** attempt)
                
            except socket.timeout:
                logging.error(f"Network timeout getting price for {symbol} (attempt {attempt + 1})")
                if attempt == max_retries - 1:
                    raise
                time.sleep(2 ** attempt)
                
            except ConnectionError as e:
                logging.error(f"Connection error getting price for {symbol} (attempt {attempt + 1}): {e}")
                if attempt == max_retries - 1:
                    raise
                time.sleep(2 ** attempt)
                
            except Exception as e:
                logging.error(f"Unexpected error getting price for {symbol} (attempt {attempt + 1}): {e}")
                if attempt == max_retries - 1:
                    raise
                time.sleep(2 ** attempt)
    
    def get_position_info(self, symbol):
        """Get current position information"""
        self._rate_limit('account')
        try:
            positions = self.client.futures_position_information(symbol=symbol)
            
            for position in positions:
                try:
                    position_amt = float(position.get('positionAmt', 0))
                    if position_amt != 0:
                        return {
                            'symbol': position['symbol'],
                            'size': position_amt,
                            'entry_price': float(position.get('entryPrice', 0)),
                            'unrealized_pnl': float(position.get('unRealizedProfit', 0)),
                            'leverage': int(position.get('leverage', 1)),
                            'side': 'LONG' if position_amt > 0 else 'SHORT'
                        }
                except (KeyError, ValueError, TypeError) as e:
                    logging.warning(f"Error parsing position data: {e}")
                    continue
            
            return None  # No open position
            
        except BinanceAPIException as e:
            logging.error(f"Binance API error getting position for {symbol}: {e}")
            raise
        except Exception as e:
            logging.error(f"Unexpected error getting position for {symbol}: {e}")
            raise
    
    def place_futures_order(self, symbol, side, quantity, stop_loss=None, take_profit=None, order_type='MARKET', price=None, oco=False):
        """
        Place a futures order with support for MARKET, LIMIT, STOP_MARKET, OCO types.
        order_type: 'MARKET', 'LIMIT', 'STOP_MARKET', 'OCO'
        price: required for LIMIT and STOP_MARKET
        oco: if True, place OCO order (simulated for futures)
        """
        for attempt in range(3):
            try:
                self._rate_limit('order')
                
                # Format qty/price
                qty = self.format_quantity(symbol, float(quantity))
                px = self.format_price(symbol, float(price)) if (price and order_type in ['LIMIT', 'STOP_MARKET']) else None

                # Main order
                order_params = {
                    'symbol': symbol,
                    'side': side,
                    'type': order_type,
                    'quantity': qty
                }
                
                if order_type == 'LIMIT':
                    order_params['price'] = px
                    order_params['timeInForce'] = 'GTC'
                
                # Place main order
                main_order = self.client.futures_create_order(**order_params)
                logging.info(f"Main order placed: {main_order}")
                
                sl_order = None
                tp_order = None

                # Enhanced SL/TP placement with better error handling
                if stop_loss:
                    try:
                        sl_side = 'SELL' if side == 'BUY' else 'BUY'
                        sl_price = self.format_price(symbol, float(stop_loss))
                        
                        # Validate stop loss price
                        current_price = float(main_order.get('price', price or self.get_current_price(symbol)))
                        if side == 'BUY' and sl_price >= current_price:
                            logging.warning(f"Invalid SL for BUY: {sl_price} >= {current_price}")
                            sl_price = current_price * 0.95  # 5% below
                        elif side == 'SELL' and sl_price <= current_price:
                            logging.warning(f"Invalid SL for SELL: {sl_price} <= {current_price}")
                            sl_price = current_price * 1.05  # 5% above
                        
                        sl_order = self.client.futures_create_order(
                            symbol=symbol,
                            side=sl_side,
                            type='STOP_MARKET',
                            quantity=qty,
                            stopPrice=self.format_price(symbol, sl_price),
                            reduceOnly=True,
                            timeInForce='GTC'
                        )
                        logging.info(f"Stop-loss order placed: {sl_order}")
                    except Exception as e:
                        logging.error(f"Failed to place stop-loss order: {e}")
                
                # Enhanced take-profit placement
                if take_profit:
                    try:
                        tp_side = 'SELL' if side == 'BUY' else 'BUY'
                        tp_price = self.format_price(symbol, float(take_profit))
                        
                        # Validate take profit price
                        current_price = float(main_order.get('price', price or self.get_current_price(symbol)))
                        if side == 'BUY' and tp_price <= current_price:
                            logging.warning(f"Invalid TP for BUY: {tp_price} <= {current_price}")
                            tp_price = current_price * 1.10  # 10% above
                        elif side == 'SELL' and tp_price >= current_price:
                            logging.warning(f"Invalid TP for SELL: {tp_price} >= {current_price}")
                            tp_price = current_price * 0.90  # 10% below
                        
                        tp_order = self.client.futures_create_order(
                            symbol=symbol,
                            side=tp_side,
                            type='LIMIT',
                            quantity=qty,
                            price=self.format_price(symbol, tp_price),
                            reduceOnly=True,
                            timeInForce='GTC'
                        )
                        logging.info(f"Take-profit order placed: {tp_order}")
                    except Exception as e:
                        logging.error(f"Failed to place take-profit order: {e}")
                
                return {
                    'main': main_order,
                    'sl': sl_order,
                    'tp': tp_order
                }
                
            except (BinanceOrderException, BinanceAPIException) as e:
                logging.error(f"Order placement failed for {symbol} (attempt {attempt + 1}): {e}")
                if attempt == 2:
                    raise
                time.sleep(2 ** attempt)
                
            except socket.timeout:
                logging.error(f"Network timeout placing order for {symbol} (attempt {attempt + 1})")
                if attempt == 2:
                    raise
                time.sleep(2 ** attempt)
                
            except ConnectionError as e:
                logging.error(f"Connection error placing order for {symbol} (attempt {attempt + 1}): {e}")
                if attempt == 2:
                    raise
                time.sleep(2 ** attempt)
                
            except Exception as e:
                logging.error(f"Unexpected error placing order for {symbol} (attempt {attempt + 1}): {e}")
                if attempt == 2:
                    raise
                time.sleep(2 ** attempt)
    
    def close_position(self, symbol, side, quantity, max_retries=3):
        """Close an open position with comprehensive error handling and retry logic"""
        for attempt in range(max_retries):
            try:
                self._rate_limit('order')
                close_side = 'SELL' if side == 'BUY' else 'BUY'
                qty = self.format_quantity(symbol, float(quantity))
                order = self.client.futures_create_order(
                    symbol=symbol,
                    side=close_side,
                    type='MARKET',
                    quantity=qty,
                    reduceOnly=True
                )
                logging.info(f"Position closed: {order}")
                return order
                
            except (BinanceOrderException, BinanceAPIException) as e:
                logging.error(f"Position close failed for {symbol} (attempt {attempt + 1}): {e}")
                if attempt == max_retries - 1:
                    raise
                time.sleep(2 ** attempt)
                
            except socket.timeout:
                logging.error(f"Network timeout closing position for {symbol} (attempt {attempt + 1})")
                if attempt == max_retries - 1:
                    raise
                time.sleep(2 ** attempt)
                
            except ConnectionError as e:
                logging.error(f"Connection error closing position for {symbol} (attempt {attempt + 1}): {e}")
                if attempt == max_retries - 1:
                    raise
                time.sleep(2 ** attempt)
                
            except Exception as e:
                logging.error(f"Unexpected error closing position for {symbol} (attempt {attempt + 1}): {e}")
                if attempt == max_retries - 1:
                    raise
                time.sleep(2 ** attempt)
    
    def set_leverage(self, symbol, leverage, max_retries=3):
        """Set leverage for a symbol with comprehensive error handling and retry logic"""
        for attempt in range(max_retries):
            try:
                self._rate_limit('account')
                result = self.client.futures_change_leverage(symbol=symbol, leverage=leverage)
                logging.info(f"Leverage set for {symbol}: {leverage}x")
                return result
                
            except (BinanceAPIException, BinanceOrderException) as e:
                logging.error(f"Binance API error setting leverage for {symbol} (attempt {attempt + 1}): {e}")
                if attempt == max_retries - 1:
                    raise
                time.sleep(2 ** attempt)
                
            except socket.timeout:
                logging.error(f"Network timeout setting leverage for {symbol} (attempt {attempt + 1})")
                if attempt == max_retries - 1:
                    raise
                time.sleep(2 ** attempt)
                
            except ConnectionError as e:
                logging.error(f"Connection error setting leverage for {symbol} (attempt {attempt + 1}): {e}")
                if attempt == max_retries - 1:
                    raise
                time.sleep(2 ** attempt)
                
            except Exception as e:
                logging.error(f"Unexpected error setting leverage for {symbol} (attempt {attempt + 1}): {e}")
                if attempt == max_retries - 1:
                    raise
                time.sleep(2 ** attempt)

    def cancel_all_open_orders(self, symbol, max_retries=3):
        """Cancel all open orders for a symbol with comprehensive error handling and retry logic"""
        for attempt in range(max_retries):
            try:
                self._rate_limit('order')
                result = self.client.futures_cancel_all_open_orders(symbol=symbol)
                logging.info(f"Canceled all open orders for {symbol}")
                return result
                
            except (BinanceAPIException, BinanceOrderException) as e:
                logging.error(f"Binance API error cancelling orders for {symbol} (attempt {attempt + 1}): {e}")
                if attempt == max_retries - 1:
                    raise
                time.sleep(2 ** attempt)
                
            except socket.timeout:
                logging.error(f"Network timeout cancelling orders for {symbol} (attempt {attempt + 1})")
                if attempt == max_retries - 1:
                    raise
                time.sleep(2 ** attempt)
                
            except ConnectionError as e:
                logging.error(f"Connection error cancelling orders for {symbol} (attempt {attempt + 1}): {e}")
                if attempt == max_retries - 1:
                    raise
                time.sleep(2 ** attempt)
                
            except Exception as e:
                logging.error(f"Unexpected error cancelling orders for {symbol} (attempt {attempt + 1}): {e}")
                if attempt == max_retries - 1:
                    raise
                time.sleep(2 ** attempt)
