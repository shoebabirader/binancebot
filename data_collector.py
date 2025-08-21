import os
import json
import pandas as pd
import time
import socket
from binance.client import Client
from binance.exceptions import BinanceAPIException, BinanceOrderException
from dotenv import load_dotenv
import threading
import logging

load_dotenv('config/secrets.env')

class DataCollector:
    def __init__(self, config_path):
        with open(config_path) as f:
            config = json.load(f)
        self.symbols = config['symbols']
        self.interval = config['interval']
        self.client = Client(os.getenv('BINANCE_API_KEY'), os.getenv('BINANCE_API_SECRET'))
        self._lock = threading.Lock()
        
        # Enhanced rate limiting for concurrent requests
        self._last_request_time = {}  # Per-thread timing
        self._min_request_interval = 0.1  # 100ms between requests
        self._kline_request_interval = 0.15  # Optimized for concurrent processing
        
        # Data caching for efficiency
        self._cache = {}
        self._cache_expiry = {}
        self._cache_duration = 300  # 5 minutes cache
    
    def _rate_limit(self, endpoint_type='kline'):
        """Enhanced rate limiting for concurrent processing"""
        thread_id = threading.current_thread().ident
        min_interval = (
            self._kline_request_interval 
            if endpoint_type == 'kline' 
            else self._min_request_interval
        )
        
        current_time = time.time()
        last_request = self._last_request_time.get(thread_id, 0)
        time_since_last = current_time - last_request
        
        if time_since_last < min_interval:
            sleep_time = min_interval - time_since_last
            time.sleep(sleep_time)
        
        self._last_request_time[thread_id] = time.time()
        
    def _get_cache_key(self, symbol, limit=1000):
        """Generate cache key for data requests"""
        return f"{symbol}_{self.interval}_{limit}"
        
    def _is_cache_valid(self, cache_key):
        """Check if cached data is still valid"""
        if cache_key not in self._cache_expiry:
            return False
        return time.time() < self._cache_expiry[cache_key]
        
    def _cache_data(self, cache_key, data):
        """Cache data with expiry timestamp"""
        self._cache[cache_key] = data
        self._cache_expiry[cache_key] = time.time() + self._cache_duration

    def fetch_historical(self, symbol, limit=1000, max_retries=3):
        """
        Enhanced fetch with caching and concurrent processing optimization.
        Binance allows max 1000 klines per request for most intervals.
        """
        # Check cache first
        cache_key = self._get_cache_key(symbol, limit)
        if self._is_cache_valid(cache_key):
            print(f"Using cached data for {symbol}")
            return self._cache[cache_key].copy()
            
        self._rate_limit('kline')
        
        # Set socket timeout for API calls
        socket.setdefaulttimeout(30)
        
        for attempt in range(max_retries):
            try:
                # Use valid limit (max 1000 for most intervals)
                limit = min(limit, 1000)
                
                with self._lock:
                    klines = self.client.futures_klines(symbol=symbol, interval=self.interval, limit=limit)
                
                if not klines:
                    print(f"No data received for {symbol}")
                    return None
                    
                df = pd.DataFrame(klines, columns=[
                    "open_time","open","high","low","close","volume",
                    "close_time","quote_asset_volume","num_trades",
                    "taker_buy_base","taker_buy_quote","ignore"
                ])
                
                # Convert to numeric
                numeric_cols = ["open","high","low","close","volume"]
                df[numeric_cols] = df[numeric_cols].astype(float)
                
                # Convert time
                df['open_time'] = pd.to_datetime(df['open_time'], unit='ms')
                df.set_index('open_time', inplace=True)
                
                # Cache the result
                self._cache_data(cache_key, df.copy())
                
                print(f"Fetched {len(df)} data points for {symbol}")
                return df
                
            except (BinanceAPIException, BinanceOrderException) as e:
                logging.error(f"Binance API error for {symbol} (attempt {attempt + 1}): {e}")
                if attempt == max_retries - 1:
                    return None
                time.sleep(2 ** attempt)  # Exponential backoff
                
            except socket.timeout:
                logging.error(f"Network timeout for {symbol} (attempt {attempt + 1})")
                if attempt == max_retries - 1:
                    return None
                time.sleep(2 ** attempt)
                
            except ConnectionError as e:
                logging.error(f"Connection error for {symbol} (attempt {attempt + 1}): {e}")
                if attempt == max_retries - 1:
                    return None
                time.sleep(2 ** attempt)
                
            except Exception as e:
                logging.error(f"Unexpected error fetching data for {symbol} (attempt {attempt + 1}): {e}")
                if attempt == max_retries - 1:
                    return None
                time.sleep(2 ** attempt)

    def fetch_extended_history(self, symbol, target_samples=3000, max_retries=3):
        """
        Enhanced extended history fetch with caching for better performance.
        """
        # Check extended cache
        cache_key = self._get_cache_key(symbol, target_samples)
        if self._is_cache_valid(cache_key):
            print(f"Using cached extended data for {symbol}")
            return self._cache[cache_key].copy()
            
        socket.setdefaulttimeout(30)
        
        for attempt in range(max_retries):
            try:
                # Start with 1000 samples
                df = self.fetch_historical(symbol, limit=1000)
                
                if df is None:
                    return None
                    
                # If we need more data, make additional calls
                if len(df) < target_samples:
                    print(f"Fetching additional data for {symbol}...")
                    
                    # Get the earliest timestamp from current data
                    earliest_time = df.index[0]
                    
                    # Fetch more data before this timestamp
                    self._rate_limit('kline')
                    with self._lock:
                        additional_klines = self.client.futures_klines(
                            symbol=symbol, 
                            interval=self.interval, 
                            limit=1000,
                            endTime=int(earliest_time.timestamp() * 1000)
                        )
                    
                    if additional_klines:
                        # Convert additional data
                        additional_df = pd.DataFrame(additional_klines, columns=[
                            "open_time","open","high","low","close","volume",
                            "close_time","quote_asset_volume","num_trades",
                            "taker_buy_base","taker_buy_quote","ignore"
                        ])
                        
                        numeric_cols = ["open","high","low","close","volume"]
                        additional_df[numeric_cols] = additional_df[numeric_cols].astype(float)
                        additional_df['open_time'] = pd.to_datetime(additional_df['open_time'], unit='ms')
                        additional_df.set_index('open_time', inplace=True)
                        
                        # Combine dataframes
                        df = pd.concat([additional_df, df])
                        df = df.sort_index()
                        
                        print(f"Extended history: {len(df)} total data points for {symbol}")
                    
                # Cache the extended result
                self._cache_data(cache_key, df.copy())
                return df
                
            except (BinanceAPIException, BinanceOrderException) as e:
                logging.error(f"Binance API error in extended history for {symbol} (attempt {attempt + 1}): {e}")
                if attempt == max_retries - 1:
                    return None
                time.sleep(2 ** attempt)
                
            except socket.timeout:
                logging.error(f"Network timeout in extended history for {symbol} (attempt {attempt + 1})")
                if attempt == max_retries - 1:
                    return None
                time.sleep(2 ** attempt)
                
            except ConnectionError as e:
                logging.error(f"Connection error in extended history for {symbol} (attempt {attempt + 1}): {e}")
                if attempt == max_retries - 1:
                    return None
                time.sleep(2 ** attempt)
                
            except Exception as e:
                logging.error(f"Unexpected error in extended history for {symbol} (attempt {attempt + 1}): {e}")
                if attempt == max_retries - 1:
                    return None
                time.sleep(2 ** attempt)
