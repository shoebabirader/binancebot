# --- Automated Backtesting/Forward-Testing Report ---
def run_backtest(strategy, data):
    """Stub: Run historical simulation and collect metrics."""
    # Example: return {'sharpe': 1.2, 'sortino': 1.5, 'drawdown': 0.1, 'win_rate': 0.55, 'pnl': 1000}
    return {}

def generate_report(results):
    """Stub: Save and visualize backtest/forward-test results."""
    print("Backtest/Forward-test results:", results)
# --- Automated Model Retraining & Drift Detection ---
def should_retrain_model(last_trained, data):
    """Stub: Check if retraining is needed based on time or drift."""
    import datetime
    now = datetime.datetime.now()
    # Example: retrain every 7 days
    if (now - last_trained).days >= 7:
        return True
    # Add drift detection logic here
    return False

def retrain_model_if_needed(model, data, last_trained):
    if should_retrain_model(last_trained, data):
        print("Retraining model...")
        # Add retraining logic here
        last_trained = datetime.datetime.now()
    return model, last_trained
import os
import json
import pandas as pd
import numpy as np
import time
import warnings
import threading
import concurrent.futures
import pickle
import glob
from datetime import datetime, timedelta
from data_collector import DataCollector
from feature_engineering import engineer_features, prepare_training_data_enhanced
from ml_model import CryptoLSTM, SimpleTransformer, train_model_balanced, predict_model
from risk_manager import RiskManager
from binance_interface import BinanceInterface
from logger import log_error, log_info, log_warning, log_trade
from notifier import Notifier
from collections import defaultdict
from sklearn.metrics import f1_score, accuracy_score
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.ensemble import VotingClassifier

warnings.filterwarnings('ignore', category=RuntimeWarning)

def execute_trade(symbol, action, price, confidence, config, risk_manager, binance, notifier, order_type='MARKET', oco=False):
    mode = config.get('mode', 'paper')
    leverage = config.get('min_leverage', 3)
    position_size = 1  # Default, can be replaced by risk_manager logic
    # Advanced order management parameters
    dca_steps = config.get('dca_steps', 1)
    iceberg_size = config.get('iceberg_size', None)
    twap_steps = config.get('twap_steps', None)
    twap_interval = config.get('twap_interval', 5)  # seconds
    trailing_stop_pct = config.get('trailing_stop_pct', None)
    partial_exit_pct = config.get('partial_exit_pct', None)
    if mode == 'backtest':
        log_info(f"[BACKTEST] {action} {symbol} @ {price} | Conf: {confidence:.4f}")
        log_trade(symbol, action, price, position_size)
        return
    if mode == 'paper':
        log_info(f"[PAPER] {action} {symbol} @ {price} | Conf: {confidence:.4f}")
        log_trade(symbol, action, price, position_size)
        notifier.notify(f"Paper Trade: {symbol} {action}", f"Simulated trade at {price}")
        return
    if mode == 'live':
        try:
            allowed, reason = risk_manager.can_open_new_position(symbol)
            if not allowed:
                log_warning(f"Entry blocked for {symbol}: {reason}")
                notifier.notify(f"Trade Blocked: {symbol}", reason)
                return
            balances = binance.get_account_balance()
            usdt_balance = balances.get('USDT', {}).get('available_balance', 0)
            if usdt_balance < 10:
                log_warning(f"Insufficient balance: {usdt_balance} USDT")
                return
            position_size = risk_manager.calculate_position_size(usdt_balance, price, leverage)
            if position_size <= 0:
                log_warning(f"Position size too small: {position_size}")
                return
            # Trailing Stop Loss
            stop_loss = risk_manager.calculate_stop_loss(price, action)
            if trailing_stop_pct:
                stop_loss = risk_manager.calculate_trailing_stop(price, price, action, trailing_stop_pct)
            take_profit = risk_manager.calculate_take_profit(price, action)
            # Scaled Entry (DCA)
            if dca_steps > 1:
                step_size = position_size / dca_steps
                for i in range(dca_steps):
                    order_result = binance.place_futures_order(
                        symbol=symbol,
                        side=action,
                        quantity=step_size,
                        price=price if order_type == 'LIMIT' else None,
                        order_type=order_type,
                        leverage=leverage,
                        stop_loss=stop_loss,
                        take_profit=take_profit,
                        oco=oco
                    )
                    log_info(f"[LIVE] DCA Step {i+1}/{dca_steps} Order: {order_result}")
                    time.sleep(1)
                risk_manager.add_position(symbol, action, price, position_size, leverage)
                notifier.notify(f"Live Trade: {symbol} {action}", f"DCA entry at {price}")
                log_trade(symbol, action, price, position_size)
                return
            # Iceberg Orders
            if iceberg_size and position_size > iceberg_size:
                chunks = int(np.ceil(position_size / iceberg_size))
                for i in range(chunks):
                    chunk_size = min(iceberg_size, position_size - i * iceberg_size)
                    order_result = binance.place_futures_order(
                        symbol=symbol,
                        side=action,
                        quantity=chunk_size,
                        price=price if order_type == 'LIMIT' else None,
                        order_type=order_type,
                        leverage=leverage,
                        stop_loss=stop_loss,
                        take_profit=take_profit,
                        oco=oco
                    )
                    log_info(f"[LIVE] Iceberg Chunk {i+1}/{chunks} Order: {order_result}")
                    time.sleep(1)
                risk_manager.add_position(symbol, action, price, position_size, leverage)
                notifier.notify(f"Live Trade: {symbol} {action}", f"Iceberg entry at {price}")
                log_trade(symbol, action, price, position_size)
                return
            # TWAP Orders
            if twap_steps and twap_steps > 1:
                twap_size = position_size / twap_steps
                for i in range(twap_steps):
                    order_result = binance.place_futures_order(
                        symbol=symbol,
                        side=action,
                        quantity=twap_size,
                        price=price if order_type == 'LIMIT' else None,
                        order_type=order_type,
                        leverage=leverage,
                        stop_loss=stop_loss,
                        take_profit=take_profit,
                        oco=oco
                    )
                    log_info(f"[LIVE] TWAP Step {i+1}/{twap_steps} Order: {order_result}")
                    time.sleep(twap_interval)
                risk_manager.add_position(symbol, action, price, position_size, leverage)
                notifier.notify(f"Live Trade: {symbol} {action}", f"TWAP entry at {price}")
                log_trade(symbol, action, price, position_size)
                return
            # Standard/Bracket/OCO Order
            order_result = binance.place_futures_order(
                symbol=symbol,
                side=action,
                quantity=position_size,
                price=price if order_type == 'LIMIT' else None,
                order_type=order_type,
                leverage=leverage,
                stop_loss=stop_loss,
                take_profit=take_profit,
                oco=oco
            )
            if order_result:
                log_info(f"[LIVE] Order placed: {order_result}")
                log_trade(symbol, action, price, position_size)
                notifier.notify(f"Live Trade: {symbol} {action}", f"Order placed at {price}")
                risk_manager.add_position(symbol, action, price, position_size, leverage)
                # Partial Position Management (scale out)
                if partial_exit_pct and partial_exit_pct < 1.0:
                    close_qty = position_size * partial_exit_pct
                    close_price = price  # Could use updated price
                    risk_manager.close_partial_position(symbol, close_qty, close_price, exit_signal="SCALE_OUT")
                    log_info(f"[LIVE] Partial position closed: {close_qty} at {close_price}")
            else:
                log_error(f"Failed to place order for {symbol}")
        except Exception as e:
            log_error(f"Error executing live trade for {symbol}: {e}")
            notifier.notify(f"Trade Error: {symbol}", str(e))
        return

def calculate_pnl(trades, prices):
    """
    FIXED: Calculate P&L for futures trading with LONG/SHORT positions
    """
    realized_pnl = 0.0
    open_positions = defaultdict(list)
    for trade in trades:
        symbol, action, price, amount = trade['symbol'], trade['action'], trade['price'], trade['amount']
        if action == 'LONG':
            open_positions[symbol].append({'side': 'LONG', 'price': price, 'amount': amount})
        elif action == 'SHORT':
            open_positions[symbol].append({'side': 'SHORT', 'price': price, 'amount': amount})
        # Note: In real implementation, positions should be closed explicitly
    
    # Calculate unrealized P&L for open positions
    unrealized_pnl = 0.0
    for symbol, positions in open_positions.items():
        last_price = prices.get(symbol, positions[-1]['price'])
        for pos in positions:
            entry_price = pos['price']
            amount = pos['amount']
            if pos['side'] == 'LONG':
                # For LONG: profit when price goes up
                unrealized_pnl += (last_price - entry_price) * amount
            elif pos['side'] == 'SHORT':
                # For SHORT: profit when price goes down
                unrealized_pnl += (entry_price - last_price) * amount
    
    return realized_pnl, unrealized_pnl

def main():
    config_path = 'config/trading_config.json'
    with open(config_path, 'r') as f:
        config = json.load(f)

    lookback = config.get('lookback', 30)
    epochs = config.get('epochs', 100)
    batch_size = config.get('batch_size', 32)
    learning_rate = config.get('learning_rate', 0.001)
    mode = config.get('mode', 'paper')

    binance = BinanceInterface()
    data_collector = DataCollector(config_path)
    risk_manager = RiskManager(config)
    notifier = Notifier(config.get('notifier', {}))
    total_trades = 0
    trades = []
    prices = {}

    # Fetch and show current Binance account balance
    print("\n--- Binance Account Balance ---")
    try:
        balances = binance.get_account_balance()
        for asset, info in balances.items():
            print(f"{asset}: Wallet={info['wallet_balance']:.2f}, Available={info['available_balance']:.2f}, UnrealizedPnL={info['unrealized_pnl']:.2f}")
    except Exception as e:
        print(f"Error fetching account balance: {e}")

    print(f"\n🚀 Starting trading bot in {mode.upper()} mode")
    print(f"📈 Processing {len(config['symbols'])} symbols concurrently...")

    def process_symbol(symbol):
        print(f"--- Processing {symbol} ---")
        try:
            # Fetch extended historical data for better training
            data = data_collector.fetch_extended_history(symbol, target_samples=2000)
            print(f"Fetched {len(data)} data points for {symbol}")
            if data is None or len(data) < lookback + 100:
                log_warning(f"Insufficient data for {symbol}, skipping...")
                return None
            print(f"Data loaded: {len(data)} samples for {symbol}")
            data = engineer_features(data)
            feature_columns = [col for col in data.columns if col not in ['timestamp', 'open', 'high', 'low', 'close', 'volume']]
            X, y = prepare_training_data_enhanced(data, feature_columns, lookback, target_horizon=5)
            print(f"Training {symbol}, X shape: {X.shape}, y shape: {y.shape}")
            # Basic guards to avoid downstream shape errors
            if X.size == 0 or y.size == 0 or X.ndim != 3 or X.shape[1] != lookback or X.shape[2] == 0:
                log_warning(f"Invalid training data for {symbol}, skipping. X.shape={X.shape}, y.shape={y.shape}")
                return None
            # Print target distribution
            unique, counts = np.unique(y, return_counts=True)
            print(f"Target distribution for {symbol}: {dict(zip(unique, counts))}")
            if len(np.unique(y)) < 2:
                log_warning(f"Only one class present for {symbol}, skipping...")
                return None
            # Feature selection: top 20 features for tabular models only
            from sklearn.feature_selection import SelectKBest, f_classif, VarianceThreshold
            X_flat = X.reshape(X.shape[0], -1)
            # Remove constant features to avoid warnings and ill-posed stats
            vt = VarianceThreshold(threshold=0.0)
            X_var = vt.fit_transform(X_flat)
            if X_var.shape[1] == 0:
                log_warning(f"All flattened features are constant for {symbol}, skipping...")
                return None
            k = min(20, X_var.shape[1])
            selector = SelectKBest(f_classif, k=k)
            X_selected_tabular = selector.fit_transform(X_var, y)
            print(f"Selected top {X_selected_tabular.shape[1]} features for tabular ML")
            # Stratified train/val split for tabular models
            from sklearn.model_selection import train_test_split
            X_train_tab, X_val_tab, y_train_tab, y_val_tab = train_test_split(X_selected_tabular, y, test_size=0.2, stratify=y, random_state=42)
            print(f"Train samples (tabular): {len(y_train_tab)}, Val samples: {len(y_val_tab)}")
            # For deep models, use original sequence features
            X_train_seq, X_val_seq, y_train_seq, y_val_seq = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
            print(f"Train samples (deep): {len(y_train_seq)}, Val samples: {len(y_val_seq)}")
            # Baseline comparison: Logistic Regression (scaled)
            from sklearn.linear_model import LogisticRegression
            from sklearn.preprocessing import StandardScaler
            from sklearn.pipeline import make_pipeline
            baseline = make_pipeline(StandardScaler(with_mean=True), LogisticRegression(max_iter=1000))
            baseline.fit(X_train_tab, y_train_tab)
            y_pred_base = baseline.predict(X_val_tab)
            f1_base = f1_score(y_val_tab, y_pred_base, average='macro')
            acc_base = accuracy_score(y_val_tab, y_pred_base)
            print(f"Baseline LogisticRegression: Val Acc: {acc_base:.3f}, Val F1: {f1_base:.3f}")

            # Advanced ML: Ensemble Models (Random Forest, XGBoost, LightGBM)
            try:
                from sklearn.ensemble import RandomForestClassifier
                rf = RandomForestClassifier(n_estimators=100)
                rf.fit(X_train_tab, y_train_tab)
                y_pred_rf = rf.predict(X_val_tab)
                print(f"RandomForest: Val Acc: {accuracy_score(y_val_tab, y_pred_rf):.3f}, Val F1: {f1_score(y_val_tab, y_pred_rf, average='macro'):.3f}")
            except Exception:
                print("RandomForest not available.")
            try:
                from xgboost import XGBClassifier
                xgb = XGBClassifier(tree_method='hist', use_label_encoder=False, eval_metric='mlogloss')
                xgb.fit(X_train_tab, y_train_tab)
                y_pred_xgb = xgb.predict(X_val_tab)
                print(f"XGBoost: Val Acc: {accuracy_score(y_val_tab, y_pred_xgb):.3f}, Val F1: {f1_score(y_val_tab, y_pred_xgb, average='macro'):.3f}")
            except Exception:
                print("XGBoost not available.")
            try:
                from lightgbm import LGBMClassifier
                lgbm = LGBMClassifier()
                lgbm.fit(X_train_tab, y_train_tab)
                y_pred_lgbm = lgbm.predict(X_val_tab)
                print(f"LightGBM: Val Acc: {accuracy_score(y_val_tab, y_pred_lgbm):.3f}, Val F1: {f1_score(y_val_tab, y_pred_lgbm, average='macro'):.3f}")
            except Exception:
                print("LightGBM not available.")

            # Hyperparameter Optimization (Optuna)
            try:
                import optuna
                def objective(trial):
                    n_estimators = trial.suggest_int('n_estimators', 50, 200)
                    max_depth = trial.suggest_int('max_depth', 3, 10)
                    clf = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth)
                    clf.fit(X_train_tab, y_train_tab)
                    y_pred = clf.predict(X_val_tab)
                    return f1_score(y_val_tab, y_pred, average='macro')
                study = optuna.create_study(direction='maximize')
                study.optimize(objective, n_trials=10)
                print(f"Optuna best params: {study.best_params}")
            except Exception:
                print("Optuna not available.")

            # Feature Importance Analysis (SHAP)
            try:
                import shap
                explainer = shap.Explainer(rf, X_train_tab)
                shap_values = explainer(X_val_tab)
                print(f"SHAP feature importances: {np.mean(np.abs(shap_values.values), axis=0)}")
            except Exception:
                print("SHAP not available.")

            # Online Learning (partial_fit for supported models)
            try:
                from sklearn.linear_model import SGDClassifier
                online = SGDClassifier(max_iter=1000)
                online.partial_fit(X_train_tab, y_train_tab, classes=np.unique(y_train_tab))
                online.partial_fit(X_val_tab, y_val_tab)
                print("Online learning updated model.")
            except Exception:
                print("Online learning not available.")

            # Transfer Learning (pre-trained model loading for LSTM/Transformer)
            # Placeholder: load weights if available
            # Example: lstm_model.load_state_dict(torch.load('pretrained_lstm.pth'))

            # Market Regime Detection (bull/bear/sideways)
            regime = 'sideways'
            price_series = data['close'].values
            if len(price_series) > 30:
                returns = np.diff(price_series)
                if np.mean(returns[-30:]) > 0.01:
                    regime = 'bull'
                elif np.mean(returns[-30:]) < -0.01:
                    regime = 'bear'
            print(f"Market regime detected: {regime}")

            # Train LSTM and Transformer on selected features
            # Robust shape check for deep models
            if (
                X_train_seq.ndim == 3 and
                X_val_seq.ndim == 3 and
                X_train_seq.shape[1] == lookback and
                X_val_seq.shape[1] == lookback and
                X_train_seq.shape[2] > 0 and
                X_val_seq.shape[2] > 0
            ):
                deep_feature_dim = X_train_seq.shape[2]
                try:
                    lstm_model = CryptoLSTM(input_dim=deep_feature_dim, hidden_dim=64, output_dim=3)
                    lstm_model = train_model_balanced(lstm_model, X_train_seq, y_train_seq, epochs=epochs, batch_size=batch_size, lr=learning_rate)
                    y_pred_lstm = []
                    for i in range(len(X_val_seq)):
                        y_pred_lstm.append(np.argmax(predict_model(lstm_model, X_val_seq[i:i+1])))
                    f1_lstm = f1_score(y_val_seq, y_pred_lstm, average='macro')
                    acc_lstm = accuracy_score(y_val_seq, y_pred_lstm)
                    print(f"LSTM: Val Acc: {acc_lstm:.3f}, Val F1: {f1_lstm:.3f}")
                    transformer_model = SimpleTransformer(input_dim=deep_feature_dim, d_model=64, nhead=8, num_layers=2, output_dim=3)
                    transformer_model = train_model_balanced(transformer_model, X_train_seq, y_train_seq, epochs=epochs, batch_size=batch_size, lr=learning_rate)
                    y_pred_trans = []
                    for i in range(len(X_val_seq)):
                        y_pred_trans.append(np.argmax(predict_model(transformer_model, X_val_seq[i:i+1])))
                    f1_trans = f1_score(y_val_seq, y_pred_trans, average='macro')
                    acc_trans = accuracy_score(y_val_seq, y_pred_trans)
                    print(f"Transformer: Val Acc: {acc_trans:.3f}, Val F1: {f1_trans:.3f}")
                    # Use ensemble prediction for trading
                    pred_lstm = predict_model(lstm_model, X_val_seq[-1:])
                    pred_transformer = predict_model(transformer_model, X_val_seq[-1:])
                    ensemble_pred = (pred_lstm + pred_transformer) / 2
                    action_map = {0: "SELL", 1: "HOLD", 2: "BUY"}
                    action = action_map[np.argmax(ensemble_pred)]
                    price = data['close'].iloc[-1]
                    prices[symbol] = price
                    print(f"{symbol}: {action} | Ensemble Prediction: {ensemble_pred}")
                    # Advanced order type selection
                    order_type = config.get('order_type', 'MARKET')
                    oco = config.get('oco', False)
                    execute_trade(symbol, action, price, float(np.max(ensemble_pred)), config, risk_manager, binance, notifier, order_type=order_type, oco=oco)
                    trades.append({'symbol': symbol, 'action': action, 'price': price, 'amount': 1})
                    return True
                except Exception as e:
                    log_error(f"Deep model error for {symbol}: {e}")
                    print(f"Deep model error for {symbol}: {e}")
            else:
                print(f"Skipping deep models for {symbol}: incompatible shape: X_train_seq.shape={getattr(X_train_seq, 'shape', None)}, X_val_seq.shape={getattr(X_val_seq, 'shape', None)}")
            # Tabular/ensemble models still run above
            return True
        except Exception as e:
            log_error(f"Error processing {symbol}: {e}")
            return None

    # Use ThreadPoolExecutor for concurrent symbol processing
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        future_to_symbol = {executor.submit(process_symbol, symbol): symbol for symbol in config['symbols']}
        for future in concurrent.futures.as_completed(future_to_symbol):
            symbol = future_to_symbol[future]
            try:
                result = future.result()
                if result:
                    total_trades += 1
                else:
                    print(f"❌ {symbol}: Processing failed")
            except Exception as e:
                log_error(f"Error in concurrent processing for {symbol}: {e}")
                print(f"❌ {symbol}: {str(e)}")

    realized_pnl, unrealized_pnl = calculate_pnl(trades, prices)
    print("\n✅ Bot processing complete!")
    print("📊 Position Summary:")
    print(f"Total trades: {total_trades}")
    print(f"Realized P&L: {realized_pnl:.2f}")
    print(f"Unrealized P&L: {unrealized_pnl:.2f}")

if __name__ == "__main__":
    main()