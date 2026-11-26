"""
Stock Data Orchestrator Module

This is the main orchestration module for the stock data pipeline. It coordinates
all data fetching, processing, and database operations using a modular architecture.

Features:
    - Dynamic symbol fetching from multiple indices (C25, S&P 500, DAX40, etc.)
    - Comprehensive error handling with blacklist management
    - TTM (Trailing Twelve Months) financial data with annual fallback
    - Technical indicators calculation
    - Parallel processing support (optional)
    - Incremental updates for existing data
    - Database upsert operations to handle duplicates

Usage:
    python stock_orchestrator.py                   # Run full pipeline
    python stock_orchestrator.py --indices C25     # Specific index
    python stock_orchestrator.py --ticker AAPL     # Single ticker
    python stock_orchestrator.py --update-only     # Only update existing

Author: Stock Portfolio Builder
Last Modified: 2026
"""
import os
import sys
import io
import json
import time
import datetime
import argparse
import traceback
import threading
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional, Tuple, Set
from dateutil.relativedelta import relativedelta
from sqlalchemy import text as sa_text
import pandas as pd
import numpy as np
import yfinance as yf

logger = logging.getLogger(__name__)

# Per-thread log buffer used by parallel workers so ticker output stays atomic.
_thread_log_state = threading.local()


class _ThreadLocalStdout:
    """
    Thread-local stdout wrapper for parallel processing.

    When a thread sets a buffer via set_buffer(), all write calls from that
    thread go to the buffer instead of the real stdout. Other threads (without
    a buffer) write to the real stdout normally.

    Logging is handled separately by ``_ThreadBufferHandler`` so logger output
    from workers is captured into the same per-ticker buffer.
    """

    def __init__(self, original):
        self._original = original
        self._local = threading.local()

    def set_buffer(self, buffer):
        """Set a StringIO buffer for the current thread."""
        self._local.buffer = buffer

    def clear_buffer(self):
        """Remove the buffer for the current thread."""
        self._local.buffer = None

    def write(self, msg):
        buf = getattr(self._local, 'buffer', None)
        if buf is not None:
            buf.write(msg)
        else:
            self._original.write(msg)

    def flush(self):
        buf = getattr(self._local, 'buffer', None)
        if buf is not None:
            buf.flush()
        else:
            self._original.flush()

    def __getattr__(self, name):
        return getattr(self._original, name)


class _ThreadBufferHandler(logging.Handler):
    """Logging handler that respects the per-thread worker buffer."""

    def __init__(self, fallback_stream=None):
        super().__init__()
        self._fallback = fallback_stream or sys.__stdout__

    def emit(self, record):
        try:
            msg = self.format(record)
            buf = getattr(_thread_log_state, 'buffer', None)
            if buf is not None:
                buf.write(msg + self.terminator)
            else:
                self._fallback.write(msg + self.terminator)
                self._fallback.flush()
        except Exception:
            self.handleError(record)


def _set_thread_log_buffer(buffer):
    _thread_log_state.buffer = buffer


def _clear_thread_log_buffer():
    _thread_log_state.buffer = None


def configure_orchestrator_logging(level: int = logging.INFO) -> None:
    """Configure root logging once for CLI / programmatic runs."""
    root = logging.getLogger()
    root.setLevel(level)
    already = any(isinstance(h, _ThreadBufferHandler) for h in root.handlers)
    if not already:
        handler = _ThreadBufferHandler()
        handler.setLevel(level)
        handler.setFormatter(logging.Formatter(
            "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        ))
        root.addHandler(handler)
    else:
        for h in root.handlers:
            h.setLevel(level)

# Local imports
from dynamic_index_fetcher import (
    dynamic_fetch_index_data,
    DynamicIndexFetcher,
    INDEX_CONFIGS,
    MARKET_INDICES
)
from blacklist_manager import (
    BlacklistManager,
    get_blacklist_manager,
    is_blacklisted,
    blacklist_ticker,
    filter_blacklisted
)
from enhanced_financial_fetcher import (
    QuarterlyFinancialFetcher,
    fetch_quarterly_financial_data
)
from ttm_financial_calculator import (
    TTMFinancialCalculator,
    calculate_ratios_ttm_with_fallback,
    get_financial_data_with_ttm_preference
)
import fetch_secrets
import db_connectors
import db_interactions
from financial_data_utils import drop_all_null_columns
from technical_patterns import add_all_technical_patterns
from technical_indicators import relativize_price_level_features
from ticker_cleanup_utils import canonicalize_ticker

# Cache file to track when Wikipedia was last fetched
MONTHLY_FETCH_CACHE_FILE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "monthly_index_fetch_cache.json"
)


class StockDataOrchestrator:
    """
    Main orchestrator for the stock data pipeline.
    
    Handles the complete workflow of:
    1. Fetching stock symbols from indices
    2. Filtering blacklisted tickers
    3. Fetching and processing price data
    4. Calculating technical indicators
    5. Fetching financial data (quarterly/TTM preferred)
    6. Calculating financial ratios
    7. Exporting to database
    """

    # Default indices to fetch
    DEFAULT_INDICES = ['C25', 'SP500', 'DAX40', 'CAC40', 'FTSE100', 'AEX25', 'SMI', 'FTSEMIB', 'IBEX35', 'BEL20', 'ATX']

    # Error tracking for auto-blacklisting
    MAX_CONSECUTIVE_ERRORS = 3

    # Parallel processing defaults
    DEFAULT_MAX_WORKERS = 5  # Conservative to avoid API rate limits
    MAX_WORKERS_LIMIT = 10   # Upper limit to prevent overwhelming APIs

    def __init__(self, indices: List[str] = None, include_market_indices: bool = True):
        """
        Initialize the StockDataOrchestrator.
        
        Args:
            indices: List of index codes to fetch (e.g., ['C25', 'SP500'])
            include_market_indices: Whether to include market indices like ^VIX
        """
        self.indices = indices or self.DEFAULT_INDICES
        self.include_market_indices = include_market_indices

        # Initialize components
        self.blacklist = get_blacklist_manager()
        self.quarterly_fetcher = QuarterlyFinancialFetcher()
        self.ttm_calculator = TTMFinancialCalculator()
        self.index_fetcher = DynamicIndexFetcher()

        # Database connection
        self.db_con = None
        self._connect_database()

        # Tracking
        self.processed_tickers = set()
        self.failed_tickers = []  # List of (ticker, error_message) tuples
        self.error_counts = {}
        self.processing_stats = {
            'total': 0,
            'success': 0,
            'skipped': 0,
            'errors': 0,
            'blacklisted': 0
        }

        # Thread-safe lock for parallel processing
        self._stats_lock = threading.Lock()
        self._processed_lock = threading.Lock()
        self._print_lock = threading.Lock()

        # Monthly fetch tracking
        self._monthly_fetch_cache = self._load_monthly_fetch_cache()

    def _load_monthly_fetch_cache(self) -> Dict:
        """Load the monthly fetch cache from file."""
        if os.path.exists(MONTHLY_FETCH_CACHE_FILE):
            try:
                with open(MONTHLY_FETCH_CACHE_FILE, 'r') as f:
                    return json.load(f)
            except (json.JSONDecodeError, IOError):
                return {}
        return {}

    def _save_monthly_fetch_cache(self):
        """Save the monthly fetch cache to file."""
        try:
            with open(MONTHLY_FETCH_CACHE_FILE, 'w') as f:
                json.dump(self._monthly_fetch_cache, f, indent=2)
        except IOError as e:
            logger.warning("%s", f"Warning: Could not save monthly fetch cache: {e}")

    def _should_fetch_from_wikipedia(self) -> bool:
        """
        Determine if we should fetch fresh data from Wikipedia.
        
        Returns True if:
        - No cache exists
        - Last fetch was in a different month
        - Cache is corrupted or invalid
        """
        if not self._monthly_fetch_cache:
            return True

        last_fetch_str = self._monthly_fetch_cache.get('last_wikipedia_fetch')
        if not last_fetch_str:
            return True

        try:
            last_fetch = datetime.datetime.fromisoformat(last_fetch_str)
            now = datetime.datetime.now()

            # Check if same month and year
            if last_fetch.year == now.year and last_fetch.month == now.month:
                return False  # Already fetched this month
            return True  # New month, should fetch
        except (ValueError, TypeError):
            return True  # Invalid date format, fetch fresh

    def _update_wikipedia_fetch_timestamp(self):
        """Update the timestamp of last Wikipedia fetch."""
        self._monthly_fetch_cache['last_wikipedia_fetch'] = datetime.datetime.now().isoformat()
        self._monthly_fetch_cache['indices_fetched'] = self.indices
        self._save_monthly_fetch_cache()

    @staticmethod
    def _is_running_in_container() -> bool:
        """Best-effort runtime check for Docker/container environments."""
        return os.path.exists('/.dockerenv')

    def _probe_database_connection(self, db_engine):
        """Force a lightweight DB round-trip so startup status is accurate."""
        with db_engine.connect() as conn:
            conn.execute(sa_text("SELECT 1"))

    def _build_db_connection_hint(self, db_host: Optional[str], error_message: str) -> Optional[str]:
        """Return actionable troubleshooting guidance for common DB failures."""
        if not db_host:
            return "Set DB_HOST, DB_USER, DB_PASSWORD (or DB_PASS), and DB_NAME before running."

        lowered_error = (error_message or "").lower()
        if db_host == 'db' and not self._is_running_in_container() and 'getaddrinfo' in lowered_error:
            return (
                "DB_HOST=db resolves only inside docker compose networking. "
                "Use docker compose exec app python stock_orchestrator.py, "
                "or set DB_HOST=127.0.0.1 for host-local runs."
            )

        return None

    def _connect_database(self):
        """Establish database connection."""
        db_host = None
        try:
            db_host, db_user, db_pass, db_name = fetch_secrets.secret_import()
            missing_keys = []
            if not db_host:
                missing_keys.append('DB_HOST')
            if not db_user:
                missing_keys.append('DB_USER')
            if not db_pass:
                missing_keys.append('DB_PASSWORD/DB_PASS')
            if not db_name:
                missing_keys.append('DB_NAME')
            if missing_keys:
                raise ValueError(
                    "Missing required database settings: "
                    + ", ".join(missing_keys)
                )

            db_engine = db_connectors.pandas_mysql_connector(
                db_host, db_user, db_pass, db_name
            )
            self._probe_database_connection(db_engine)
            self.db_con = db_engine
            logger.info("%s", "✓ Database connection established")
        except Exception as e:
            logger.warning("%s", f"⚠️  Database connection failed: {e}")
            hint = self._build_db_connection_hint(db_host, str(e))
            if hint:
                logger.info("%s", f"   ↳ {hint}")
            self.db_con = None

    def _reconnect_database(self):
        """Re-establish database connection after a lost connection."""
        logger.info("%s", "   ↳ Reconnecting to database...")
        try:
            if self.db_con is not None:
                self.db_con.dispose()
        except Exception:
            pass
        self._connect_database()

    def get_symbols(self, use_cache: bool = True, force_wikipedia: bool = False) -> pd.DataFrame:
        """
        Fetch stock symbols from configured indices.
        
        Uses a monthly caching strategy:
        - First run of each month: Fetch fresh from Wikipedia
        - Rest of the month: Use database tickers only (faster)
        
        Args:
            use_cache: Whether to use cached index data (24h cache)
            force_wikipedia: Force Wikipedia fetch regardless of monthly cache
            
        Returns:
            DataFrame with Symbol, Index, Exchange columns
        """
        logger.info("%s", f"\n{'='*60}")
        logger.info("%s", f"Fetching symbols from indices: {', '.join(self.indices)}")
        logger.info("%s", f"{'='*60}")

        should_fetch_wikipedia = force_wikipedia or self._should_fetch_from_wikipedia()

        if should_fetch_wikipedia:
            logger.info("%s", "\n📡 Monthly Wikipedia fetch: Fetching fresh index constituents...")
            symbols_df = dynamic_fetch_index_data(
                indices=self.indices,
                include_market_indices=self.include_market_indices,
                use_cache=use_cache
            )

            # Detect tickers that disappeared from indices (possible renames/delistings)
            self._detect_ticker_changes(symbols_df)

            # Update the monthly fetch timestamp
            self._update_wikipedia_fetch_timestamp()
            logger.info("%s", f"   ✓ Wikipedia fetch complete, cached for this month")
        else:
            # Use database tickers instead of Wikipedia
            logger.info("%s", "\n📁 Using database tickers (Wikipedia already fetched this month)...")
            try:
                db_tickers = db_interactions.import_ticker_list()
                symbols_df = pd.DataFrame({
                    'Symbol': db_tickers,
                    'Index': 'Database',
                    'Exchange': 'various'
                })
                logger.info("%s", f"   ✓ Loaded {len(db_tickers)} tickers from database")

                # Add market indices if requested
                if self.include_market_indices:
                    market_indices_df = pd.DataFrame({
                        'Symbol': list(MARKET_INDICES.values()),
                        'Index': 'Market Index',
                        'Exchange': 'us'
                    })
                    symbols_df = pd.concat([symbols_df, market_indices_df], ignore_index=True)
                    symbols_df = symbols_df.drop_duplicates(subset=['Symbol'])

            except Exception as e:
                logger.warning("%s", f"   ⚠️  Could not load from database: {e}")
                logger.info("%s", "   → Falling back to Wikipedia fetch...")
                symbols_df = dynamic_fetch_index_data(
                    indices=self.indices,
                    include_market_indices=self.include_market_indices,
                    use_cache=use_cache
                )
                self._update_wikipedia_fetch_timestamp()

        # Filter blacklisted tickers
        valid_symbols, blacklisted = self.blacklist.filter_tickers(
            symbols_df['Symbol'].tolist()
        )

        symbols_df = symbols_df[symbols_df['Symbol'].isin(valid_symbols)]
        self.processing_stats['blacklisted'] = len(blacklisted)

        logger.info("%s", f"\n✓ Total symbols after filtering: {len(symbols_df)}")
        if blacklisted:
            logger.info("%s", f"  ↳ Filtered {len(blacklisted)} blacklisted tickers")

        return symbols_df

    def force_wikipedia_refresh(self):
        """
        Force a fresh Wikipedia fetch, clearing the monthly cache.
        
        Use this when you want to update index constituents mid-month.
        """
        self._monthly_fetch_cache = {}
        self._save_monthly_fetch_cache()
        logger.info("%s", "✓ Monthly cache cleared. Next run will fetch from Wikipedia.")

    def get_monthly_fetch_status(self) -> Dict:
        """
        Get information about the last Wikipedia fetch.
        
        Returns:
            Dictionary with last fetch date and status
        """
        if not self._monthly_fetch_cache:
            return {'status': 'never_fetched', 'last_fetch': None, 'will_fetch': True}

        last_fetch_str = self._monthly_fetch_cache.get('last_wikipedia_fetch')
        indices_fetched = self._monthly_fetch_cache.get('indices_fetched', [])

        try:
            last_fetch = datetime.datetime.fromisoformat(last_fetch_str)
            will_fetch = self._should_fetch_from_wikipedia()
            return {
                'status': 'cached',
                'last_fetch': last_fetch.strftime('%Y-%m-%d %H:%M:%S'),
                'last_fetch_month': last_fetch.strftime('%B %Y'),
                'indices_fetched': indices_fetched,
                'will_fetch_wikipedia': will_fetch
            }
        except (ValueError, TypeError):
            return {'status': 'invalid_cache', 'last_fetch': None, 'will_fetch': True}

    def _repair_legacy_tickers(self, tickers: List[str]) -> List[str]:
        """Canonicalize tickers and migrate obvious legacy aliases in the database."""
        repaired_tickers = []
        seen = set()

        for original_ticker in tickers:
            canonical_ticker = canonicalize_ticker(original_ticker)
            if not canonical_ticker:
                continue

            if canonical_ticker != original_ticker:
                logger.info("%s", f"   ↳ Legacy ticker detected: {original_ticker} → {canonical_ticker}")
                try:
                    migration = db_interactions.migrate_legacy_ticker(
                        original_ticker,
                        canonical_ticker,
                        db_con=self.db_con,
                    )
                    if migration.get('changes'):
                        logger.info("%s", f"   ↳ Migrated legacy database rows for {original_ticker} "
                            f"to {canonical_ticker}")
                except Exception as migration_error:
                    logger.warning("%s", f"   ⚠️  Could not migrate legacy ticker {original_ticker}: "
                        f"{migration_error}")

            if canonical_ticker in seen or self.blacklist.is_blacklisted(canonical_ticker):
                continue

            seen.add(canonical_ticker)
            repaired_tickers.append(canonical_ticker)

        return repaired_tickers

    def _handle_ticker_error(self, ticker: str, error: Exception, 
                              error_type: str = "error") -> bool:
        """
        Handle errors for a ticker, potentially blacklisting if too many errors.
        
        If a ticker is blacklisted as 'delisted', also removes its data from the database
        to keep the database clean and prevent orphaned data.
        
        Args:
            ticker: Stock ticker symbol
            error: The exception that occurred
            error_type: Type of error for categorization
            
        Returns:
            True if ticker should be skipped (blacklisted), False to retry
        """
        error_msg = str(error)

        # Track consecutive errors
        self.error_counts[ticker] = self.error_counts.get(ticker, 0) + 1

        # Check for specific error types that warrant immediate blacklisting
        immediate_blacklist_patterns = [
            "invalid or not found",
            "no data found",
            "symbol may be delisted",
            "404",
            "not available",
            "KeyError",
        ]

        should_blacklist = False
        blacklist_reason = 'error'

        # Check for immediate blacklist patterns
        for pattern in immediate_blacklist_patterns:
            if pattern.lower() in error_msg.lower():
                should_blacklist = True
                if "delisted" in error_msg.lower() or "not found" in error_msg.lower():
                    blacklist_reason = 'delisted'
                elif "no data" in error_msg.lower():
                    blacklist_reason = 'no_data'
                else:
                    blacklist_reason = 'invalid'
                break

        # Also blacklist if too many consecutive errors
        if self.error_counts[ticker] >= self.MAX_CONSECUTIVE_ERRORS:
            should_blacklist = True
            blacklist_reason = 'error'

        if should_blacklist:
            self.blacklist.add_ticker(
                ticker, 
                reason=blacklist_reason,
                details=error_msg[:200]
            )
            self.processing_stats['blacklisted'] += 1
            logger.info("%s", f"   ↳ Added {ticker} to blacklist (reason: {blacklist_reason})")

            # If delisted, also remove from database to keep it clean
            if blacklist_reason == 'delisted':
                logger.info("%s", f"   ↳ Cleaning up database for delisted ticker {ticker}...")
                try:
                    deleted = self.blacklist.cleanup_database(ticker, self.db_con)
                    if deleted:
                        total_deleted = sum(deleted.values())
                        logger.info("%s", f"   ↳ Removed {total_deleted} records from database")
                except Exception as cleanup_error:
                    logger.warning("%s", f"   ⚠️ Database cleanup failed: {cleanup_error}")

            return True

        return False

    def _is_index_ticker(self, ticker: str, stock_info: dict = None) -> bool:
        """
        Check if a ticker is a market index.
        
        Args:
            ticker: Stock ticker symbol
            stock_info: Optional yfinance info dict
            
        Returns:
            True if ticker is an index
        """
        # Quick check by prefix
        if ticker.startswith('^'):
            return True

        # Check against known market indices
        if ticker in MARKET_INDICES.values():
            return True

        # Check via stock info
        if stock_info and stock_info.get('typeDisp') == 'Index':
            return True

        return False

    def _detect_ticker_changes(self, fresh_symbols_df: pd.DataFrame):
        """
        Compare freshly fetched Wikipedia index tickers against the database
        to detect possible renames, delistings, or index removals.
        
        Logs warnings for DB tickers that are no longer in any index so the
        user can investigate whether they were renamed (e.g. ANTM→ELV) and
        need cleanup.
        """
        try:
            db_tickers = set(db_interactions.import_ticker_list())
            fresh_tickers = set(fresh_symbols_df['Symbol'].tolist())

            # Tickers in DB but not in any index (excluding market indices and blacklisted)
            blacklisted_set = set(t for t in db_tickers if self.blacklist.is_blacklisted(t))
            index_set = set(MARKET_INDICES.values())

            disappeared = db_tickers - fresh_tickers - blacklisted_set - index_set

            if not disappeared:
                return

            # Check which of these still return valid yfinance data
            logger.info("%s", f"\n🔍 Ticker change detection: {len(disappeared)} DB tickers no longer in any index")
            stale_candidates = []
            for ticker in sorted(disappeared):
                try:
                    lookup_ticker = canonicalize_ticker(ticker)
                    info = yf.Ticker(lookup_ticker).info
                    resolved_symbol = canonicalize_ticker(info.get('symbol', lookup_ticker))
                    price = info.get('regularMarketPrice')
                    if price is None:
                        stale_candidates.append((ticker, 'no_data'))
                    # If API returns data but with a different symbol, it was renamed
                    elif resolved_symbol != lookup_ticker:
                        migration = db_interactions.migrate_legacy_ticker(
                            ticker,
                            resolved_symbol,
                            db_con=self.db_con,
                        )
                        if migration.get('changes'):
                            logger.info("%s", f"     {ticker}: migrated to {resolved_symbol}")
                except Exception:
                    stale_candidates.append((ticker, 'api_error'))

            if stale_candidates:
                logger.warning("%s", f"   ⚠️  POTENTIAL RENAMES/DELISTINGS ({len(stale_candidates)}):")
                for t, reason in stale_candidates:
                    logger.info("%s", f"     {t}: {reason}")
                logger.info("%s", f"   → Review and add to blacklist or clean up if confirmed.")
            else:
                logger.info("%s", f"   ✓ All {len(disappeared)} tickers still return valid data (just removed from index)")
        except Exception as e:
            logger.warning("%s", f"   ⚠️  Ticker change detection skipped: {e}")

    def process_stock_info(self, ticker: str) -> Tuple[bool, Optional[pd.DataFrame]]:
        """
        Process and export basic stock information.
        
        Args:
            ticker: Stock ticker symbol
            
        Returns:
            Tuple of (success, stock_info_df or None)
        """
        try:
            if db_interactions.does_stock_exists_stock_info_data(ticker):
                return True, None

            logger.info("%s", f"   → Fetching company info for {ticker}")

            # Use stock_data_fetch function
            from stock_data_fetch import fetch_stock_standard_data
            stock_info_df = fetch_stock_standard_data(ticker)

            db_interactions.export_stock_info_data(stock_info_df)
            return True, stock_info_df

        except Exception as e:
            logger.error("%s", f"   ✗ Error fetching stock info: {e}")
            if self._handle_ticker_error(ticker, e, "stock_info"):
                return False, None
            return False, None

    def process_price_data(self, ticker: str, stock_info: dict = None,
                           force_full: bool = False) -> Tuple[bool, Optional[pd.DataFrame]]:
        """
        Fetch and process price data with technical indicators.
        
        Args:
            ticker: Stock ticker symbol
            stock_info: yfinance info dict (to check if index)
            force_full: Force full historical data fetch
            
        Returns:
            Tuple of (success, price_data_df or None)
        """
        from stock_data_fetch import (
            fetch_stock_price_data,
            calculate_period_returns,
            add_technical_indicators,
            add_volume_indicators,
            add_volatility_indicators,
            calculate_moving_averages,
            calculate_standard_diviation_value,
            calculate_bollinger_bands,
            calculate_momentum
        )

        is_index = self._is_index_ticker(ticker, stock_info)

        try:
            # Check if we need full fetch or just update
            if not force_full and db_interactions.does_stock_exists_stock_price_data(ticker):
                return self._update_price_data(ticker, stock_info, is_index)

            logger.info("%s", f"   → Fetching full price history for {ticker}")

            # Fetch full historical data
            stock_price_data_df = fetch_stock_price_data(ticker)

            if stock_price_data_df.empty:
                logger.error("%s", f"   ✗ No price data available for {ticker}")
                return False, None

            # Calculate all indicators
            stock_price_data_df = calculate_period_returns(stock_price_data_df)
            stock_price_data_df = add_technical_indicators(stock_price_data_df)
            stock_price_data_df = add_volume_indicators(stock_price_data_df)

            # Skip volatility for indices
            if not is_index:
                stock_price_data_df = add_volatility_indicators(stock_price_data_df)

            stock_price_data_df = calculate_moving_averages(stock_price_data_df)
            stock_price_data_df = calculate_standard_diviation_value(stock_price_data_df)
            stock_price_data_df = calculate_bollinger_bands(stock_price_data_df)
            stock_price_data_df = calculate_momentum(stock_price_data_df)
            stock_price_data_df = add_all_technical_patterns(stock_price_data_df)
            # Make price-level features stationary (close-relative); must run
            # after all indicator shifts. Single source: technical_indicators.
            stock_price_data_df = relativize_price_level_features(stock_price_data_df)

            # Drop rows with NaN in critical columns
            critical_cols = ['date', 'ticker', 'close_Price', 'open_Price', 'high_Price', 'low_Price']
            stock_price_data_df = stock_price_data_df.dropna(subset=critical_cols)

            if stock_price_data_df.empty:
                logger.error("%s", f"   ✗ DataFrame empty after processing for {ticker}")
                return False, None

            # Validate: reject data with impossible price spikes (>300% day-over-day)
            # This catches yfinance thread-safety data corruption
            stock_price_data_df = self._validate_price_continuity(
                ticker, stock_price_data_df
            )
            if stock_price_data_df is None:
                return False, None

            # Export to database
            db_interactions.export_stock_price_data(stock_price_data_df)
            logger.info("%s", f"   ✓ Exported {len(stock_price_data_df)} price records")

            return True, stock_price_data_df

        except Exception as e:
            logger.error("%s", f"   ✗ Error processing price data: {e}")
            traceback.print_exc()
            if self._handle_ticker_error(ticker, e, "price_data"):
                return False, None
            return False, None

    def _sanitize_price_frame(self, ticker: str, price_df: pd.DataFrame,
                              context: str) -> pd.DataFrame:
        """Drop unusable OHLC rows before feature recalculation."""
        if price_df is None or price_df.empty:
            return price_df

        sanitized_df = price_df.loc[:, ~price_df.columns.duplicated()].copy()
        if 'date' in sanitized_df.columns:
            sanitized_df['date'] = pd.to_datetime(sanitized_df['date'])

        critical_cols = [
            'date', 'ticker', 'close_Price', 'open_Price', 'high_Price', 'low_Price'
        ]
        existing_critical_cols = [col for col in critical_cols if col in sanitized_df.columns]
        before_count = len(sanitized_df)

        if existing_critical_cols:
            sanitized_df = sanitized_df.dropna(subset=existing_critical_cols)

        if 'date' in sanitized_df.columns:
            sanitized_df = sanitized_df.drop_duplicates(subset=['date'], keep='last')
            sanitized_df = sanitized_df.sort_values('date').reset_index(drop=True)

        dropped_rows = before_count - len(sanitized_df)
        if dropped_rows > 0:
            logger.info("%s", f"   ↳ Dropped {dropped_rows} invalid price rows for {ticker} "
                f"during {context}")

        return sanitized_df

    def _update_price_data(self, ticker: str, stock_info: dict,
                           is_index: bool) -> Tuple[bool, Optional[pd.DataFrame]]:
        """
        Update existing price data with new records.
        
        Args:
            ticker: Stock ticker symbol
            stock_info: yfinance info dict
            is_index: Whether this is an index ticker
            
        Returns:
            Tuple of (success, updated_price_df or None)
        """
        from stock_data_fetch import (
            fetch_stock_price_data,
            calculate_period_returns,
            add_technical_indicators,
            add_volume_indicators,
            add_volatility_indicators,
            calculate_moving_averages,
            calculate_standard_diviation_value,
            calculate_bollinger_bands,
            calculate_momentum
        )
        from market_hours_utils import should_fetch_new_data

        try:
            # Get the last date in database (with retry for connection drops)
            for _db_attempt in range(3):
                try:
                    stock_price_data_df = db_interactions.import_stock_price_data(
                        amount=1, stock_ticker=ticker
                    )
                    break
                except (KeyError, Exception) as db_err:
                    if _db_attempt < 2 and ("Lost connection" in str(db_err) or "2013" in str(db_err)):
                        logger.info("%s", f"   ↳ DB connection lost, retrying ({_db_attempt + 1}/3)...")
                        time.sleep(2 * (_db_attempt + 1))
                        continue
                    raise
            last_db_date = stock_price_data_df.iloc[0]["date"]

            # Convert to date object
            if hasattr(last_db_date, 'date'):
                last_db_date = last_db_date.date()
            elif isinstance(last_db_date, str):
                last_db_date = datetime.datetime.strptime(last_db_date, "%Y-%m-%d").date()

            # Check if update needed
            should_fetch, new_date, reason = should_fetch_new_data(last_db_date, ticker)

            if not should_fetch:
                logger.info("%s", f"   ↳ {reason}")
                return True, None

            logger.info("%s", f"   → Updating price data from {new_date}")

            # Get enough historical data for indicator calculations (with retry)
            for _db_attempt in range(3):
                try:
                    stock_price_data_df = db_interactions.import_stock_price_data(
                        amount=252 * 5 + 1, stock_ticker=ticker
                    )
                    break
                except (KeyError, Exception) as db_err:
                    if _db_attempt < 2 and ("Lost connection" in str(db_err) or "2013" in str(db_err)):
                        logger.info("%s", f"   ↳ DB connection lost, retrying ({_db_attempt + 1}/3)...")
                        time.sleep(2 * (_db_attempt + 1))
                        continue
                    raise
            stock_price_data_df["date"] = pd.to_datetime(stock_price_data_df["date"])

            # Fetch new data
            new_stock_price_data_df = fetch_stock_price_data(ticker, new_date)
            
            if new_stock_price_data_df.empty:
                logger.info("%s", f"   ↳ No new data available")
                return True, None
            
            # Combine old and new data, keeping only NEW rows for calculation context
            # First, remove any columns from db_data that are indicator columns
            indicator_cols = [
                'sma_5', 'sma_20', 'sma_40', 'sma_120', 'sma_200',
                'ema_5', 'ema_20', 'ema_40', 'ema_120', 'ema_200',
                'std_Div_5', 'std_Div_20', 'std_Div_40', 'std_Div_120', 'std_Div_200',
                'bollinger_Band_5_2STD', 'bollinger_Band_20_2STD', 'bollinger_Band_40_2STD',
                'bollinger_Band_120_2STD', 'bollinger_Band_200_2STD',
                'momentum', 'rsi_14', 'atr_14', 'macd', 'macd_signal', 'macd_histogram',
                'volume_sma_20', 'volume_ema_20', 'volume_ratio', 'vwap', 'obv',
                'volatility_5d', 'volatility_20d', 'volatility_60d',
                '1D', '1M', '3M', '6M', '9M', '1Y', '2Y', '3Y', '4Y', '5Y'
            ]
            
            # Drop indicator columns from DB data to force recalculation
            cols_to_drop = [c for c in indicator_cols if c in stock_price_data_df.columns]
            if cols_to_drop:
                stock_price_data_df = stock_price_data_df.drop(columns=cols_to_drop)

            invalid_history_dates = stock_price_data_df.loc[
                stock_price_data_df[['date', 'close_Price', 'open_Price', 'high_Price', 'low_Price']]
                .isna()
                .any(axis=1),
                'date',
            ].tolist()
            if invalid_history_dates:
                deleted_counts = db_interactions.delete_price_dates_across_related_tables(
                    ticker,
                    invalid_history_dates,
                    db_con=self.db_con,
                )
                if deleted_counts:
                    deleted_total = sum(deleted_counts.values())
                    logger.info("%s", f"   ↳ Deleted {deleted_total} invalid historical rows across related tables")

            stock_price_data_df = self._sanitize_price_frame(
                ticker, stock_price_data_df, "historical update preparation"
            )
            new_stock_price_data_df = self._sanitize_price_frame(
                ticker, new_stock_price_data_df, "fresh price fetch"
            )

            if stock_price_data_df.empty or new_stock_price_data_df.empty:
                logger.info("%s", f"   ↳ No valid price rows available after sanitation")
                return True, None
            
            # Concatenate, ensuring no duplicate columns
            combined_df = pd.concat(
                [stock_price_data_df, new_stock_price_data_df],
                axis=0,
                ignore_index=True
            )

            combined_df = self._sanitize_price_frame(
                ticker, combined_df, "indicator recalculation"
            )

            if combined_df.empty:
                logger.info("%s", f"   ↳ No valid combined price rows to recalculate")
                return True, None
            
            # Recalculate all indicators
            combined_df = calculate_period_returns(combined_df)
            combined_df = add_technical_indicators(combined_df)
            combined_df = add_volume_indicators(combined_df)
            
            if not is_index:
                combined_df = add_volatility_indicators(combined_df)
            
            combined_df = calculate_moving_averages(combined_df)
            combined_df = calculate_standard_diviation_value(combined_df)
            combined_df = calculate_bollinger_bands(combined_df)
            combined_df = calculate_momentum(combined_df)
            combined_df = add_all_technical_patterns(combined_df)
            # Make price-level features stationary on the combined frame BEFORE
            # slicing to new rows, while close_Price is present for every row.
            combined_df = relativize_price_level_features(combined_df)
            
            # Keep only new rows for export
            combined_df = combined_df.loc[
                combined_df["date"] >= new_stock_price_data_df.loc[0, "date"]
            ]
            
            # Drop NaN in critical columns
            critical_cols = ['date', 'ticker', 'close_Price', 'open_Price', 'high_Price', 'low_Price']
            combined_df = combined_df.dropna(subset=critical_cols)
            
            if combined_df.empty:
                logger.info("%s", f"   ↳ No valid new data to export")
                return True, None
            
            # Validate: reject data with impossible price spikes (>300% day-over-day)
            combined_df = self._validate_price_continuity(ticker, combined_df)
            if combined_df is None:
                return False, None

            # Export new data
            db_interactions.export_stock_price_data(combined_df)
            logger.info("%s", f"   ✓ Exported {len(combined_df)} new price records")
            
            return True, combined_df
            
        except Exception as e:
            logger.error("%s", f"   ✗ Error updating price data: {e}")
            traceback.print_exc()
            return False, None
    
    def process_financial_data(self, ticker: str, prefer_ttm: bool = True
                               ) -> Tuple[bool, Optional[pd.DataFrame]]:
        """
        Process and export financial statement data.
        
        Uses quarterly data with TTM calculations when available,
        falls back to annual data otherwise.
        
        Args:
            ticker: Stock ticker symbol
            prefer_ttm: Whether to prefer TTM over annual data
            
        Returns:
            Tuple of (success, financial_data_df or None)
        """
        from stock_data_fetch import fetch_stock_financial_data
        import numpy as np
        
        try:
            # Also fetch and export quarterly data when prefer_ttm is True
            if prefer_ttm:
                self._fetch_and_export_quarterly_data(ticker)
            
            # Check if financial data exists
            if db_interactions.does_stock_exists_stock_income_stmt_data(ticker):
                # Check if we need to update
                full_stock_financial_data_df = db_interactions.import_stock_financial_data(
                    stock_ticker=ticker
                )
                
                if full_stock_financial_data_df.empty:
                    # Income statement exists but merge with balance sheet/cash flow produced no rows
                    logger.info("%s", f"   ↳ Financial data merge returned empty — fetching fresh data")
                    full_stock_financial_data_df = fetch_stock_financial_data(ticker)
                    if full_stock_financial_data_df.empty:
                        logger.info("%s", f"   ↳ No financial data available")
                        return False, None
                    full_stock_financial_data_df = full_stock_financial_data_df.replace([np.inf, -np.inf], np.nan)
                    db_interactions.export_stock_financial_data(full_stock_financial_data_df)
                    logger.info("%s", f"   ✓ Exported {len(full_stock_financial_data_df)} financial records (fresh)")
                    return True, full_stock_financial_data_df
                
                db_date = full_stock_financial_data_df.iloc[0]["date"]
                
                # Fetch latest to compare
                try:
                    new_financial_data_df = fetch_stock_financial_data(ticker)
                    if new_financial_data_df.empty:
                        logger.info("%s", f"   ↳ No new financial data available")
                        return True, full_stock_financial_data_df
                    
                    # Replace infinity values with NaN
                    new_financial_data_df = new_financial_data_df.replace([np.inf, -np.inf], np.nan)
                    
                    source_date = new_financial_data_df["date"].dt.date.iloc[-1]
                    
                    if db_date == source_date and len(full_stock_financial_data_df) >= len(new_financial_data_df):
                        logger.info("%s", f"   ↳ Financial data is up to date")
                        return True, full_stock_financial_data_df
                    
                    # Export ALL fetched data (export does DELETE + INSERT,
                    # so we must pass the complete dataset, not just new rows)
                    db_interactions.export_stock_financial_data(new_financial_data_df)
                    logger.info("%s", f"   ✓ Exported {len(new_financial_data_df)} financial records (full refresh)")
                    return True, new_financial_data_df
                    
                except Exception as e:
                    logger.info("%s", f"   ↳ Could not update financial data: {e}")
                    return True, full_stock_financial_data_df
            
            # Fetch new financial data
            logger.info("%s", f"   → Fetching financial data for {ticker}")
            full_stock_financial_data_df = fetch_stock_financial_data(ticker)
            
            if full_stock_financial_data_df.empty:
                logger.info("%s", f"   ↳ No financial data available")
                return False, None
            
            # Replace infinity values with NaN
            full_stock_financial_data_df = full_stock_financial_data_df.replace([np.inf, -np.inf], np.nan)
            
            # Export to database
            db_interactions.export_stock_financial_data(full_stock_financial_data_df)
            logger.info("%s", f"   ✓ Exported {len(full_stock_financial_data_df)} financial records")
            
            return True, full_stock_financial_data_df
            
        except Exception as e:
            logger.error("%s", f"   ✗ Error processing financial data: {e}")
            # Don't blacklist for financial data errors - company might just not have reports
            return False, None
    
    def _fetch_and_export_quarterly_data(self, ticker: str, force_fetch: bool = False) -> bool:
        """
        Fetch and export quarterly financial data for TTM calculations.
        
        This method implements a smart caching approach:
        1. Check if data is fresh (fetched within 30 days AND recent quarter < 100 days old)
        2. If fresh: skip API fetch, use existing database data
        3. If stale: fetch from yfinance, merge, and export
        4. Update fetch metadata after successful export
        
        Args:
            ticker: Stock ticker symbol
            force_fetch: If True, bypass freshness check and always fetch from API
            
        Returns:
            True if quarterly data was successfully processed (either from cache or fresh fetch)
        """
        from enhanced_financial_fetcher import (
            transform_quarterly_to_db_schema,
            calculate_ttm_from_quarterly,
            merge_quarterly_data
        )
        
        try:
            logger.info("%s", f"   → Processing quarterly data for {ticker}")
            
            # Check if we should fetch from API or use cached data
            if not force_fetch:
                should_fetch, reason = db_interactions.should_fetch_quarterly_data(ticker)
                if not should_fetch:
                    logger.info("%s", f"   ↳ Using cached quarterly data ({reason})")
                    return True
                else:
                    logger.info("%s", f"   ↳ Fetching from API: {reason}")
            else:
                logger.info("%s", f"   ↳ Force fetch enabled - bypassing cache")
            
            # Track the latest quarter and count for metadata update
            latest_quarter_end = None
            total_quarters = 0
            
            # 1. Fetch quarterly income statement from yfinance
            quarterly_income = self.quarterly_fetcher.fetch_quarterly_income_statement(ticker)
            if not quarterly_income.empty:
                # Get existing database data
                db_income = db_interactions.import_quarterly_income_data(ticker)
                existing_quarters = len(db_income)
                
                # Transform yfinance data to database schema
                transformed_income = transform_quarterly_to_db_schema(
                    quarterly_income, ticker, statement_type='income'
                )
                
                # Merge with existing data (keeping unique quarters)
                merged_income = merge_quarterly_data(db_income, transformed_income, ticker)
                
                # Calculate TTM values if we have at least 4 quarters
                if len(merged_income) >= 4:
                    merged_income = calculate_ttm_from_quarterly(
                        merged_income, ticker, statement_type='income'
                    )
                
                # Export to database (delete-then-insert pattern already in export function)
                try:
                    if not merged_income.empty:
                        db_interactions.export_quarterly_income_stmt(merged_income)
                        new_quarters = len(merged_income) - existing_quarters
                        if new_quarters > 0:
                            logger.info("%s", f"   ↳ Added {new_quarters} new quarters (total: {len(merged_income)})")
                        
                        # Track for metadata
                        total_quarters = len(merged_income)
                        if 'fiscal_quarter_end' in merged_income.columns:
                            latest_quarter_end = merged_income['fiscal_quarter_end'].max()
                            # Convert to date if it's a datetime/timestamp
                            if hasattr(latest_quarter_end, 'date'):
                                latest_quarter_end = latest_quarter_end.date()
                            elif hasattr(latest_quarter_end, 'to_pydatetime'):
                                latest_quarter_end = latest_quarter_end.to_pydatetime().date()
                except Exception as e:
                    logger.info("%s", f"   ↳ Could not export quarterly income: {e}")
            
            # 2. Fetch quarterly balance sheet from yfinance
            quarterly_bs = self.quarterly_fetcher.fetch_quarterly_balance_sheet(ticker)
            if not quarterly_bs.empty:
                db_bs = db_interactions.import_quarterly_balancesheet_data(ticker)
                
                transformed_bs = transform_quarterly_to_db_schema(
                    quarterly_bs, ticker, statement_type='balancesheet'
                )
                
                merged_bs = merge_quarterly_data(db_bs, transformed_bs, ticker)
                
                try:
                    if not merged_bs.empty:
                        db_interactions.export_quarterly_balancesheet(merged_bs)
                except Exception as e:
                    logger.info("%s", f"   ↳ Could not export quarterly balance sheet: {e}")
            
            # 3. Fetch quarterly cash flow from yfinance
            quarterly_cf = self.quarterly_fetcher.fetch_quarterly_cash_flow(ticker)
            if not quarterly_cf.empty:
                db_cf = db_interactions.import_quarterly_cashflow_data(ticker)
                
                transformed_cf = transform_quarterly_to_db_schema(
                    quarterly_cf, ticker, statement_type='cashflow'
                )
                
                merged_cf = merge_quarterly_data(db_cf, transformed_cf, ticker)
                
                if len(merged_cf) >= 4:
                    merged_cf = calculate_ttm_from_quarterly(
                        merged_cf, ticker, statement_type='cashflow'
                    )
                
                try:
                    if not merged_cf.empty:
                        db_interactions.export_quarterly_cashflow(merged_cf)
                except Exception as e:
                    logger.info("%s", f"   ↳ Could not export quarterly cash flow: {e}")
            
            # Update fetch metadata after successful processing
            db_interactions.update_quarterly_fetch_metadata(
                ticker=ticker,
                last_quarter_end=latest_quarter_end,
                quarters_count=total_quarters
            )
            
            return True
            
        except Exception as e:
            logger.info("%s", f"   ↳ Could not fetch quarterly data: {e}")
            return False
    
    def process_ratio_data(self, ticker: str, prefer_ttm: bool = True
                           ) -> Tuple[bool, Optional[pd.DataFrame]]:
        """
        Calculate and export financial ratios with smart update logic.
        
        Logic:
        1. INITIAL POPULATION (no ratio data exists):
           - Get ALL financial statements for the ticker
           - Calculate ratios from the earliest financial statement date onwards
           - Store which financial date was used for each ratio calculation
        
        2. DAILY UPDATE (ratio data exists, no new financial reports):
           - Only calculate ratios for new dates since last calculation
           - Use the most recent financial data
        
        3. RECALCULATION (new financial report available):
           - Detect new financial data (annual or quarterly)
           - Delete ratio data from the new report's fiscal date onwards
           - Recalculate with the new financial data
        
        Args:
            ticker: Stock ticker symbol
            prefer_ttm: Whether to prefer TTM calculations
            
        Returns:
            Tuple of (success, ratio_data_df or None)
        """
        from stock_data_fetch import combine_stock_data, calculate_ratios, drop_nan_values
        from datetime import timedelta
        from sqlalchemy import text as sa_text
        
        try:
            # Check current ratio data status
            ratio_exists = db_interactions.does_stock_exists_stock_ratio_data(ticker)
            
            # Get newest financial data date (annual + quarterly)
            newest_financial_date, fin_source = db_interactions.get_newest_financial_date(
                ticker, include_quarterly=prefer_ttm
            )
            
            if newest_financial_date is None:
                logger.info("%s", f"   [SKIP] No financial data available for ratio calculation")
                return False, None
            
            # Determine which scenario we're in
            if not ratio_exists:
                # ========================================
                # SCENARIO 1: INITIAL POPULATION
                # ========================================
                logger.info("%s", f"   [INIT] Initial ratio population for {ticker}")
                
                # Get ALL financial statement dates
                all_fin_dates = db_interactions.get_all_financial_dates(ticker, include_quarterly=prefer_ttm)
                
                if all_fin_dates.empty:
                    logger.info("%s", f"   [SKIP] No financial statement dates found")
                    return False, None
                
                # Start from the earliest *price* date so ratios cover the
                # full price history (financial data is backward-filled).
                # Fall back to earliest financial date if price query fails.
                try:
                    price_start_query = sa_text("SELECT MIN(date) AS min_date FROM stock_price_data WHERE ticker = :ticker")
                    price_start_df = pd.read_sql(sql=price_start_query, con=self.db_con, params={"ticker": ticker})
                    earliest_price_date = price_start_df['min_date'].iloc[0]
                    if earliest_price_date is not None:
                        start_date = pd.to_datetime(earliest_price_date).strftime('%Y-%m-%d')
                    else:
                        earliest_fin_date = all_fin_dates['date'].min()
                        start_date = pd.to_datetime(earliest_fin_date).strftime('%Y-%m-%d')
                except Exception:
                    earliest_fin_date = all_fin_dates['date'].min()
                    start_date = pd.to_datetime(earliest_fin_date).strftime('%Y-%m-%d')
                
                # Get ALL financial data
                count_query = sa_text("SELECT COUNT(financial_Statement_Date) FROM stock_income_stmt_data WHERE ticker = :ticker")
                entry_amount = pd.read_sql(sql=count_query, con=self.db_con, params={"ticker": ticker})
                full_stock_financial_data_df = db_interactions.import_stock_financial_data(
                    amount=entry_amount.loc[0, entry_amount.columns[0]],
                    stock_ticker=ticker
                )
                
                recalculate_from = start_date
                
            else:
                # ========================================
                # SCENARIO 2 or 3: UPDATE or RECALCULATION
                # ========================================
                
                # Get the last ratio record's info
                last_ratio_date, last_fin_date_used = db_interactions.get_last_ratio_financial_date(ticker)
                
                # Check if new financial data is available
                needs_recalculation = False
                if last_fin_date_used is not None and newest_financial_date > last_fin_date_used:
                    needs_recalculation = True
                    logger.info("%s", f"   [RECALC] New financial data detected: {newest_financial_date} > {last_fin_date_used}")
                elif last_fin_date_used is None:
                    # Old ratio data without financial_date_used tracking - needs recalculation
                    needs_recalculation = True
                    logger.info("%s", f"   [RECALC] Legacy ratio data without financial_date_used tracking")
                
                if needs_recalculation:
                    # ========================================
                    # SCENARIO 3: RECALCULATION NEEDED
                    # ========================================
                    
                    all_fin_dates = db_interactions.get_all_financial_dates(ticker, include_quarterly=prefer_ttm)
                    
                    if last_fin_date_used is None:
                        # Legacy data - delete all and recalculate from earliest financial date
                        earliest_fin_date = all_fin_dates['date'].min()
                        recalculate_from = pd.to_datetime(earliest_fin_date).strftime('%Y-%m-%d')
                        logger.info("%s", f"   [RECALC] Starting from earliest financial date: {recalculate_from}")
                    else:
                        # Find the first financial date newer than what we've used
                        fin_dates_after_used = all_fin_dates[all_fin_dates['date'] > pd.to_datetime(last_fin_date_used)]
                        
                        if not fin_dates_after_used.empty:
                            # Recalculate from the first new financial date
                            first_new_fin_date = fin_dates_after_used['date'].min()
                            recalculate_from = pd.to_datetime(first_new_fin_date).strftime('%Y-%m-%d')
                        else:
                            # Fallback: start from day after last ratio
                            recalculate_from = (pd.to_datetime(last_ratio_date) + timedelta(days=1)).strftime('%Y-%m-%d')
                    
                    # Delete ratios from the recalculation start date onwards
                    deleted_count = db_interactions.delete_stock_ratio_data_from_date(
                        ticker, recalculate_from
                    )
                    logger.info("%s", f"   [DELETE] Deleted {deleted_count} ratio records from {recalculate_from}")
                    
                    # Get ALL financial data for proper forward-fill
                    count_query2 = sa_text("SELECT COUNT(financial_Statement_Date) FROM stock_income_stmt_data WHERE ticker = :ticker")
                    entry_amount = pd.read_sql(sql=count_query2, con=self.db_con, params={"ticker": ticker})
                    full_stock_financial_data_df = db_interactions.import_stock_financial_data(
                        amount=entry_amount.loc[0, entry_amount.columns[0]],
                        stock_ticker=ticker
                    )
                    
                else:
                    # ========================================
                    # SCENARIO 2: SIMPLE DAILY UPDATE
                    # ========================================
                    
                    # Check if already up to date
                    today = datetime.datetime.now().strftime("%Y-%m-%d")
                    if str(last_ratio_date) == today:
                        logger.info("%s", f"   [OK] Ratio data is up to date")
                        return True, None
                    
                    # Just calculate for new days
                    recalculate_from = (pd.to_datetime(last_ratio_date) + timedelta(days=1)).strftime('%Y-%m-%d')
                    logger.info("%s", f"   [UPDATE] Adding ratios from {recalculate_from}")
                    
                    # Only need the latest financial data
                    full_stock_financial_data_df = db_interactions.import_stock_financial_data(
                        amount=1, stock_ticker=ticker
                    )
            
            # Validate financial data
            if full_stock_financial_data_df is None or full_stock_financial_data_df.empty:
                logger.info("%s", f"   [SKIP] No financial data for ratio calculation")
                return False, None
            
            full_stock_financial_data_df = drop_all_null_columns(full_stock_financial_data_df)
            
            if full_stock_financial_data_df.empty:
                logger.info("%s", f"   [SKIP] Financial data empty after dropna")
                return False, None
            
            # Get price data from the recalculate_from date (with retry for connection drops)
            price_query = sa_text("SELECT * FROM stock_price_data WHERE ticker = :ticker AND date >= :from_date")
            _price_params = {"ticker": ticker, "from_date": recalculate_from}
            for _db_attempt in range(3):
                try:
                    stock_price_data_df = pd.read_sql(sql=price_query, con=self.db_con, params=_price_params)
                    break
                except Exception as db_err:
                    if _db_attempt < 2 and ("Lost connection" in str(db_err) or "2013" in str(db_err)):
                        logger.info("%s", f"   ↳ DB connection lost, retrying ({_db_attempt + 1}/3)...")
                        time.sleep(2 * (_db_attempt + 1))
                        self._reconnect_database()
                        continue
                    raise
            
            if stock_price_data_df.empty:
                if ratio_exists:
                    logger.info("%s", f"   [OK] No new price data for ratio calculation from {recalculate_from}")
                    return True, None
                logger.info("%s", f"   [SKIP] No price data for ratio calculation from {recalculate_from}")
                return False, None
            
            # Combine and calculate ratios
            combined_stock_data_df = combine_stock_data(
                stock_price_data_df, full_stock_financial_data_df
            )
            combined_stock_data_df = calculate_ratios(
                combined_stock_data_df,
                stock_symbol=ticker,
                prefer_ttm=prefer_ttm
            )
            
            # Extract ratio columns and add financial_date_used
            ratio_columns = ['date', 'ticker', 'P/S', 'P/E', 'P/B', 'P/FCF']
            stock_ratio_data_df = combined_stock_data_df[ratio_columns].copy()
            stock_ratio_data_df = stock_ratio_data_df.rename(columns={
                "P/S": "p_s", "P/E": "p_e", "P/B": "p_b", "P/FCF": "p_fcf"
            })
            
            # Add financial_date_used column based on which financial data was applied
            # For each price date, find which financial statement date was used
            stock_ratio_data_df['financial_date_used'] = None
            stock_ratio_data_df['date'] = pd.to_datetime(stock_ratio_data_df['date'])
            fin_dates_sorted = sorted(full_stock_financial_data_df['date'].unique())
            
            for fin_date in fin_dates_sorted:
                fin_date_ts = pd.to_datetime(fin_date)
                mask = stock_ratio_data_df['date'] >= fin_date_ts
                stock_ratio_data_df.loc[mask, 'financial_date_used'] = fin_date
            
            stock_ratio_data_df = drop_nan_values(stock_ratio_data_df)
            
            # Drop rows where ALL ratio values are NaN (useless rows from failed calculations)
            ratio_value_cols = ['p_s', 'p_e', 'p_b', 'p_fcf']
            available_ratio_cols = [c for c in ratio_value_cols if c in stock_ratio_data_df.columns]
            if available_ratio_cols:
                all_nan_mask = stock_ratio_data_df[available_ratio_cols].isna().all(axis=1)
                if all_nan_mask.any():
                    logger.info("%s", f"   [CLEAN] Dropping {all_nan_mask.sum()} rows with all-NaN ratios")
                    stock_ratio_data_df = stock_ratio_data_df[~all_nan_mask].reset_index(drop=True)
            
            # Replace inf/-inf with NaN (e.g. P/E when EPS is zero)
            if available_ratio_cols:
                inf_count = np.isinf(stock_ratio_data_df[available_ratio_cols].select_dtypes(include='number')).sum().sum()
                if inf_count > 0:
                    logger.info("%s", f"   [CLEAN] Replacing {inf_count} inf values with NaN")
                    stock_ratio_data_df[available_ratio_cols] = stock_ratio_data_df[available_ratio_cols].replace([np.inf, -np.inf], np.nan)

            if stock_ratio_data_df.empty:
                logger.info("%s", f"   [SKIP] No valid ratio data to export")
                return False, None
            
            # Export to database
            db_interactions.export_stock_ratio_data(stock_ratio_data_df)
            logger.info("%s", f"   [OK] Exported {len(stock_ratio_data_df)} ratio records")
            
            return True, stock_ratio_data_df
            
        except Exception as e:
            logger.error("%s", f"   [ERROR] Error processing ratio data: {e}")
            traceback.print_exc()
            return False, None
    
    def process_ticker(self, ticker: str, force_full: bool = False,
                       prefer_ttm: bool = True) -> bool:
        """
        Process a single ticker through the complete pipeline.
        
        Args:
            ticker: Stock ticker symbol
            force_full: Force full data fetch (not incremental)
            prefer_ttm: Prefer TTM over annual financial data
            
        Returns:
            True if processing succeeded, False otherwise
        """
        logger.info("%s", f"\n{'─'*50}")
        logger.info("%s", f"Processing: {ticker}")
        logger.info("%s", f"{'─'*50}")
        
        self.processing_stats['total'] += 1
        
        # Check blacklist
        if self.blacklist.is_blacklisted(ticker):
            logger.info("%s", f"   ↳ Skipped (blacklisted)")
            self.processing_stats['skipped'] += 1
            return False
        
        # Get stock info for type checking (with retry for transient API errors)
        stock_info = None
        for attempt in range(3):
            try:
                stock_info = yf.Ticker(ticker).info
                if stock_info and (stock_info.get('regularMarketPrice') is not None 
                                   or stock_info.get('typeDisp') == 'Index'):
                    break
                stock_info = None
            except Exception:
                if attempt < 2:
                    time.sleep(1 * (attempt + 1))
        
        if not stock_info:
            # Check if ticker exists in our database — if so, proceed without fresh info
            if db_interactions.does_stock_exists_stock_price_data(ticker):
                logger.info("%s", f"   ↳ API unavailable, using existing DB data for {ticker}")
                stock_info = {}  # Empty dict — will skip type checks gracefully
            else:
                error_msg = f"Cannot access: No data available for {ticker}"
                logger.error("%s", f"   ✗ {error_msg}")
                self._handle_ticker_error(ticker, ValueError(error_msg), "info")
                self._add_failed_ticker(ticker, error_msg)
                self.processing_stats['errors'] += 1
                return False
        
        is_index = self._is_index_ticker(ticker, stock_info)
        
        # Step 1: Stock Info
        success, _ = self.process_stock_info(ticker)
        if not success:
            self._add_failed_ticker(ticker, "Stock info processing failed")
            self.processing_stats['errors'] += 1
            return False
        
        # Step 2: Price Data
        success, _ = self.process_price_data(ticker, stock_info, force_full)
        if not success:
            self._add_failed_ticker(ticker, "Price data processing failed")
            self.processing_stats['errors'] += 1
            return False
        
        # Step 3 & 4: Financial Data and Ratios (skip for indices)
        if not is_index:
            # Financial Data
            success, _ = self.process_financial_data(ticker, prefer_ttm)
            if not success:
                self._add_failed_ticker(ticker, "Financial data processing failed")
                self.processing_stats['errors'] += 1
                return False

            # Ratio Data
            ratio_success, ratio_df = self.process_ratio_data(ticker, prefer_ttm)
            if not ratio_success:
                self._add_failed_ticker(ticker, "Ratio data processing failed")
                self.processing_stats['errors'] += 1
                return False

            # Post-fetch validation: warn about incomplete data
            self._validate_post_fetch(ticker, ratio_df)
        else:
            logger.info("%s", f"   ↳ Skipping financial data for index {ticker}")

        self.processed_tickers.add(ticker)
        self.processing_stats['success'] += 1
        return True

    def _update_stats(self, stat_key: str, increment: int = 1):
        """
        Thread-safe update of processing statistics.

        Args:
            stat_key: Key in processing_stats dict
            increment: Value to add (default 1)
        """
        with self._stats_lock:
            self.processing_stats[stat_key] += increment
    
    def _add_processed_ticker(self, ticker: str):
        """Thread-safe addition of processed ticker."""
        with self._processed_lock:
            self.processed_tickers.add(ticker)
    
    def _add_failed_ticker(self, ticker: str, error_msg: str):
        """Thread-safe addition of failed ticker with error message."""
        with self._processed_lock:
            self.failed_tickers.append((ticker, error_msg))
    
    def _validate_post_fetch(self, ticker: str, ratio_df: Optional[pd.DataFrame]):
        """
        Post-fetch validation gate: log warnings for tickers with incomplete data.
        
        Checks ratio coverage after processing and emits actionable warnings so
        issues are visible in pipeline logs rather than silently persisted.
        """
        if ratio_df is None or ratio_df.empty:
            return
        
        ratio_cols = ['p_s', 'p_e', 'p_b', 'p_fcf']
        existing_cols = [c for c in ratio_cols if c in ratio_df.columns]
        if not existing_cols:
            return
        
        total_rows = len(ratio_df)
        warnings = []
        for col in existing_cols:
            null_pct = ratio_df[col].isna().sum() / total_rows * 100
            if null_pct > 80:
                warnings.append(f"{col} {null_pct:.0f}% NULL")
        
        if warnings:
            logger.warning("%s", f"   ⚠️  DATA QUALITY [{ticker}]: {', '.join(warnings)}")
    
    def _validate_price_continuity(self, ticker: str, price_df: pd.DataFrame,
                                    max_pct_change: float = 3.0) -> Optional[pd.DataFrame]:
        """
        Validate that price data doesn't contain impossible day-over-day jumps.
        
        This catches yfinance thread-safety corruption where one ticker's
        prices are returned for a different ticker's request.
        
        Args:
            ticker: Stock ticker symbol
            price_df: DataFrame with close_Price column sorted by date
            max_pct_change: Maximum allowed fractional change (3.0 = 300%)
            
        Returns:
            The price_df if valid, or None if corruption is detected
        """
        if price_df is None or len(price_df) < 2:
            return price_df
        
        prices = price_df['close_Price'].values
        # Calculate day-over-day pct change, skip NaN/zero
        for i in range(1, len(prices)):
            if prices[i - 1] > 0 and prices[i] > 0:
                pct = abs((prices[i] - prices[i - 1]) / prices[i - 1])
                if pct > max_pct_change:
                    date_str = str(price_df.iloc[i].get('date', f'row {i}'))
                    logger.warning("%s", f"   ⚠️  PRICE SPIKE REJECTED [{ticker}]: "
                          f"{prices[i-1]:.2f} → {prices[i]:.2f} "
                          f"({pct*100:.0f}%) on {date_str}")
                    logger.warning("%s", f"   ⚠️  Skipping export — likely yfinance data corruption")
                    return None
        
        return price_df
    
    def _process_ticker_worker(self, ticker: str, force_full: bool, 
                                prefer_ttm: bool, progress_info: str) -> Tuple[str, bool, Optional[str]]:
        """
        Worker function for parallel ticker processing.
        
        This is a wrapper around process_ticker that's safe for thread pool execution.
        Each thread gets its own database connection for thread safety.
        
        Args:
            ticker: Stock ticker symbol
            force_full: Force full data fetch
            prefer_ttm: Prefer TTM financial data
            progress_info: Progress string like "[1/100]"
            
        Returns:
            Tuple of (ticker, success, error_message or None)
        """
        # Buffer all output for this ticker, then emit atomically
        buffer = io.StringIO()
        thread_stdout = sys.stdout
        if isinstance(thread_stdout, _ThreadLocalStdout):
            thread_stdout.set_buffer(buffer)
        _set_thread_log_buffer(buffer)

        try:
            logger.info("%s", f"\n{progress_info} Starting: {ticker}")

            success = self.process_ticker(ticker, force_full, prefer_ttm)
            result = (ticker, success, None)

        except Exception as e:
            error_msg = str(e)
            logger.error("%s", f"\n{progress_info} ✗ {ticker}: {error_msg}")
            self._update_stats('errors')
            self._add_failed_ticker(ticker, error_msg)
            result = (ticker, False, error_msg)
        finally:
            # Flush buffered output atomically
            _clear_thread_log_buffer()
            if isinstance(thread_stdout, _ThreadLocalStdout):
                thread_stdout.clear_buffer()
            output = buffer.getvalue()
            if output:
                with self._print_lock:
                    target = (
                        sys.__stdout__
                        if isinstance(sys.stdout, _ThreadLocalStdout)
                        else sys.stdout
                    )
                    target.write(output)
                    target.flush()
        
        return result
    
    def run(self, tickers: List[str] = None, force_full: bool = False,
            prefer_ttm: bool = True, force_wikipedia: bool = False,
            parallel: bool = False, max_workers: int = None) -> Dict:
        """
        Run the complete data pipeline.
        
        Args:
            tickers: Optional list of specific tickers (None = fetch from indices)
            force_full: Force full data fetch for all tickers
            prefer_ttm: Prefer TTM financial data
            force_wikipedia: Force fresh Wikipedia fetch (ignore monthly cache)
            parallel: Enable parallel processing with ThreadPoolExecutor
            max_workers: Number of parallel workers (default: 5, max: 10)
            
        Returns:
            Dictionary with processing statistics
        """
        start_time = time.time()
        
        # Validate max_workers
        if max_workers is None:
            max_workers = self.DEFAULT_MAX_WORKERS
        max_workers = min(max(1, max_workers), self.MAX_WORKERS_LIMIT)

        logger.info("%s", "\n" + "=" * 60)
        logger.info("%s", "STOCK DATA ORCHESTRATOR")
        logger.info("%s", "=" * 60)
        logger.info("%s", f"Started: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        logger.info("%s", f"Indices: {', '.join(self.indices)}")
        logger.info("%s", f"TTM Preferred: {prefer_ttm}")
        logger.info("%s", f"Parallel Mode: {'Enabled (' + str(max_workers) + ' workers)' if parallel else 'Disabled'}")
        logger.info("%s", "=" * 60)

        # Get tickers
        if tickers is None:
            symbols_df = self.get_symbols(force_wikipedia=force_wikipedia)
            tickers = symbols_df['Symbol'].tolist()
        else:
            # Filter provided tickers against blacklist
            tickers = filter_blacklisted(tickers)

        # Also add existing database tickers if doing updates
        if not force_full:
            try:
                db_tickers = db_interactions.import_ticker_list()
                db_tickers = filter_blacklisted(db_tickers)
                # Combine with fetched tickers, removing duplicates
                all_tickers = list(set(tickers + db_tickers))
                logger.info("%s", f"\n✓ Combined {len(tickers)} index tickers + {len(db_tickers)} DB tickers = {len(all_tickers)} unique")
                tickers = all_tickers
            except Exception as e:
                logger.warning("%s", f"⚠️  Could not fetch DB tickers: {e}")

        tickers = self._repair_legacy_tickers(tickers)

        logger.info("%s", f"\nProcessing {len(tickers)} tickers...")

        if parallel:
            self._run_parallel(tickers, force_full, prefer_ttm, max_workers)
        else:
            self._run_sequential(tickers, force_full, prefer_ttm)

        # Auto-retry stale tickers after main processing
        if not force_full:
            self.retry_stale_tickers(stale_days_threshold=7, prefer_ttm=prefer_ttm)
        
        # Summary
        elapsed_time = time.time() - start_time

        logger.info("%s", "\n" + "=" * 60)
        logger.info("%s", "PROCESSING COMPLETE")
        logger.info("%s", "=" * 60)
        logger.info("%s", f"Finished: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        logger.info("%s", f"Duration: {elapsed_time:.1f} seconds ({elapsed_time/60:.1f} minutes)")
        if parallel:
            logger.info("%s", f"Mode: Parallel ({max_workers} workers)")
        logger.info("%s", f"\nStatistics:")
        logger.info("%s", f"  Total processed: {self.processing_stats['total']}")
        logger.info("%s", f"  Successful:      {self.processing_stats['success']}")
        logger.info("%s", f"  Skipped:         {self.processing_stats['skipped']}")
        logger.info("%s", f"  Errors:          {self.processing_stats['errors']}")
        logger.info("%s", f"  Blacklisted:     {self.processing_stats['blacklisted']}")
        logger.info("%s", "=" * 60)

        # Show blacklist summary
        bl_summary = self.blacklist.get_summary()
        if bl_summary['active'] > 0:
            logger.info("%s", f"\nBlacklist Summary ({bl_summary['active']} active):")
            for reason, count in bl_summary['by_reason'].items():
                logger.info("%s", f"  {reason}: {count}")

        # Show failed tickers for troubleshooting
        if self.failed_tickers:
            logger.info("%s", f"\n" + "-" * 60)
            logger.info("%s", f"FAILED TICKERS ({len(self.failed_tickers)}):")
            logger.info("%s", "-" * 60)
            for ticker, error_msg in self.failed_tickers:
                # Truncate long error messages
                if len(error_msg) > 80:
                    error_msg = error_msg[:77] + "..."
                logger.info("%s", f"  {ticker}: {error_msg}")
            logger.info("%s", "-" * 60)

        # Add failed tickers to stats for programmatic access
        self.processing_stats['failed_tickers'] = self.failed_tickers.copy()

        return self.processing_stats

    def _run_sequential(self, tickers: List[str], force_full: bool, prefer_ttm: bool):
        """
        Run pipeline sequentially (original behavior).
        
        Args:
            tickers: List of ticker symbols
            force_full: Force full data fetch
            prefer_ttm: Prefer TTM financial data
        """
        for i, ticker in enumerate(tickers, 1):
            try:
                logger.info("%s", f"\n[{i}/{len(tickers)}]")
                self.process_ticker(ticker, force_full, prefer_ttm)
            except KeyboardInterrupt:
                logger.warning("%s", "\n\n⚠️  Interrupted by user")
                break
            except Exception as e:
                error_msg = str(e)
                logger.error("%s", f"\n   ✗ Unexpected error: {error_msg}")
                traceback.print_exc()
                self._add_failed_ticker(ticker, f"Unexpected: {error_msg[:50]}")
                self.processing_stats['errors'] += 1

    def _run_parallel(self, tickers: List[str], force_full: bool, 
                      prefer_ttm: bool, max_workers: int):
        """
        Run pipeline with parallel processing using ThreadPoolExecutor.
        
        This provides significant speedup for I/O-bound operations like
        fetching data from yfinance and writing to the database.
        
        Args:
            tickers: List of ticker symbols
            force_full: Force full data fetch
            prefer_ttm: Prefer TTM financial data
            max_workers: Number of parallel workers
        """
        total = len(tickers)
        completed = 0

        logger.info("%s", f"\n🚀 Starting parallel processing with {max_workers} workers...")

        # Warm up yfinance session to avoid thread-safety issues during initial setup
        try:
            import yfinance as yf
            _warmup = yf.download(tickers[0] if tickers else 'AAPL', 
                                  period='1d', auto_adjust=True, progress=False)
            logger.info("%s", f"   ✓ Session initialized")
        except Exception:
            pass  # Non-critical, deduplication handles remaining edge cases

        # Install thread-local stdout wrapper for clean per-ticker output
        original_stdout = sys.stdout
        thread_local_stdout = _ThreadLocalStdout(original_stdout)
        sys.stdout = thread_local_stdout

        try:
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                # Submit all tasks with progress info
                future_to_ticker = {
                    executor.submit(
                        self._process_ticker_worker, 
                        ticker, 
                        force_full, 
                        prefer_ttm,
                        f"[{i}/{total}]"
                    ): ticker 
                    for i, ticker in enumerate(tickers, 1)
                }

                # Process results as they complete
                for future in as_completed(future_to_ticker):
                    ticker = future_to_ticker[future]
                    completed += 1

                    try:
                        ticker_result, success, error_msg = future.result()
                        if success:
                            logger.info("%s", f"   ✓ {ticker_result} completed ({completed}/{total})")
                        elif error_msg:
                            logger.error("%s", f"   ✗ {ticker_result} failed: {error_msg[:50]}")
                    except Exception as e:
                        logger.error("%s", f"   ✗ {ticker} exception: {e}")
                        self._update_stats('errors')

        except KeyboardInterrupt:
            logger.warning("%s", "\n\n⚠️  Interrupted by user - waiting for running tasks to complete...")
            # ThreadPoolExecutor will wait for running tasks on context exit
        finally:
            # Restore original stdout
            sys.stdout = original_stdout

    def retry_stale_tickers(self, stale_days_threshold: int = 7, prefer_ttm: bool = True) -> Dict:
        """
        Identify tickers whose latest price data is older than the threshold
        and re-process them to pick up any data that was missed due to
        transient API failures.
        
        Args:
            stale_days_threshold: Number of days without new data to consider stale
            prefer_ttm: Whether to prefer TTM financial data
            
        Returns:
            Dictionary with retry results
        """
        from sqlalchemy import text as sa_text

        logger.info("%s", f"\n{'='*60}")
        logger.info("%s", f"STALE TICKER RETRY (>{stale_days_threshold} days old)")
        logger.info("%s", f"{'='*60}")

        try:
            query = sa_text("""
                SELECT ticker, MAX(date) AS last_date,
                       DATEDIFF(CURDATE(), MAX(date)) AS days_stale
                FROM stock_price_data
                GROUP BY ticker
                HAVING days_stale > :threshold
                ORDER BY days_stale DESC
            """)
            stale_df = pd.read_sql(query, self.db_con, params={"threshold": stale_days_threshold})
        except Exception as e:
            logger.info("%s", f"  Error querying stale tickers: {e}")
            return {'retried': 0}

        if stale_df.empty:
            logger.info("%s", "  No stale tickers found.")
            return {'retried': 0}

        # Filter out blacklisted
        stale_tickers = filter_blacklisted(stale_df['ticker'].tolist())
        logger.info("%s", f"  Found {len(stale_tickers)} stale tickers to retry")

        retried = 0
        for ticker in stale_tickers:
            days = stale_df.loc[stale_df['ticker'] == ticker, 'days_stale'].iloc[0]
            logger.info("%s", f"\n  Retrying {ticker} ({days} days stale)...")
            try:
                self.process_ticker(ticker, force_full=False, prefer_ttm=prefer_ttm)
                retried += 1
            except Exception as e:
                logger.info("%s", f"  Error retrying {ticker}: {e}")

        logger.info("%s", f"\n  Retried {retried}/{len(stale_tickers)} stale tickers.")
        return {'retried': retried, 'total_stale': len(stale_tickers)}


def main():
    """Main entry point with CLI argument parsing."""
    configure_orchestrator_logging(logging.INFO)
    parser = argparse.ArgumentParser(
        description='Stock Data Orchestrator - Fetch and process stock market data'
    )
    parser.add_argument(
        '--indices', '-i',
        nargs='+',
        default=['C25', 'SP500', 'DAX40', 'CAC40', 'FTSE100', 'AEX25', 'SMI', 'FTSEMIB', 'IBEX35', 'BEL20', 'ATX'],
        help='Index codes to fetch (e.g., C25 SP500 DAX40)'
    )
    parser.add_argument(
        '--ticker', '-t',
        nargs='+',
        help='Specific ticker(s) to process'
    )
    parser.add_argument(
        '--update-only', '-u',
        action='store_true',
        help='Only update existing tickers in database'
    )
    parser.add_argument(
        '--force-full', '-f',
        action='store_true',
        help='Force full data fetch (not incremental)'
    )
    parser.add_argument(
        '--no-ttm',
        action='store_true',
        help='Use annual data instead of TTM'
    )
    parser.add_argument(
        '--no-market-indices',
        action='store_true',
        help='Exclude market indices (^VIX, ^GSPC, etc.)'
    )
    parser.add_argument(
        '--list-indices',
        action='store_true',
        help='List available indices and exit'
    )
    parser.add_argument(
        '--show-blacklist',
        action='store_true',
        help='Show blacklisted tickers and exit'
    )
    parser.add_argument(
        '--force-wikipedia',
        action='store_true',
        help='Force fresh Wikipedia fetch (ignore monthly cache)'
    )
    parser.add_argument(
        '--show-fetch-status',
        action='store_true',
        help='Show Wikipedia fetch status and exit'
    )
    parser.add_argument(
        '--no-parallel',
        action='store_true',
        help='Disable parallel processing (parallel is enabled by default)'
    )
    parser.add_argument(
        '--workers', '-w',
        type=int,
        default=5,
        help='Number of parallel workers (default: 5, max: 10)'
    )
    parser.add_argument(
        '--retry-stale',
        type=int,
        nargs='?',
        const=7,
        default=None,
        metavar='DAYS',
        help='Retry tickers with no new price data for N days (default: 7)'
    )

    args = parser.parse_args()

    # Handle info commands
    if args.show_fetch_status:
        orchestrator = StockDataOrchestrator(indices=args.indices)
        status = orchestrator.get_monthly_fetch_status()
        logger.info("%s", "\n" + "="*60)
        logger.info("%s", "WIKIPEDIA FETCH STATUS")
        logger.info("%s", "="*60)
        logger.info("%s", f"Status: {status['status']}")
        if status.get('last_fetch'):
            logger.info("%s", f"Last fetch: {status['last_fetch']}")
            logger.info("%s", f"Month: {status.get('last_fetch_month', 'N/A')}")
            logger.info("%s", f"Indices fetched: {', '.join(status.get('indices_fetched', []))}")
        logger.info("%s", f"Will fetch Wikipedia on next run: {'Yes' if status.get('will_fetch_wikipedia', status.get('will_fetch', True)) else 'No (using database)'}")
        logger.info("%s", "="*60)
        logger.info("%s", "\nTo force a fresh Wikipedia fetch, use: --force-wikipedia")
        return

    if args.list_indices:
        logger.info("%s", "\n" + "="*60)
        logger.info("%s", "AVAILABLE STOCK INDICES")
        logger.info("%s", "="*60)

        # Group indices by region
        regions = {
            'USA': ['SP500', 'NASDAQ100', 'DOW30', 'SP400', 'SP600', 'RUSSELL1000'],
            'Denmark': ['C25'],
            'Germany': ['DAX40'],
            'France': ['CAC40'],
            'UK': ['FTSE100'],
            'Netherlands': ['AEX25'],
            'Sweden': ['OMX30'],
            'Finland': ['OMXH25'],
            'Spain': ['IBEX35'],
            'Switzerland': ['SMI'],
            'Italy': ['FTSEMIB'],
            'Belgium': ['BEL20'],
            'Austria': ['ATX'],
            'Norway': ['OBX'],
            'Portugal': ['PSI20'],
            'Pan-European': ['STOXX50', 'STOXX600'],
        }

        fetcher = DynamicIndexFetcher()
        available = fetcher.get_available_indices()

        for region, codes in regions.items():
            valid_codes = [c for c in codes if c in available]
            if valid_codes:
                logger.info("%s", f"\n{region}:")
                for code in valid_codes:
                    logger.info("%s", f"  {code:12} {available[code]}")

        logger.info("%s", "\n" + "-"*60)
        logger.info("%s", "Market Indices (for benchmarking):")
        for name, symbol in fetcher.get_market_indices().items():
            logger.info("%s", f"  {name:12} {symbol}")

        logger.info("%s", "\n" + "-"*60)
        logger.info("%s", "Example commands:")
        logger.info("%s", "  # Fetch all European major indices:")
        logger.info("%s", "  python stock_orchestrator.py --indices DAX40 CAC40 FTSE100 AEX25 SMI FTSEMIB")
        logger.info("%s", "")
        logger.info("%s", "  # Fetch US + Scandinavia:")
        logger.info("%s", "  python stock_orchestrator.py --indices SP500 NASDAQ100 C25 OMX30 OMXH25")
        logger.info("%s", "")
        logger.info("%s", "  # Fetch everything (large dataset!):")
        logger.info("%s", "  python stock_orchestrator.py --indices SP500 NASDAQ100 DAX40 CAC40 FTSE100 C25 OMX30 SMI FTSEMIB AEX25")
        return

    if args.show_blacklist:
        manager = get_blacklist_manager()
        summary = manager.get_summary()
        logger.info("%s", "\nBlacklist Summary:")
        logger.info("%s", "-" * 40)
        logger.info("%s", f"Total entries: {summary['total']}")
        logger.info("%s", f"Active: {summary['active']}")
        logger.info("%s", f"By reason: {summary['by_reason']}")
        if summary['active'] > 0:
            logger.info("%s", "\nActive blacklisted tickers:")
            for ticker in summary['active_tickers']:
                details = manager.get_blacklist_details(ticker)
                logger.info("%s", f"  {ticker}: {details.get('reason')} - {details.get('details', '')[:40]}")
        return

    # Run orchestrator
    orchestrator = StockDataOrchestrator(
        indices=args.indices,
        include_market_indices=not args.no_market_indices
    )

    # Handle --retry-stale before normal run
    if args.retry_stale is not None:
        orchestrator.retry_stale_tickers(
            stale_days_threshold=args.retry_stale,
            prefer_ttm=not args.no_ttm
        )
        return

    if args.update_only:
        # Only process tickers already in database
        try:
            tickers = db_interactions.import_ticker_list()
            tickers = filter_blacklisted(tickers)
        except Exception as e:
            logger.info("%s", f"Error fetching database tickers: {e}")
            return
    else:
        tickers = args.ticker if args.ticker else None

    orchestrator.run(
        tickers=tickers,
        force_full=args.force_full,
        prefer_ttm=not args.no_ttm,
        force_wikipedia=args.force_wikipedia,
        parallel=not args.no_parallel,
        max_workers=args.workers
    )

def run_with_indices(indices=None, tickers=None, force_full=False, prefer_ttm=True, 
                     force_wikipedia=False, parallel=True, max_workers=5):
    """
    Run the orchestrator programmatically with specific indices.
    
    Use this function when calling from another module or in debugging mode.
    
    Args:
        Indices: List of index codes (e.g., ['SP500', 'DAX40', 'CAC40'])
        Default: ['SP500', 'DAX40', 'CAC40', 'FTSE100', 'AEX25', 'SMI', 'FTSEMIB', 'IBEX35', 'BEL20', 'ATX']
        Tickers: Optional list of specific tickers to process (overrides indices)
        Force_full: Force full data fetch (not incremental)
        Prefer_ttm: Prefer TTM financial data (default: True)
        Force_wikipedia: Force fresh Wikipedia fetch (ignore monthly cache)
        Parallel: Enable parallel processing for faster execution (default: True)
        Max_workers: Number of parallel workers (default: 5, max: 10)

    Returns:
        Dictionary with processing statistics

    Example:
        # Run with default European/US indices:
        from stock_orchestrator import run_with_indices
        stats = run_with_indices()

        # Run with specific indices:
        stats = run_with_indices(indices=['C25', 'OMX30'])

        # Run specific tickers:
        stats = run_with_indices(tickers=['AAPL', 'MSFT', 'GOOGL'])

        # Force Wikipedia refresh:
        stats = run_with_indices(force_wikipedia=True)

        # Run with parallel processing (faster):
        stats = run_with_indices(parallel=True, max_workers=5)

        # Run specific tickers in parallel:
        stats = run_with_indices(tickers=['AAPL', 'MSFT', 'GOOGL', 'AMZN'], parallel=True)
    """
    configure_orchestrator_logging(logging.INFO)

    if indices is None:
        indices = ['C25', 'SP500', 'DAX40', 'CAC40', 'FTSE100', 'AEX25', 'SMI', 'FTSEMIB', 'IBEX35', 'BEL20', 'ATX']

    orchestrator = StockDataOrchestrator(
        indices=indices,
        include_market_indices=True
    )

    return orchestrator.run(
        tickers=tickers,
        force_full=force_full,
        prefer_ttm=prefer_ttm,
        force_wikipedia=force_wikipedia,
        parallel=parallel,
        max_workers=max_workers
    )


if __name__ == "__main__":
    main()