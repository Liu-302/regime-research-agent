"""
Alpha Vantage Data Fetcher - Free API with daily 500 requests limit
"""
import requests
import pandas as pd
import os
from datetime import datetime, timedelta
from typing import Optional, List


class AlphaVantageFetcher:
    """Fetches market data from Alpha Vantage API (Free: 500 requests/day)"""

    def __init__(self, api_key: str = None):
        self.api_key = api_key or os.getenv("ALPHA_VANTAGE_API_KEY")
        self.base_url = "https://www.alphavantage.co/query"
        self.default_ticker = "SPY"  # SPY ETF (S&P 500)
        self.default_start_date = "2024-01-01"
        self.default_end_date = datetime.now().strftime('%Y-%m-%d')
        
        if not self.api_key:
            raise ValueError(
                "Alpha Vantage API key is required!\n"
                "Get your free API key at: https://www.alphavantage.co/support/#api-key\n"
                "Then set it in your .env file as ALPHA_VANTAGE_API_KEY=your_key_here"
            )

    def fetch_data(self,
                   ticker: str = None,
                   period: str = None,
                   start_date: str = None,
                   end_date: str = None) -> pd.DataFrame:
        """
        Fetch daily stock data from Alpha Vantage

        Args:
            ticker: Stock symbol (use "SPY" instead of "^GSPC")
            period: Not used (kept for compatibility)
            start_date: Start date in 'YYYY-MM-DD' format
            end_date: End date in 'YYYY-MM-DD' format

        Returns:
            DataFrame with OHLCV data
        """
        ticker = ticker or self.default_ticker

        print(f"   [AlphaVantage] Fetching {ticker}...")

        params = {
            "function": "TIME_SERIES_DAILY",
            "symbol": ticker,
            "outputsize": "compact",  # Get recent 100 data points (free tier)
            "apikey": self.api_key
        }

        try:
            response = requests.get(self.base_url, params=params)
            data = response.json()

            # Check API error
            if "Time Series (Daily)" not in data:
                error_msg = data.get('Note', data.get('Error Message', 'Unknown error'))
                if "call frequency" in error_msg:
                    raise ValueError(f"API Rate Limit Exceeded: Free tier allows 5 calls per minute. Please wait.")
                raise ValueError(f"API Error: {error_msg}")

            time_series = data["Time Series (Daily)"]

            # Convert to DataFrame
            df = pd.DataFrame.from_dict(time_series, orient="index")
            df.index = pd.to_datetime(df.index)
            df = df.sort_index()

            # Rename columns
            df.columns = ["Open", "High", "Low", "Close", "Volume"]
            df = df.astype(float)

            # Filter by date
            if start_date:
                df = df[df.index >= pd.to_datetime(start_date)]
            if end_date:
                df = df[df.index <= pd.to_datetime(end_date)]

            if df.empty:
                raise ValueError(f"No data found for the specified date range")

            print(f"   [AlphaVantage] Successfully fetched {len(df)} records")
            return df

        except requests.exceptions.RequestException as e:
            raise RuntimeError(f"Network error: {str(e)}")

    def fetch_multiple_tickers(self, tickers: List[str], **kwargs) -> dict:
        """
        Fetch data for multiple tickers (with rate limiting)

        Args:
            tickers: List of ticker symbols
            **kwargs: Additional parameters (start_date, end_date, etc.)

        Returns:
            Dictionary with tickers as keys and DataFrames as values
        """
        results = {}
        for ticker in tickers:
            try:
                # Alpha Vantage free tier has 5 calls/minute limit
                # Add delay to stay within limits
                import time
                time.sleep(12)  # 5 calls/minute limit

                data = self.fetch_data(ticker, **kwargs)
                results[ticker] = data
                print(f"   [OK] Fetched {ticker}")
            except Exception as e:
                print(f"   [ERROR] Failed to fetch {ticker}: {str(e)}")
                results[ticker] = None

        return results
