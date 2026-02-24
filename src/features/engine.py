"""
Feature Engineering Module - Generates regime features from market data
"""
import pandas as pd
import numpy as np
from typing import List


class RegimeFeatureEngine:
    """Engineers features for regime detection"""
    
    def __init__(self):
        self.features = []
    
    def calculate_returns(self, data: pd.DataFrame, periods: List[int] = [1, 5, 20]) -> pd.DataFrame:
        """
        Calculate returns at different time horizons
        
        Args:
            data: DataFrame with 'Close' prices
            periods: List of return periods (1d, 5d, 20d)
            
        Returns:
            DataFrame with return features
        """
        df = data.copy()
        
        for period in periods:
            df[f'Return_{period}d'] = df['Close'].pct_change(periods=period)
            df[f'LogReturn_{period}d'] = np.log(df['Close'] / df['Close'].shift(period))
        
        return df
    
    def calculate_volatility(self, data: pd.DataFrame, windows: List[int] = [5, 10, 20]) -> pd.DataFrame:
        """
        Calculate rolling volatility (standard deviation of returns)
        
        Args:
            data: DataFrame with price data
            windows: List of rolling window sizes
            
        Returns:
            DataFrame with volatility features
        """
        df = data.copy()
        
        # First calculate daily returns
        df['Return_1d'] = df['Close'].pct_change()
        
        # Calculate rolling volatility
        for window in windows:
            df[f'Volatility_{window}d'] = df['Return_1d'].rolling(window=window).std()
        
        return df
    
    def calculate_momentum(self, data: pd.DataFrame, windows: List[int] = [10, 20, 50]) -> pd.DataFrame:
        """
        Calculate momentum indicators (price vs moving average)
        
        Args:
            data: DataFrame with price data
            windows: List of moving average windows
            
        Returns:
            DataFrame with momentum features
        """
        df = data.copy()
        
        for window in windows:
            df[f'MA_{window}d'] = df['Close'].rolling(window=window).mean()
            df[f'Momentum_{window}d'] = df['Close'] / df[f'MA_{window}d'] - 1
        
        return df
    
    def calculate_drawdown(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate drawdown from peak
        
        Args:
            data: DataFrame with price data
            
        Returns:
            DataFrame with drawdown feature
        """
        df = data.copy()
        df['Peak'] = df['Close'].expanding(min_periods=1).max()
        df['Drawdown'] = (df['Close'] - df['Peak']) / df['Peak']
        
        return df
    
    def calculate_correlation_features(self, data: pd.DataFrame, window: int = 20) -> pd.DataFrame:
        """
        Calculate correlation-based features (simplified)
        
        Args:
            data: DataFrame with price data
            window: Rolling window for correlation
            
        Returns:
            DataFrame with correlation features
        """
        df = data.copy()
        
        # Return autocorrelation as a proxy
        df['Return_1d'] = df['Close'].pct_change()
        df['Return_Autocorr'] = df['Return_1d'].rolling(window=window).apply(
            lambda x: x.autocorr(), raw=False
        )
        
        return df
    
    def calculate_return_dispersion(self, data: pd.DataFrame, window: int = 20) -> pd.DataFrame:
        """
        Calculate return dispersion - spread of returns around rolling mean.
        Captures deviation from local trend (high dispersion = regime uncertainty).
        
        Args:
            data: DataFrame with returns
            window: Rolling window size
            
        Returns:
            DataFrame with Return_Dispersion feature
        """
        df = data.copy()
        if 'Return_1d' not in df.columns:
            df['Return_1d'] = df['Close'].pct_change()
        rolling_mean = df['Return_1d'].rolling(window=window).mean()
        df['Return_Dispersion'] = (df['Return_1d'] - rolling_mean).abs().rolling(window=window).std()
        return df
    
    def calculate_correlation_breakdown(self, data: pd.DataFrame, window: int = 20) -> pd.DataFrame:
        """
        Calculate correlation breakdown events - when return autocorrelation
        drops sharply or turns negative (structure change / regime shift signal).
        
        Args:
            data: DataFrame with price data
            window: Rolling window for autocorrelation
            
        Returns:
            DataFrame with Corr_Breakdown_Event and Corr_Breakdown_Delta
        """
        df = data.copy()
        if 'Return_1d' not in df.columns:
            df['Return_1d'] = df['Close'].pct_change()
        if 'Return_Autocorr' not in df.columns:
            df['Return_Autocorr'] = df['Return_1d'].rolling(window=window).apply(
                lambda x: x.autocorr(), raw=False
            )
        # Delta: change in autocorrelation (structural break proxy)
        df['Corr_Breakdown_Delta'] = df['Return_Autocorr'].diff()
        # Binary event: autocorr < 0 or large negative delta
        df['Corr_Breakdown_Event'] = ((df['Return_Autocorr'] < 0) | (df['Corr_Breakdown_Delta'] < -0.2)).astype(float)
        return df
    
    def calculate_macro_proxy(self, data: pd.DataFrame, windows: List[int] = [10, 20]) -> pd.DataFrame:
        """
        Calculate macro proxy features from price data (no external macro APIs).
        - Vol_Proxy: annualized rolling vol (VIX-like)
        - Trend_Proxy: rolling return (growth/momentum proxy)
        
        Args:
            data: DataFrame with price data
            windows: Rolling windows
            
        Returns:
            DataFrame with macro proxy features
        """
        df = data.copy()
        if 'Return_1d' not in df.columns:
            df['Return_1d'] = df['Close'].pct_change()
        for w in windows:
            vol = df['Return_1d'].rolling(window=w).std()
            df[f'Macro_Vol_Proxy_{w}d'] = vol * np.sqrt(252) * 100  # Annualized %
            df[f'Macro_Trend_Proxy_{w}d'] = df['Close'].pct_change(periods=w)
        return df
    
    def calculate_liquidity_shock(self, data: pd.DataFrame, window: int = 20,
                                  spike_threshold: float = 1.5) -> pd.DataFrame:
        """
        Calculate liquidity shock features.
        - Volume spike: ratio vs rolling mean
        - Amihud-like illiquidity: |return| / volume (spike = shock)
        
        Args:
            data: DataFrame with OHLCV
            window: Rolling window for volume baseline
            spike_threshold: Volume ratio threshold for shock
            
        Returns:
            DataFrame with Liquidity_Shock_Score and Amihud_Proxy
        """
        df = data.copy()
        if 'Return_1d' not in df.columns:
            df['Return_1d'] = df['Close'].pct_change()
        if 'Volume' in df.columns:
            vol_ma = df['Volume'].rolling(window=window).mean().replace(0, np.nan)
            df['Volume_MA_20d'] = df['Volume'].rolling(window=window).mean()
            df['Volume_Ratio'] = df['Volume'] / vol_ma
            # Shock score: excess volume ratio when > threshold
            df['Liquidity_Shock_Score'] = np.where(
                df['Volume_Ratio'] > spike_threshold,
                df['Volume_Ratio'] - spike_threshold,
                0
            )
            # Amihud illiquidity proxy: |return| / (volume/1e6), spike = low liquidity event
            df['Amihud_Proxy'] = df['Return_1d'].abs() / (df['Volume'] / 1e6 + 1e-6)
        else:
            df['Liquidity_Shock_Score'] = 0
            df['Amihud_Proxy'] = 0
        return df
    
    def generate_all_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Generate all regime features
        
        Args:
            data: DataFrame with OHLCV data
            
        Returns:
            DataFrame with all features
        """
        df = data.copy()
        
        # Calculate returns
        df = self.calculate_returns(df)
        
        # Calculate volatility
        df = self.calculate_volatility(df)
        
        # Calculate momentum
        df = self.calculate_momentum(df)
        
        # Calculate drawdown
        df = self.calculate_drawdown(df)
        
        # Calculate correlation features
        df = self.calculate_correlation_features(df)
        
        # Return dispersion, correlation breakdown, macro proxy, liquidity shock
        df = self.calculate_return_dispersion(df)
        df = self.calculate_correlation_breakdown(df)
        df = self.calculate_macro_proxy(df)
        df = self.calculate_liquidity_shock(df)
        
        return df
    
    def get_feature_matrix(self, data: pd.DataFrame, dropna: bool = True) -> pd.DataFrame:
        """
        Get feature matrix for modeling (exclude original price columns)
        
        Args:
            data: DataFrame with all features
            dropna: Whether to drop NaN values
            
        Returns:
            Feature matrix DataFrame
        """
        # Columns to exclude (original price/volume columns)
        exclude_cols = ['Open', 'High', 'Low', 'Close', 'Adj Close', 'Volume', 'Peak']
        
        feature_cols = [col for col in data.columns if col not in exclude_cols]
        feature_matrix = data[feature_cols].copy()
        
        if dropna:
            feature_matrix = feature_matrix.dropna()
        
        return feature_matrix
