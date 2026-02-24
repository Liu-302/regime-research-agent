"""
Regime Detection Module - Identifies market regimes using clustering and HMM
"""
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.preprocessing import StandardScaler
from hmmlearn import hmm
from typing import Tuple, Optional
import warnings
warnings.filterwarnings('ignore')


class RegimeDetector:
    """Detects market regimes using ML models"""
    
    def __init__(self, n_regimes: int = 3):
        """
        Initialize regime detector
        
        Args:
            n_regimes: Number of regimes to identify
        """
        self.n_regimes = n_regimes
        self.scaler = StandardScaler()
        self.kmeans_model = None
        self.hmm_model = None
        self.regime_labels = None
        
    def prepare_features(self, feature_matrix: pd.DataFrame) -> np.ndarray:
        """
        Normalize features for modeling
        
        Args:
            feature_matrix: DataFrame with features
            
        Returns:
            Normalized numpy array
        """
        # Select key features for regime detection
        key_features = [
            'Return_1d', 'Return_5d', 'Return_20d',
            'Volatility_5d', 'Volatility_10d', 'Volatility_20d',
            'Momentum_10d', 'Momentum_20d', 'Drawdown',
            'Return_Dispersion', 'Corr_Breakdown_Event', 'Corr_Breakdown_Delta',
            'Macro_Vol_Proxy_20d', 'Macro_Trend_Proxy_20d',
            'Liquidity_Shock_Score', 'Amihud_Proxy'
        ]
        
        # Filter available features
        available_features = [f for f in key_features if f in feature_matrix.columns]
        
        if len(available_features) < 3:
            raise ValueError("Insufficient features for regime detection")
        
        X = feature_matrix[available_features].fillna(0).values
        X_scaled = self.scaler.fit_transform(X)
        
        return X_scaled
    
    def fit_kmeans(self, feature_matrix: pd.DataFrame) -> pd.DataFrame:
        """
        Fit K-Means clustering and return regime labels
        
        Args:
            feature_matrix: DataFrame with features
            
        Returns:
            DataFrame with regime labels added
        """
        X = self.prepare_features(feature_matrix)
        
        # Fit K-Means
        self.kmeans_model = KMeans(n_clusters=self.n_regimes, random_state=42, n_init=10)
        self.regime_labels = self.kmeans_model.fit_predict(X)
        
        # Add labels to dataframe
        result = feature_matrix.copy()
        result['Regime'] = self.regime_labels
        
        return result
    
    def fit_hmm(self, feature_matrix: pd.DataFrame) -> pd.DataFrame:
        """
        Fit Hidden Markov Model and return regime labels

        Args:
            feature_matrix: DataFrame with features

        Returns:
            DataFrame with regime labels added
        """
        X = self.prepare_features(feature_matrix)

        # Fit HMM (Gaussian emissions)
        self.hmm_model = hmm.GaussianHMM(
            n_components=self.n_regimes,
            covariance_type="full",
            random_state=42,
            n_iter=100
        )
        self.hmm_model.fit(X)
        self.regime_labels = self.hmm_model.predict(X)

        # Add labels to dataframe
        result = feature_matrix.copy()
        result['Regime'] = self.regime_labels

        return result
    
    def detect_regimes(self, 
                       feature_matrix: pd.DataFrame,
                       method: str = 'kmeans') -> pd.DataFrame:
        """
        Detect regimes using specified method
        
        Args:
            feature_matrix: DataFrame with features
            method: 'kmeans' or 'hmm'
            
        Returns:
            DataFrame with regime labels
        """
        if method == 'kmeans':
            return self.fit_kmeans(feature_matrix)
        elif method == 'hmm':
            return self.fit_hmm(feature_matrix)
        else:
            raise ValueError(f"Unknown method: {method}")
    
    def characterize_regimes(self,
                            labeled_data: pd.DataFrame) -> pd.DataFrame:
        """
        Characterize each regime with statistics

        Args:
            labeled_data: DataFrame with Regime labels

        Returns:
            DataFrame with regime characteristics
        """
        regimes = []

        # Global avg volatility for relative ranking
        global_avg_vol = labeled_data['Volatility_5d'].mean()

        for regime_id in range(self.n_regimes):
            regime_data = labeled_data[labeled_data['Regime'] == regime_id]

            if len(regime_data) == 0:
                continue

            # Calculate statistics
            stats = {
                'Regime': regime_id,
                'Count': len(regime_data),
                'Avg_Return_1d': regime_data['Return_1d'].mean(),
                'Avg_Volatility_5d': regime_data['Volatility_5d'].mean(),
                'Avg_Drawdown': regime_data['Drawdown'].min(),
                'Avg_Momentum_20d': regime_data['Momentum_20d'].mean(),
                'Volatility_Rank': regime_data['Volatility_5d'].mean()
            }

            # Use relative ranking: regime vol > global_avg * 1.2 => high vol
            is_high_vol = stats['Avg_Volatility_5d'] > (global_avg_vol * 1.2)
            is_positive_return = stats['Avg_Return_1d'] > 0

            if is_positive_return and not is_high_vol:
                stats['Interpretation'] = 'Bullish (Steady)'
            elif not is_positive_return and is_high_vol:
                stats['Interpretation'] = 'Bearish (Crash)'
            elif abs(stats['Avg_Return_1d']) < (global_avg_vol * 0.1) and is_high_vol:
                stats['Interpretation'] = 'High Volatility/Choppy'
            elif not is_positive_return and not is_high_vol:
                stats['Interpretation'] = 'Bearish (Gradual)'
            else:
                stats['Interpretation'] = 'Mixed/Unclear'

            regimes.append(stats)

        return pd.DataFrame(regimes)
