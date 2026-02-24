"""
Analytics Module - Evaluates regime performance and boundaries
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
import matplotlib.pyplot as plt
import seaborn as sns


class RegimeEvaluator:
    """Evaluates regime detection results"""
    
    def __init__(self):
        self.results = {}
    
    def evaluate_regime_performance(self, 
                                   labeled_data: pd.DataFrame,
                                   price_data: pd.DataFrame) -> Dict:
        """
        Evaluate performance characteristics of each regime
        
        Args:
            labeled_data: DataFrame with Regime labels
            price_data: Original price data
            
        Returns:
            Dictionary with performance metrics
        """
        # Merge labels with price data (labeled_data has Regime + features e.g. Volatility_5d)
        # Drop Close from labeled_data if present to avoid column overlap
        to_merge = labeled_data.drop(columns=['Close'], errors='ignore')
        merged = to_merge.join(price_data['Close'], how='inner')
        
        results = {}
        for regime_id in sorted(merged['Regime'].unique()):
            regime_data = merged[merged['Regime'] == regime_id]
            
            if len(regime_data) < 5:
                continue
            
            # Calculate cumulative returns in this regime
            regime_data = regime_data.copy()
            regime_data['Regime_Return'] = regime_data['Close'].pct_change()
            cumulative_return = (1 + regime_data['Regime_Return'].fillna(0)).prod() - 1
            
            # Sharpe ratio (simplified)
            returns = regime_data['Regime_Return'].dropna()
            sharpe = returns.mean() / returns.std() * np.sqrt(252) if returns.std() > 0 else 0
            
            # Max drawdown in regime
            cumulative = (1 + returns.fillna(0)).cumprod()
            running_max = cumulative.expanding(min_periods=1).max()
            drawdown = (cumulative - running_max) / running_max
            max_dd = drawdown.min()
            
            # Avg_Volatility_5d from feature data (for LLM/report)
            avg_vol_5d = float(regime_data['Volatility_5d'].mean()) if 'Volatility_5d' in regime_data.columns else 0.0
            
            results[regime_id] = {
                'Cumulative Return': float(cumulative_return),
                'Sharpe Ratio': float(sharpe),
                'Max Drawdown': float(max_dd),
                'Duration (days)': int(len(regime_data)),
                'Avg Daily Return': float(returns.mean()),
                'Avg_Volatility_5d': avg_vol_5d
            }
        
        return results
    
    def analyze_regime_transitions(self, 
                                   labeled_data: pd.DataFrame) -> np.ndarray:
        """
        Build transition matrix between regimes
        
        Args:
            labeled_data: DataFrame with Regime labels
            
        Returns:
            Transition matrix
        """
        labels = labeled_data['Regime'].dropna().values
        n_regimes = len(np.unique(labels))
        
        # Initialize transition matrix
        transition_matrix = np.zeros((n_regimes, n_regimes))
        
        # Count transitions
        for i in range(len(labels) - 1):
            from_regime = int(labels[i])
            to_regime = int(labels[i + 1])
            transition_matrix[from_regime, to_regime] += 1
        
        # Normalize to probabilities
        row_sums = transition_matrix.sum(axis=1, keepdims=True)
        transition_matrix = np.divide(transition_matrix, row_sums, 
                                     where=row_sums!=0)
        
        return transition_matrix.tolist()  # Convert to list for JSON serialization
    
    def identify_regime_boundaries(self, 
                                   labeled_data: pd.DataFrame,
                                   min_duration: int = 10) -> List[Dict]:
        """
        Identify regime switches with duration info
        
        Args:
            labeled_data: DataFrame with Regime labels
            min_duration: Minimum days for a regime to be considered valid
            
        Returns:
            List of regime periods
        """
        labels = labeled_data['Regime'].dropna()
        dates = labels.index
        
        regime_periods = []
        current_regime = labels.iloc[0]
        start_date = dates[0]
        current_duration = 1
        
        for i in range(1, len(labels)):
            if labels.iloc[i] != current_regime:
                # End of current regime
                if current_duration >= min_duration:
                    regime_periods.append({
                        'Regime': int(current_regime),
                        'Start': start_date,
                        'End': dates[i-1],
                        'Duration': current_duration
                    })
                
                # Start new regime
                current_regime = labels.iloc[i]
                start_date = dates[i]
                current_duration = 1
            else:
                current_duration += 1
        
        # Don't forget the last regime
        if current_duration >= min_duration:
            regime_periods.append({
                'Regime': int(current_regime),
                'Start': start_date,
                'End': dates[-1],
                'Duration': current_duration
            })
        
        return regime_periods
    
    def generate_summary_stats(self,
                               labeled_data: pd.DataFrame,
                               price_data: pd.DataFrame) -> Dict:
        """
        Generate comprehensive summary statistics
        
        Args:
            labeled_data: DataFrame with Regime labels
            price_data: Original price data
            
        Returns:
            Dictionary with summary statistics
        """
        # Performance metrics
        performance = self.evaluate_regime_performance(labeled_data, price_data)
        
        # Transition matrix - ensure it's a list of lists
        transition_matrix = self.analyze_regime_transitions(labeled_data)
        transition_matrix_list = transition_matrix.tolist() if hasattr(transition_matrix, 'tolist') else transition_matrix
        
        # Regime periods
        regime_periods = self.identify_regime_boundaries(labeled_data)
        
        # Regime distribution - ensure keys are strings
        regime_distribution = {str(k): v for k, v in labeled_data['Regime'].value_counts().to_dict().items()}
        
        # Calculate summary statistics
        if len(regime_periods) > 0:
            total_switches = len(regime_periods) - 1
            avg_duration = float(sum(p['Duration'] for p in regime_periods) / len(regime_periods))
        else:
            total_switches = 0
            avg_duration = 0.0

        summary = {
            'performance_by_regime': performance,
            'transition_matrix': transition_matrix_list,
            'regime_periods': regime_periods,
            'regime_distribution': regime_distribution,
            'total_regime_switches': int(total_switches),
            'avg_regime_duration': float(avg_duration)
        }

        return summary
