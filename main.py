"""
Main Entry Point - Run the Regime Research Agent (Auto Daily Runner)
"""
from datetime import datetime, timedelta
from dotenv import load_dotenv  # type: ignore[import-untyped]
from src.agents.regime_agent import RegimeResearchAgent
import signal
import sys

load_dotenv()

# Configuration - Modify these values as needed by programmers
CONFIG = {
    # Basic settings
    'ticker': "SPY",  # Fixed ticker (SPY ETF for S&P 500)
    'detection_method': 'kmeans',  # Default: 'kmeans', can be changed to 'hmm' manually
    'n_regimes': 3,  # Number of regimes to detect (2-5)
    'use_llm': True,  # Enable AI analysis
    
    # Date range settings
    'use_last_year': True,  # Use last year's data (True) or custom range (False)
    'custom_start_date': None,  # Set custom start date if use_last_year is False
    
    # LLM settings
    'llm_model': "claude-3-5-sonnet-20241022",
    'llm_provider': "anthropic",
    
    # Timing settings - Manual run only
    'run_immediately': False,  # Run only when user executes the script
}

def get_date_range():
    """Get the date range for analysis"""
    end_date = datetime.now().strftime('%Y-%m-%d')
    
    if CONFIG['use_last_year']:
        # Calculate last year's start date
        current_year = datetime.now().year
        start_date = f"{current_year - 1}-01-01"
    else:
        # Use custom date range
        start_date = CONFIG['custom_start_date'] or "2024-01-01"
    
    return start_date, end_date

def run_analysis():
    """Run the complete analysis pipeline"""
    print("\n" + "=" * 60)
    print("MARKET REGIME RESEARCH AGENT - DAILY ANALYSIS")
    print("=" * 60)
    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] Starting analysis...")
    
    # Get date range
    start_date, end_date = get_date_range()
    
    try:
        # Initialize the agent with configured parameters
        agent = RegimeResearchAgent(
            llm_model=CONFIG['llm_model'],
            llm_provider=CONFIG['llm_provider'],
            n_regimes=CONFIG['n_regimes'],
            detection_method=CONFIG['detection_method']
        )

        # Run the complete pipeline
        results = agent.run_full_pipeline(
            ticker=CONFIG['ticker'],
            start_date=start_date,
            end_date=end_date,
            use_llm=CONFIG['use_llm']
        )

        # Print summary
        if 'report' in results and results['report']['status'] == 'success':
            print("\n[OK] Daily analysis complete!")
            print(f"  Current regime: Regime {results['report']['latest_regime']}")
            print(f"  Report saved to: {results['report']['report_path']}")
            print(f"  JSON data saved to: {results['report']['json_path']}")
        else:
            print("\n[X] Analysis failed")
            print(f"  Error: {results.get('report', {}).get('message', 'Unknown error')}")
            
    except Exception as e:
        print(f"\n[X] Critical error during analysis: {str(e)}")
    
    print("=" * 60)

def signal_handler(sig, frame):
    """Handle graceful shutdown"""
    print("\n[INFO] Exiting...")
    sys.exit(0)

def main():
    """Main function - run analysis manually"""
    # Register signal handler
    signal.signal(signal.SIGINT, signal_handler)
    
    print("\n" + "=" * 60)
    print("MARKET REGIME RESEARCH AGENT - MANUAL ANALYSIS")
    print("=" * 60)
    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] Starting manual analysis...")
    
    # Run the analysis
    run_analysis()
    
    print("\n[INFO] Analysis complete. Exiting...")
    sys.exit(0)

if __name__ == "__main__":
    main()
