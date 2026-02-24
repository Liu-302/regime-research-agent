# Regime Research Agent

## Project Overview

Regime Research Agent is a fully automated market regime identification and analysis system that uses machine learning to detect and identify different market states for investment decision support.

### Core Features
- **Automated Data Fetching**: Retrieves S&P 500 (SPY) from Alpha Vantage API
- **Feature Engineering**: Computes volatility, returns, momentum, drawdown, return dispersion, correlation breakdown, macro proxies, and liquidity shock metrics
- **ML Regime Detection**: Uses K-Means clustering or HMM for market regime segmentation
- **Performance Evaluation**: Evaluates performance characteristics and transition patterns of each regime
- **AI Research Reports**: Auto-generates structured Markdown reports

---

## System Architecture

### Core Workflow

The system has three layers: configuration, processing, and output.

**Configuration Layer**: User-defined analysis parameters
- Ticker: SPY (default)
- Detection method: K-Means or HMM
- Number of regimes: 3 (default)
- Date range: Default request "last-year-01-01 to today"; **Note**: Alpha Vantage free tier returns only ~100 recent trading days

**Processing Layer**: Automated data pipeline
1. Data fetching: Retrieve SPY history from Alpha Vantage API
2. Feature engineering: Compute returns, volatility, momentum, drawdown, and other features
3. Regime detection: Identify market states using K-Means or HMM
4. Performance evaluation: Analyze returns, risk, and transition characteristics per regime

**Output Layer**: Analysis results
- Markdown research reports
- JSON structured data

### Technical Architecture

Layered design:

**Application Layer** (main.py)
- User interface and orchestration

**Agent Layer** (src/agents/regime_agent.py) - **LangGraph**
- StateGraph-based agentic workflow
- 5 nodes: fetch, features, detect, evaluate, report
- Conditional early exit on errors
- Explicit state flow between nodes

**Component Layer** (src/)
- src/data/alpha_fetcher.py: Alpha Vantage API data fetching
- src/features/engine.py: Feature engineering (return dispersion, correlation breakdown, macro proxy, liquidity shock)
- src/models/regime_detector.py: K-Means and HMM regime detection
- src/analytics/evaluator.py: Regime performance evaluation (Avg_Volatility_5d, etc.)
- src/reporting/generator.py: Report generation (Data source: Alpha Vantage API)

### Data Pipeline

1. Fetch S&P 500 (SPY) or sector ETF daily data from Alpha Vantage API
2. Compute features:
   - Returns (1d/5d/20d), volatility (5d/10d/20d), momentum, drawdown
   - **Return dispersion**: Deviation from rolling mean
   - **Correlation breakdown**: Autocorrelation structural breaks
   - **Macro proxy**: Annualized volatility, trend proxy
   - **Liquidity shock**: Volume spikes, Amihud illiquidity
3. Build feature matrix
4. Cluster/identify regimes via K-Means or HMM
5. Label each trading day (Regime 0, 1, 2, ...)
6. Evaluate performance and transitions per regime
7. Generate AI-powered research report

---

## Quick Start

### Setup

1. Install dependencies
```bash
pip install -r requirements.txt
```

2. Configure environment variables

Copy `.env.example` to `.env` and fill in your API keys:
```bash
# Windows
copy .env.example .env

# Linux / Mac
cp .env.example .env
```

Edit `.env`:
- `ALPHA_VANTAGE_API_KEY`: Get free key at https://www.alphavantage.co/support/#api-key
- `ANTHROPIC_API_KEY`: Your Anthropic/Claude API key (or `OPENAI_API_KEY` if using OpenAI)
- `BASE_URL`: Proxy URL for non-US access (e.g. https://api.openai-proxy.org/anthropic)

### Run

1. Run the system
```bash
python main.py
```

2. Output
- Reports: `reports/`
- JSON: `data/`

---

## Project Structure

```
regime-research-agent/
├── main.py                      # Entry point
├── requirements.txt             # Python dependencies
├── .env                         # Environment variables (create from .env.example)
├── README.md                    # This file
├── data/                        # Output JSON
│   └── regime_report_*.json
├── reports/                     # Generated reports
│   └── regime_report_*.md
├── src/
│   ├── data/
│   │   └── alpha_fetcher.py     # Alpha Vantage API
│   ├── features/
│   │   └── engine.py            # Feature engineering
│   ├── models/
│   │   └── regime_detector.py   # K-Means / HMM
│   ├── analytics/
│   │   └── evaluator.py         # Performance evaluation
│   ├── reporting/
│   │   └── generator.py         # Report generation
│   └── agents/
│       └── regime_agent.py      # LangGraph agent
```
