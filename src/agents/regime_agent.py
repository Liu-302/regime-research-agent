"""
Autonomous Research Agent - LangGraph-based regime detection pipeline

Uses LangGraph StateGraph to orchestrate:
1. Data fetching
2. Feature engineering
3. Regime detection (clustering/HMM)
4. Performance evaluation
5. Automated report generation
"""
import os
import json
from dotenv import load_dotenv
from typing import Dict, Optional, Literal, TypedDict, Any

# LangGraph imports
from langgraph.graph import StateGraph, END

# LangChain imports (for LLM)
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage

# Local imports
from src.data import AlphaVantageFetcher
from src.features.engine import RegimeFeatureEngine
from src.models.regime_detector import RegimeDetector
from src.analytics.evaluator import RegimeEvaluator
from src.reporting.generator import ReportGenerator

load_dotenv()


class RegimeState(TypedDict, total=False):
    """State schema for the LangGraph regime detection workflow"""
    # Input parameters
    ticker: str
    period: Optional[str]
    start_date: Optional[str]
    end_date: Optional[str]
    use_llm: bool
    
    # Pipeline data (flow between nodes)
    raw_data: Any  # pd.DataFrame
    feature_data: Any  # pd.DataFrame
    labeled_data: Any  # pd.DataFrame
    summary_stats: Optional[Dict]
    
    # Accumulated results per step
    results: Dict
    
    # Final output
    report_path: Optional[str]
    json_path: Optional[str]
    latest_regime: Optional[int]


class RegimeResearchAgent:
    """
    Autonomous ML Research Agent for Market Regime Detection
    
    Built with LangGraph StateGraph - a true agentic workflow with:
    - Explicit state flow between nodes
    - Conditional routing on errors
    - Compilable, traceable execution graph
    """
    
    def __init__(self,
                 llm_model: str = "claude-3-5-sonnet-20241022",
                 n_regimes: int = 3,
                 detection_method: Literal['kmeans', 'hmm'] = 'kmeans',
                 llm_provider: str = "anthropic"):
        """
        Initialize the research agent and build the LangGraph workflow
        """
        base_url = os.getenv("BASE_URL")

        if llm_provider == "anthropic":
            self.llm = ChatAnthropic(
                model=llm_model,
                temperature=0.1,
                api_key=os.getenv("ANTHROPIC_API_KEY"),
                base_url=base_url
            )
        elif llm_provider == "openai":
            self.llm = ChatOpenAI(
                model=llm_model,
                temperature=0.1,
                api_key=os.getenv("OPENAI_API_KEY"),
                base_url=base_url
            )
        else:
            raise ValueError(f"Unsupported provider: {llm_provider}")
        
        # Pipeline components
        self.data_fetcher = AlphaVantageFetcher()
        self.feature_engine = RegimeFeatureEngine()
        self.regime_detector = RegimeDetector(n_regimes=n_regimes)
        self.evaluator = RegimeEvaluator()
        self.report_generator = ReportGenerator()
        
        self.n_regimes = n_regimes
        self.detection_method = detection_method
        
        # Build and compile the LangGraph workflow
        self.graph = self._build_graph()
        self.compiled_app = self.graph.compile()
        
        print(f"RegimeResearchAgent initialized with LangGraph ({detection_method}, {n_regimes} regimes)")
    
    def _build_graph(self) -> StateGraph:
        """Build the LangGraph StateGraph with nodes and edges"""
        workflow = StateGraph(RegimeState)
        
        # --- Node definitions (each receives state, returns partial update) ---
        
        def fetch_node(state: RegimeState) -> Dict:
            """Node 1: Fetch market data"""
            ticker = state.get("ticker", "SPY")
            period = state.get("period")
            start_date = state.get("start_date")
            end_date = state.get("end_date")
            
            if start_date and end_date:
                print(f"\n[LangGraph Node: fetch] Fetching {ticker} ({start_date} to {end_date})...")
            else:
                print(f"\n[LangGraph Node: fetch] Fetching {ticker} ({period})...")
            
            try:
                raw_data = self.data_fetcher.fetch_data(
                    ticker=ticker,
                    period=period,
                    start_date=start_date,
                    end_date=end_date
                )
                print("[OK] Fetched {} rows".format(len(raw_data)))
                return {
                    "raw_data": raw_data,
                    "results": {
                        **state.get("results", {}),
                        "fetch": {"status": "success", "rows": len(raw_data)}
                    }
                }
            except Exception as e:
                print(f"[X] Fetch failed: {e}")
                return {
                    "results": {
                        **state.get("results", {}),
                        "fetch": {"status": "error", "message": str(e)}
                    }
                }
        
        def features_node(state: RegimeState) -> Dict:
            """Node 2: Generate regime features"""
            raw_data = state.get("raw_data")
            if raw_data is None:
                return {
                    "results": {
                        **state.get("results", {}),
                        "features": {"status": "error", "message": "No data available"}
                    }
                }
            
            print("\n[LangGraph Node: features] Generating regime features...")
            try:
                feature_data = self.feature_engine.generate_all_features(raw_data)
                print(f"[OK] Generated {len(feature_data.columns)} features")
                return {
                    "feature_data": feature_data,
                    "results": {
                        **state.get("results", {}),
                        "features": {"status": "success", "features": list(feature_data.columns)}
                    }
                }
            except Exception as e:
                print(f"[X] Features failed: {e}")
                return {
                    "results": {
                        **state.get("results", {}),
                        "features": {"status": "error", "message": str(e)}
                    }
                }
        
        def detect_node(state: RegimeState) -> Dict:
            """Node 3: Detect regimes (K-Means or HMM)"""
            feature_data = state.get("feature_data")
            if feature_data is None:
                return {
                    "results": {
                        **state.get("results", {}),
                        "regimes": {"status": "error", "message": "No features available"}
                    }
                }
            
            print(f"\n[LangGraph Node: detect] Detecting regimes using {self.detection_method}...")
            try:
                feature_matrix = self.feature_engine.get_feature_matrix(feature_data)
                labeled_data = self.regime_detector.detect_regimes(
                    feature_matrix,
                    method=self.detection_method
                )
                feature_data = feature_data.join(labeled_data['Regime'], how='inner')
                print(f"[OK] Detected {self.n_regimes} regimes")
                return {
                    "feature_data": feature_data,
                    "labeled_data": labeled_data,
                    "results": {
                        **state.get("results", {}),
                        "regimes": {
                            "status": "success",
                            "n_regimes": self.n_regimes,
                            "distribution": labeled_data['Regime'].value_counts().to_dict()
                        }
                    }
                }
            except Exception as e:
                print(f"[X] Detect failed: {e}")
                return {
                    "results": {
                        **state.get("results", {}),
                        "regimes": {"status": "error", "message": str(e)}
                    }
                }
        
        def evaluate_node(state: RegimeState) -> Dict:
            """Node 4: Evaluate regime performance"""
            labeled_data = state.get("labeled_data")
            raw_data = state.get("raw_data")
            if labeled_data is None or raw_data is None:
                return {
                    "results": {
                        **state.get("results", {}),
                        "evaluation": {"status": "error", "message": "No labeled data available"}
                    }
                }
            
            print("\n[LangGraph Node: evaluate] Evaluating regime performance...")
            try:
                summary_stats = self.evaluator.generate_summary_stats(labeled_data, raw_data)
                # Add human-readable regime names from characterize_regimes
                char_df = self.regime_detector.characterize_regimes(labeled_data)
                regime_names = {int(row['Regime']): row['Interpretation'] for _, row in char_df.iterrows()}
                summary_stats['regime_names'] = regime_names
                print(f"[OK] Total switches: {summary_stats['total_regime_switches']}, "
                      f"Avg duration: {summary_stats['avg_regime_duration']:.1f} days")
                return {
                    "summary_stats": summary_stats,
                    "results": {
                        **state.get("results", {}),
                        "evaluation": {"status": "success", "summary": summary_stats}
                    }
                }
            except Exception as e:
                print(f"[X] Evaluate failed: {e}")
                return {
                    "results": {
                        **state.get("results", {}),
                        "evaluation": {"status": "error", "message": str(e)}
                    }
                }
        
        def report_node(state: RegimeState) -> Dict:
            """Node 5: Generate research report"""
            summary_stats = state.get("summary_stats")
            labeled_data = state.get("labeled_data")
            ticker = state.get("ticker", "SPY")
            start_date = state.get("start_date")
            end_date = state.get("end_date")
            period = state.get("period")
            use_llm = state.get("use_llm", False)
            
            if summary_stats is None or labeled_data is None:
                return {
                    "results": {
                        **state.get("results", {}),
                        "report": {"status": "error", "message": "No evaluation results"}
                    }
                }
            
            print("\n[LangGraph Node: report] Generating research report...")
            try:
                latest_regime = int(labeled_data['Regime'].iloc[-1])
                period_str = period or (f"{start_date} to {end_date}" if start_date and end_date else "N/A")
                
                report = self.report_generator.generate_markdown_report(
                    summary_stats, ticker, period_str, latest_regime, self.detection_method
                )
                
                if use_llm:
                    report = self._add_llm_analysis(report, summary_stats, latest_regime)
                
                report_path = self.report_generator.save_report(report)
                json_output = self.report_generator.generate_json_output(summary_stats, ticker)
                json_path = report_path.replace('.md', '.json').replace('reports/', 'data/')
                os.makedirs('data', exist_ok=True)
                with open(json_path, 'w', encoding='utf-8') as f:
                    json.dump(json_output, f, indent=2, ensure_ascii=False)
                
                print(f"[OK] Report saved to {report_path}")
                print(f"[OK] JSON saved to {json_path}")
                
                return {
                    "report_path": report_path,
                    "json_path": json_path,
                    "latest_regime": latest_regime,
                    "results": {
                        **state.get("results", {}),
                        "report": {
                            "status": "success",
                            "report_path": report_path,
                            "json_path": json_path,
                            "latest_regime": latest_regime
                        }
                    }
                }
            except Exception as e:
                print(f"[X] Report failed: {e}")
                return {
                    "results": {
                        **state.get("results", {}),
                        "report": {"status": "error", "message": str(e)}
                    }
                }
        
        # --- Add nodes to the graph ---
        workflow.add_node("fetch", fetch_node)
        workflow.add_node("features", features_node)
        workflow.add_node("detect", detect_node)
        workflow.add_node("evaluate", evaluate_node)
        workflow.add_node("report", report_node)
        
        # --- Conditional routing: stop on error, else continue ---
        def route_after_fetch(state: RegimeState) -> str:
            if state.get("results", {}).get("fetch", {}).get("status") == "error":
                return "end"
            return "continue"
        
        def route_after_features(state: RegimeState) -> str:
            if state.get("results", {}).get("features", {}).get("status") == "error":
                return "end"
            return "continue"
        
        def route_after_detect(state: RegimeState) -> str:
            if state.get("results", {}).get("regimes", {}).get("status") == "error":
                return "end"
            return "continue"
        
        def route_after_evaluate(state: RegimeState) -> str:
            if state.get("results", {}).get("evaluation", {}).get("status") == "error":
                return "end"
            return "continue"
        
        # --- Set entry point and edges ---
        workflow.set_entry_point("fetch")
        workflow.add_conditional_edges("fetch", route_after_fetch, {"continue": "features", "end": END})
        workflow.add_conditional_edges("features", route_after_features, {"continue": "detect", "end": END})
        workflow.add_conditional_edges("detect", route_after_detect, {"continue": "evaluate", "end": END})
        workflow.add_conditional_edges("evaluate", route_after_evaluate, {"continue": "report", "end": END})
        workflow.add_edge("report", END)
        
        return workflow
    
    def _add_llm_analysis(self, report: str, summary_stats: Dict, latest_regime: int) -> str:
        """Use LLM to add analytical insights to the report"""
        latest_perf = summary_stats['performance_by_regime'].get(latest_regime, {})
        regime_name = summary_stats.get('regime_names', {}).get(latest_regime, '')
        if summary_stats.get('regime_periods'):
            p = summary_stats['regime_periods'][-1]
            period_info = f"{p['Duration']} days (started {p['Start'].strftime('%Y-%m-%d')})"
        else:
            period_info = "N/A"
        
        prompt = f"""You are a senior quantitative analyst specializing in market regime analysis.

Current Regime: {latest_regime} ({regime_name})
Current Period: {period_info}
- Cumulative Return: {latest_perf.get('Cumulative Return', 0):.2%}
- Sharpe Ratio: {latest_perf.get('Sharpe Ratio', 0):.2f}
- Max Drawdown: {latest_perf.get('Max Drawdown', 0):.2%}
- Avg Daily Return: {latest_perf.get('Avg Daily Return', 0):.4%}
- Volatility (5-day): {latest_perf.get('Avg_Volatility_5d', 0):.4f}
Total Regime Switches: {summary_stats['total_regime_switches']}
Average Regime Duration: {summary_stats['avg_regime_duration']:.1f} days

Classify this regime and provide brief insights on market state, risks, and forward-looking considerations."""
        
        try:
            response = self.llm.invoke([HumanMessage(content=prompt)])
            enhanced = report.replace(
                "## Executive Summary",
                f"## Executive Summary\n\n### AI Analyst Insights:\n{response.content}\n"
            )
            print("[OK] LLM analysis added")
            return enhanced
        except Exception as e:
            print(f"LLM analysis failed: {e}")
            return report
    
    def run_full_pipeline(self,
                         ticker: str = "SPY",
                         period: str = None,
                         start_date: str = None,
                         end_date: str = None,
                         use_llm: bool = False) -> Dict:
        """
        Run the complete research pipeline via LangGraph invocation
        
        The graph executes: fetch -> features -> detect -> evaluate -> report
        with conditional early exit on any step failure.
        """
        print("=" * 60)
        print("REGIME RESEARCH AGENT (LangGraph) - STARTING PIPELINE")
        print("=" * 60)
        
        initial_state: RegimeState = {
            "ticker": ticker,
            "period": period,
            "start_date": start_date,
            "end_date": end_date,
            "use_llm": use_llm,
            "results": {}
        }
        
        final_state = self.compiled_app.invoke(initial_state)
        
        print("\n" + "=" * 60)
        print("PIPELINE COMPLETE")
        print("=" * 60)
        
        # Return format compatible with existing main.py
        return {
            "fetch": final_state.get("results", {}).get("fetch", {}),
            "features": final_state.get("results", {}).get("features", {}),
            "regimes": final_state.get("results", {}).get("regimes", {}),
            "evaluation": final_state.get("results", {}).get("evaluation", {}),
            "report": final_state.get("results", {}).get("report", {
                "status": "success",
                "report_path": final_state.get("report_path"),
                "json_path": final_state.get("json_path"),
                "latest_regime": final_state.get("latest_regime")
            })
        }
    
    # --- Backward-compatible step methods (delegate to graph run) ---
    def step_fetch_data(self, ticker: str = "SPY", period: str = None,
                       start_date: str = None, end_date: str = None) -> Dict:
        """Legacy: run full pipeline and return fetch result"""
        results = self.run_full_pipeline(ticker, period, start_date, end_date, use_llm=False)
        return results.get("fetch", {})
    
    def step_generate_features(self) -> Dict:
        return {"status": "error", "message": "Use run_full_pipeline() with LangGraph"}
    
    def step_detect_regimes(self) -> Dict:
        return {"status": "error", "message": "Use run_full_pipeline() with LangGraph"}
    
    def step_evaluate(self) -> Dict:
        return {"status": "error", "message": "Use run_full_pipeline() with LangGraph"}
    
    def step_generate_report(self, ticker: str, period: str = None,
                            start_date: str = None, end_date: str = None,
                            use_llm: bool = False) -> Dict:
        results = self.run_full_pipeline(ticker, period, start_date, end_date, use_llm=use_llm)
        return results.get("report", {})
