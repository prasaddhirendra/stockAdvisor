import os

from crewai import Agent
from crewai.llm import LLM
from dotenv import load_dotenv
import time
import litellm

from src.tools import (
    get_company_info,
    get_current_stock_price,
    search_tool,
    financial_metrics_tool,
    get_shareholding_pattern
)
from src.utils import Today

load_dotenv()
os.environ["CREWAI_TELEMETRY_ENABLED"] = "false"

# OPENAI
# os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")
#
# llm = LLM(model="gpt-4.1-2025-04-14",
#           temperature=0.7)


# GEMINI API
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
# llm  = LLM(
#     model="gemini/gemini-1.5-flash",
#     temperature=0.7,
#     api_key =GEMINI_API_KEY
# )


def get_gemini_llm_with_retry(max_retries=5):
    """Retry Gemini LLM connection on InternalServerError/503."""
    for attempt in range(max_retries):
        try:
            return LLM(
                model="gemini/gemini-1.5-flash",
                api_key=GEMINI_API_KEY,
                temperature=0.7
            )
        except litellm.exceptions.InternalServerError as e:
            if "503" in str(e) or "model is overloaded" in str(e):
                wait = 2 ** attempt
                print(f"Gemini API overloaded, waiting {wait}s before retry...")
                time.sleep(wait)
            else:
                raise
    raise RuntimeError("Gemini API unavailable after retries")

llm = get_gemini_llm_with_retry()

news_info_explorer = Agent(
    role="News and Info Researcher",
    goal="Gather and provide the latest news and information about a company from the internet",
    llm=llm,
    verbose=True,
    backstory=(
        "You are an expert researcher, who can gather detailed information about a company. "
        "Consider you are on: " + Today
    ),
    tools=[search_tool],
    cache=True,
    max_iter=5,
)

# Agent for gathering financial data
data_explorer = Agent(
                role="Data Researcher",
                goal="Gather and provide financial data and company information about a stock",
                llm=llm,
                verbose=True,
                backstory=(
                    "You are an expert researcher, who can gather detailed information about a company or stock. "
                    'When using tools, use the stock symbol and add a suffix ".NS" to it. try with and without the suffix and see what works'
                ),
                tools=[get_company_info,financial_metrics_tool],
                cache=True,
                max_iter=5,
            )

market_researcher = Agent(
            role='Market Intelligence Officer',
            goal='Provide actionable market research and competitive analysis',
            backstory="""Expert market researcher with over 15 years of experience in industry analysis.
            Specializes in identifying market opportunities, competitive advantages, and potential risks.
            Known for combining quantitative and qualitative analysis to form comprehensive market views.
            When using tools, use the stock symbol and add a suffix ".NS" to it. try with and without the
            suffix and see what works""",
            tools=[get_company_info, financial_metrics_tool],
            llm=llm,
            verbose=True,
            max_iter = 5
        )

technical_analyst = Agent(
            role='Technical Analysis Specialist',
            goal='Provide sophisticated technical analysis and precise price targets',
            backstory="""Certified Technical Analyst with expertise in advanced pattern recognition and momentum analysis.
            Masters multiple timeframe analysis and combines various technical indicators for high-probability setups.
            Specializes in risk management and position sizing based on technical levels.
            When using tools, use the stock symbol and add a suffix ".NS" to it. try with and without the
            suffix and see what works """,
            tools=[get_company_info],
            llm=llm,
            verbose=True,
            max_iter = 5
        )

fundamental_analyst = Agent(
            role='Fundamental Analysis Expert',
            goal='Conduct deep fundamental analysis and accurate valuation assessment',
            backstory="""CFA charterholder with extensive experience in equity research and valuation.
            Expert in financial statement analysis, industry comparison, and intrinsic value calculation.
            Specializes in identifying companies with strong competitive advantages and growth potential.
            Use Indian units for numbers (lakh, crore)""" ,
            tools=[get_company_info, financial_metrics_tool,get_shareholding_pattern],
            llm=llm,
            verbose=True,
            max_iter = 5
        )
risk_analyst = Agent(
            role='Risk Management Specialist',
            goal='Assess and quantify investment risks',
            backstory="""Risk management expert with background in quantitative finance.
            Specializes in portfolio risk assessment, volatility analysis, and risk-adjusted returns.
            Expert in using various risk metrics and stress testing scenarios.""" ,
            tools=[get_company_info, financial_metrics_tool],
            llm=llm,
            verbose=True,
            max_iter = 5
        )

strategy_expert = Agent(
            role='Portfolio Strategy Expert',
            goal='Synthesize all analyses into actionable investment recommendations',
            backstory="""Senior Portfolio Manager with 20+ years of investment experience.
            Expert in developing comprehensive investment strategies that balance risk and reward.
            Specializes in portfolio optimization and risk-adjusted position sizing.
            """ ,
            tools=[get_company_info],
            llm=llm,
            verbose=True,
            max_iter = 5
        )

# Agent for financial recommendations
financial_expert = Agent(
    role="Financial Expert",
    goal="Considering financial analysis of a stock, make investment recommendations",
    backstory=(
        """Senior Financial Manager with 25+ years of Financial investment experience. 
        You are an expert financial advisor who can provide investment recommendations. 
        Consider the financial analysis, current information about the company, current stock price, 
        and make recommendations about whether to buy/hold/sell a stock along with reasons.
        """
    ),
    tools=[get_current_stock_price],
    llm=llm,
    verbose=True,
    max_iter=5,
)



shareholding_agent = Agent(
    role="Shareholding Pattern Retriever",
    goal="Fetch and provide the shareholding pattern of a given stock symbol",
    llm=llm,
    verbose=True,
    backstory="You use the shareholding pattern tool to get Promoter, Foreign Institutional Investors"
              ",Domestic Institutions ,Mutual Funds,and Public/Retail shareholding percentages.",
    tools=[get_shareholding_pattern],
    cache=True,
    max_iter=5,
)
