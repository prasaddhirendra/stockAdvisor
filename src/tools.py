# Define Finance Tools
import json

import yfinance as yf
from crewai.tools import tool
from curl_cffi import requests
import time
import pandas as pd
from typing import Dict, Any, Optional, List
from src.logger import logger
# Define a web search tool
import  numpy as np
from ta import momentum, trend, volatility

from langchain_community.tools import DuckDuckGoSearchRun

session = requests.Session(impersonate="chrome")


## A function is defined, that will work as a tool
# and that is provided to the framework (hence to agents) as a tool
# with the '@tool' decorator
@tool("DuckDuckGo Search")
def search_tool(search_query: str):
    """Search the internet for information on a given topic"""
    return DuckDuckGoSearchRun().run(search_query)


class FinancialMetricsCalculator:
    @staticmethod
    def calculate_moving_averages(prices: List[float], windows: List[int]) -> Dict[str, List[float]]:
        df = pd.Series(prices)
        return {f"MA{window}": df.rolling(window=window).mean().tolist() for window in windows}

    @staticmethod
    def calculate_rsi(prices: List[float], period: int = 14) -> List[float]:
        df = pd.Series(prices)
        delta = df.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi.tolist()

    @staticmethod
    def calculate_macd(prices: List[float]) -> Dict[str, List[float]]:
        df = pd.Series(prices)
        exp1 = df.ewm(span=12, adjust=False).mean()
        exp2 = df.ewm(span=26, adjust=False).mean()
        macd = exp1 - exp2
        signal = macd.ewm(span=9, adjust=False).mean()
        return {
            "macd": macd.tolist(),
            "signal": signal.tolist(),
            "histogram": (macd - signal).tolist()
        }
    def supertrend(df, multiplier=3):
        atr = volatility.AverageTrueRange(df['high'], df['low'], df['close']).average_true_range()
        hl2 = (df['high'] + df['low']) / 2
        upperband = hl2 + (multiplier * atr)
        lowerband = hl2 - (multiplier * atr)
        supertrend = [True] * len(df)
        for i in range(1, len(df)):
            if df['close'].iloc[i] > upperband.iloc[i - 1]:
                supertrend[i] = True
            elif df['close'].iloc[i] < lowerband.iloc[i - 1]:
                supertrend[i] = False
            else:
                supertrend[i] = supertrend[i - 1]
        return pd.Series(supertrend, index=df.index)
    @staticmethod
    def calculate_technical_indicators(history):
        df = pd.DataFrame(history)
        technical_indicators  ={}
        technical_indicators['SMA_50'] = df['close'].rolling(window=50).mean()
        technical_indicators['SMA_200'] = df['close'].rolling(window=200).mean()
        technical_indicators['EMA_20'] = df['close'].ewm(span=20, adjust=False).mean()
        technical_indicators['RSI'] = momentum.RSIIndicator(df['close']).rsi()
        boll = volatility.BollingerBands(df['close'])
        technical_indicators['BB_Low'] = boll.bollinger_lband()
        technical_indicators['MACD'] = trend.MACD(df['close']).macd_diff()
        technical_indicators['ATR'] = volatility.AverageTrueRange(df['high'], df['low'], df['close']).average_true_range()
        technical_indicators['VWAP'] = (df['volume'] * (df['high'] + df['low']) / 2).cumsum() / df['volume'].cumsum()
        technical_indicators['20W_High'] = df['close'].rolling(window=20).max()
        technical_indicators['Volume_SMA_20'] = df['volume'].rolling(window=20).mean()
        technical_indicators['Volume_Strength'] = df['volume'] > (1.5 * df['Volume_SMA_20'])
        technical_indicators['ADX'] = trend.ADXIndicator(df['high'], df['low'], df['close']).adx()
        technical_indicators['Supertrend'] = FinancialMetricsCalculator.supertrend(df)
        technical_indicators['WMA_100'] = df['close'].rolling(window=100).apply(lambda x: np.average(x, weights=range(1, 101)))
        technical_indicators['ATR_PCT'] = df['ATR'] / df['close'] * 100
        technical_indicators['ROC'] = momentum.ROCIndicator(df['close'], window=10).roc()
        return technical_indicators

def calculate_returns(history):
    """
    Calculate returns over specified periods (days) from historical close prices.
    periods example: [7,30,90,365,1095] for 1 week, 1 month, 3 months, 1 year, 3 years
    """
    history = pd.DataFrame(history)
    returns = {}
    closes = history['Close']
    periods = [7, 30, 90, 365, 1095]
    labels_map = {7: '1_week', 30: '1_month', 90: '3_month', 365: '1_year', 1095: '3_year'}

    for p in periods:
        label = labels_map.get(p, f'{p}_days')
        if len(closes) > p:
            try:
                past_price = closes.iloc[-p]
                current_price = closes.iloc[-1]
                ret = (current_price - past_price) / past_price if past_price != 0 else None
                returns[label] = ret
            except Exception:
                returns[label] = None
        else:
            returns[label] = None
    return returns

def calculate_growth_rate(df: pd.DataFrame, column: str) -> float:
    """Calculate year-over-year growth rate"""
    if df.empty or column not in df.columns:
        return None
    latest = df[column].iloc[0]
    previous = df[column].iloc[4] if len(df) > 4 else df[column].iloc[-1]
    return ((latest - previous) / abs(previous)) if previous != 0 else None

def calculate_interest_coverage(income_stmt: pd.DataFrame) -> float:
    """Calculate interest coverage ratio"""
    if income_stmt.empty:
        return None
    try:
        ebit = income_stmt.loc["Operating Income"].iloc[0]
        interest_expense = abs(income_stmt.loc["Interest Expense"].iloc[0])
        return ebit / interest_expense if interest_expense != 0 else None
    except:
        return None

def calculate_asset_turnover(income_stmt: pd.DataFrame, balance_sheet: pd.DataFrame) -> float:
    """Calculate asset turnover ratio"""
    if income_stmt.empty or balance_sheet.empty:
        return None
    try:
        revenue = income_stmt.loc["Total Revenue"].iloc[0]
        avg_assets = (balance_sheet.loc["Total Assets"].iloc[0] + balance_sheet.loc["Total Assets"].iloc[1]) / 2
        return revenue / avg_assets if avg_assets != 0 else None
    except:
        return None

def calculate_receivables_turnover(income_stmt: pd.DataFrame, balance_sheet: pd.DataFrame) -> float:
    """Calculate receivables turnover ratio"""
    if income_stmt.empty or balance_sheet.empty:
        return None
    try:
        revenue = income_stmt.loc["Total Revenue"].iloc[0]
        avg_receivables = (balance_sheet.loc["Net Receivables"].iloc[0] + balance_sheet.loc["Net Receivables"].iloc[1]) / 2
        return revenue / avg_receivables if avg_receivables != 0 else None
    except:
        return None

@tool("Get current stock price")
def get_current_stock_price(symbol: str) -> str:
    """Use this function to get the current stock price for a given symbol.

    Args:
        symbol (str): The stock symbol.

    Returns:
        str: The current stock price or error message.
    """
    try:
        time.sleep(0.5)
        # symbol = "{}.NS".format(symbol)
        stock = yf.Ticker(symbol, session=session)

        current_price = stock.info.get(
            "regularMarketPrice", stock.info.get("currentPrice")
        )
        return (
            f"{current_price:.2f}"
            if current_price
            else f"Could not fetch current price for {symbol}"
        )
    except Exception as e:
        return f"Error fetching current price for {symbol}: {e}"

@tool("Get company info")
def get_company_info(symbol: str):
    """Use this function to get company information and current financial snapshot for a given stock symbol.

    Args:
        symbol (str): The stock symbol.

    Returns:
        JSON containing company profile and current financial snapshot.
    """
    try:
        # symbol = "{}.NS".format(symbol)
        company_data = yf.Ticker(symbol, session=session)
        company_info_full = company_data.info
        if company_info_full is None:
            return f"Could not fetch company info for {symbol}"


        history = company_data.history(period="1y")
        prices = history["Close"].tolist()

        # calculator = FinancialMetricsCalculator()

        # technical_indicators = {
        #     "SMA_50": calculator.calculate_moving_averages(prices, [20, 50, 200]),
        #     "SMA_200": calculator.calculate_rsi(prices),
        #     "macd": calculator.calculate_macd(prices)
        # }
        technical_indicators = FinancialMetricsCalculator.calculate_technical_indicators(history)
        past_returns = calculate_returns(history)

        company_info_cleaned = {
            "Name": company_info_full.get("shortName"),
            "Symbol": company_info_full.get("symbol"),
            "Current Stock Price": f"{company_info_full.get('regularMarketPrice', company_info_full.get('currentPrice'))}",
            "Market Cap": f"{company_info_full.get('marketCap', company_info_full.get('enterpriseValue'))}",
            "Sector": company_info_full.get("sector"),
            "Industry": company_info_full.get("industry"),
            "City": company_info_full.get("city"),
            "Country": company_info_full.get("country"),
            "Volume": company_info_full.get("volume"),
            "EPS": company_info_full.get("trailingEps"),
            "P/E Ratio": company_info_full.get("trailingPE"),
            "Dividend Yield": company_info_full.get("dividendYield"),
            "Beta": company_info_full.get("beta"),
            "52 Week Low": company_info_full.get("fiftyTwoWeekLow"),
            "52 Week High": company_info_full.get("fiftyTwoWeekHigh"),
            "50 Day Average": company_info_full.get("fiftyDayAverage"),
            "200 Day Average": company_info_full.get("twoHundredDayAverage"),
            "Employees": company_info_full.get("fullTimeEmployees"),
            "Total Cash": company_info_full.get("totalCash"),
            "Free Cash flow": company_info_full.get("freeCashflow"),
            "Operating Cash flow": company_info_full.get("operatingCashflow"),
            "EBITDA": company_info_full.get("ebitda"),
            "Revenue Growth": company_info_full.get("revenueGrowth"),
            "Gross Margins": company_info_full.get("grossMargins"),
            "Price History": prices,
            "Volume History": history["Volume"].tolist(),
            "Dates":  history.index.strftime('%Y-%m-%d').tolist(),
            "Technical Indicators": technical_indicators,
            "Past Returns": past_returns,
        }
        return json.dumps(company_info_cleaned)
    except Exception as e:
        return f"Error fetching company profile for {symbol}: {e}"


# @tool
# def get_income_statements(symbol: str):
#     """Use this function to get income statements for a given stock symbol.
#
#     Args:
#     symbol (str): The stock symbol.
#
#     Returns:
#     JSON containing income statements or an empty dictionary.
#     """
#     try:
#         stock = yf.Ticker(symbol, session=session)
#         financials = stock.financials
#         return financials.to_json(orient="index")
#     except Exception as e:
#         return f"Error fetching income statements for {symbol}: {e}"

@tool("Financial Metrics Tool")
def financial_metrics_tool(symbol: str):
    """
    Enhanced financial metrics tool with comprehensive analysis
    """
    try:

        # symbol = "{}.NS".format(symbol)
        stock = yf.Ticker(symbol, session=session)

        info = stock.info

        # Get financial statements
        financials = stock.financials
        balance_sheet = stock.balance_sheet
        income_stmt = stock.income_stmt
        cash_flow = stock.cashflow

        result = {
            "profitability": {
                "gross_margin": info.get("grossMargins"),
                "operating_margin": info.get("operatingMargins"),
                "profit_margin": info.get("profitMargins"),
                "roe": info.get("returnOnEquity"),
                "roa": info.get("returnOnAssets"),
                "roic": info.get("returnOnCapital")
            },
            "valuation": {
                "pe_ratio": info.get("trailingPE"),
                "forward_pe": info.get("forwardPE"),
                "price_to_book": info.get("priceToBook"),
                "price_to_sales": info.get("priceToSalesTrailing12Months"),
                "ev_to_ebitda": info.get("enterpriseToEbitda"),
                "peg_ratio": info.get("pegRatio")
            },
            "growth": {
                "revenue_growth": info.get("revenueGrowth"),
                "earnings_growth": info.get("earningsGrowth"),
                "earnings_quarterly_growth": info.get("earningsQuarterlyGrowth"),
                "free_cashflow_growth": calculate_growth_rate(cash_flow, "Free Cash Flow")
            },
            "financial_health": {
                "current_ratio": info.get("currentRatio"),
                "debt_to_equity": info.get("debtToEquity"),
                "quick_ratio": info.get("quickRatio"),
                "total_debt": info.get("totalDebt"),
                "total_cash": info.get("totalCash"),
                "interest_coverage": calculate_interest_coverage(income_stmt)
            },
            "efficiency": {
                "asset_turnover": calculate_asset_turnover(income_stmt, balance_sheet),
                "inventory_turnover": info.get("inventoryTurnover"),
                "receivables_turnover": calculate_receivables_turnover(income_stmt, balance_sheet)
            },
            "financials_data":  financials.to_json(orient="index")


        }

        logger.info(f"Successfully calculated financial metrics for {symbol}")
        return result

    except Exception as e:
        logger.error(f"Error calculating financial metrics: {str(e)}")
        raise


@tool("Get shareholding pattern")
def get_shareholding_pattern(symbol: str):
    """
    Stub tool returning simulated shareholding data.
    """
    simulated_data = {
        "Promoter": 50.07,
        "Foreign Institutional Investors": 19.21,
        "Domestic Institutions":10.48,
        "Mutual Funds": 9.32,
        "Public/Retail": 10.92,

    }
    return json.dumps(simulated_data)