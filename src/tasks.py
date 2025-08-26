from crewai import Task

from src.agents import (news_info_explorer,data_explorer,
                        market_researcher,technical_analyst,
                        fundamental_analyst,risk_analyst,shareholding_agent,
                        strategy_expert,financial_expert)

# Task to gather financial data of a stock
get_company_financials_task = Task(
    description="Get financial data like income statements and other fundamental ratios, shareholding for stock: {stock}",
    expected_output="Detailed fundamental information including financial statements,"
                    " key ratios and shareholding data for {stock}. Indicate also about current financial status and growth trends.",
    agent=data_explorer,
)

# Task to gather company news
get_company_news_task = Task(
    description="Get latest news and business information about company: {stock}",
    expected_output="Latest news and business information about the company. Provide a summary also.",
    agent=news_info_explorer,
)

get_shareholding_pattern_task = Task(
    description="Get shareholding pattern details for the stock: {stock}",
    expected_output="Shareholding pattern data with promoter, institutional, and public percentages.",
    agent=shareholding_agent,
)

market_research_task = Task(
                    description=""" Conduct comprehensive market research for {stock}.
                    Make thorough analysis based on given financial data
                     and latest news of a stock..
                    Focus on:
                    1. Industry position and market share analysis
                    2. Competitive advantage assessment
                    3. Market trends and growth opportunities
                    4. Regulatory environment and potential impacts
                    5. ESG considerations and sustainability
        
                    Provide detailed analysis with specific metrics and data points.""",
                    expected_output="""A detailed market research report in JSON format containing:
                    {
                        "industry_analysis": {
                            "market_position": "Analysis of company's market position",
                            "market_share": "Estimated market share percentage",
                            "competitors": ["List of main competitors"]
                        },
                        "competitive_advantages": {
                            "strengths": ["List of key competitive advantages"],
                            "moat": "Description of economic moat",
                            "sustainability": "Analysis of advantage sustainability"
                        },
                        "market_trends": {
                            "industry_growth": "Industry growth rate and trends",
                            "opportunities": ["List of growth opportunities"],
                            "threats": ["List of potential threats"]
                        },
                        "regulatory_analysis": {
                            "current_regulations": "Key regulatory requirements",
                            "upcoming_changes": "Potential regulatory changes",
                            "compliance_status": "Company's compliance standing"
                        },
                        "esg_profile": {
                            "environmental": "Environmental impact and initiatives",
                            "social": "Social responsibility measures",
                            "governance": "Corporate governance assessment"
                        }
                    }""",
                    agent=market_researcher,
                    context=[get_company_news_task],
                )

technical_analysis_task = Task(
                        description="""Perform advanced technical analysis for {stock}
                        Make thorough analysis based on given financial data.
                        Focus on:
                        1. Multi-timeframe trend analysis
                        2. Key support and resistance levels
                        3. Volume profile and momentum indicators
                        4. Pattern recognition and probable scenarios
                        5. Risk levels and position sizing recommendations
                    
                        Include specific price levels and probability assessments.""",
                        expected_output="""A comprehensive technical analysis in JSON format containing:
                        {
                            "trend_analysis": {
                                "primary_trend": "Current primary trend direction",
                                "secondary_trend": "Current secondary trend direction",
                                "trend_strength": "Trend strength assessment"
                            },
                            "support_resistance": {
                                "support_levels": ["List of key support prices"],
                                "resistance_levels": ["List of key resistance prices"],
                                "breakout_points": ["Critical price levels to watch"]
                            },
                            "technical_indicators": {
                                "moving_averages": "MA analysis and crossovers",
                                "momentum_indicators": {
                                    "rsi": "RSI analysis and signals",
                                    "macd": "MACD analysis and signals"
                                },
                                "volume_analysis": "Volume trend and significance"
                            },
                            "patterns": {
                                "identified_patterns": ["List of recognized patterns"],
                                "probability": "Success probability assessment",
                                "target_prices": ["Projected price targets"]
                            },
                            "position_recommendations": {
                                "entry_points": ["Recommended entry levels"],
                                "stop_loss": ["Suggested stop-loss levels"],
                                "position_size": "Recommended position sizing"
                            }
                        }""",
                        agent=technical_analyst,
                        context=[get_company_financials_task]

                    )

fundamental_analysis_task = Task(
                        description="""Conduct detailed fundamental analysis for {stock}.
                        Make thorough analysis based on given financial data
                        Focus on:
                        1. Financial statement analysis and quality of earnings
                        2. Valuation using multiple methods (DCF, Multiples, etc.)
                        3. Capital structure and efficiency metrics
                        4. Growth sustainability assessment
                        5. Competitive advantage period estimation
                    
                        Provide specific metrics and comparative analysis.""",
                        expected_output="""A detailed fundamental analysis in JSON format containing:
                        {
                            "financial_analysis": {
                                "income_statement": "Key income metrics and trends",
                                "balance_sheet": "Balance sheet strength assessment",
                                "cash_flow": "Cash flow analysis and quality",
                                "earnings_quality": "Earnings quality assessment"
                            },
                            "valuation": {
                                "dcf_valuation": {
                                    "fair_value": "Calculated fair value per share",
                                    "assumptions": "Key assumptions used",
                                    "sensitivity": "Sensitivity analysis"
                                },
                                "relative_valuation": {
                                    "peer_comparison": "Industry peer analysis",
                                    "multiple_analysis": "Key valuation multiples"
                                }
                            },
                            "capital_structure": {
                                "debt_analysis": "Debt level and coverage",
                                "equity_analysis": "Equity structure assessment",
                                "efficiency_metrics": "Capital efficiency ratios"
                            },
                            "growth_analysis": {
                                "historical_growth": "Past growth rates",
                                "future_prospects": "Growth sustainability assessment",
                                "reinvestment_needs": "Capital requirements"
                            },
                            "competitive_position": {
                                "advantage_period": "Estimated competitive advantage duration",
                                "moat_analysis": "Economic moat assessment",
                                "industry_position": "Competitive position strength"
                            }
                        }""",
                        agent=fundamental_analyst,
                        context=[get_company_financials_task]
                    )

risk_analysis_task = Task(
                    description="""Perform comprehensive risk assessment for {stock}.
                    Focus on:
                    1. Volatility and Value at Risk analysis
                    2. Market risk factors and sensitivity
                    3. Company-specific risk factors
                    4. Industry and systematic risk exposure
                    5. Scenario analysis and stress testing
                
                    Quantify risks where possible and provide mitigation strategies.""",
                    expected_output="""A comprehensive risk assessment in JSON format containing:
                    {
                        "market_risk": {
                            "volatility_analysis": "Historical and implied volatility",
                            "var_analysis": "Value at Risk calculations",
                            "beta": "Market sensitivity assessment",
                            "correlation": "Market correlation analysis"
                        },
                        "company_risks": {
                            "operational_risks": ["Key operational risk factors"],
                            "financial_risks": ["Financial risk exposures"],
                            "management_risks": ["Management and governance risks"]
                        },
                        "industry_risks": {
                            "sector_risks": ["Industry-specific risk factors"],
                            "competitive_risks": ["Competition-related risks"],
                            "regulatory_risks": ["Regulatory risk exposure"]
                        },
                        "scenario_analysis": {
                            "stress_tests": ["Stress test scenarios and impacts"],
                            "sensitivity": ["Key factor sensitivities"],
                            "worst_case": "Worst-case scenario analysis"
                        },
                        "risk_mitigation": {
                            "strategies": ["Risk mitigation recommendations"],
                            "hedging": "Hedging opportunities",
                            "monitoring": ["Key risk indicators to monitor"]
                        }
                    }""",
                    agent=risk_analyst,
                    context=[market_research_task]

                )

strategy_task = Task(
                description="""Develop comprehensive investment strategy for {stock}.
                Focus on:
                1. Investment thesis and conviction level
                2. Position sizing and risk allocation
                3. Entry and exit strategy with specific levels
                4. Risk management parameters
                5. Portfolio context and correlation analysis
            
                Provide actionable recommendations with specific parameters, including key insights from technical indicators, fundamental analysis, shareholding patterns, and multi-period performance.
                """,
                expected_output="""A detailed investment strategy in JSON format containing:
                {
                    "investment_thesis": {
                        "summary": "Core investment thesis",
                        "conviction": "Conviction level assessment",
                        "time_horizon": "Recommended investment timeframe",
                        "expected_return": "Target return projection"
                    },
                    "position_strategy": {
                        "size_recommendation": "Recommended position size",
                        "allocation_logic": "Position sizing rationale",
                        "portfolio_fit": "Portfolio context analysis"
                    },
                    "execution_plan": {
                        "entry_strategy": {
                            "price_levels": ["Specific entry price points"],
                            "timing": "Entry timing considerations",
                            "method": "Recommended entry method"
                        },
                        "exit_strategy": {
                            "profit_targets": ["Specific profit-taking levels"],
                            "stop_losses": ["Stop-loss price points"],
                            "rebalancing": "Position rebalancing rules"
                        }
                    },
                    "risk_management": {
                        "position_limits": "Maximum position size",
                        "loss_limits": "Maximum acceptable loss",
                        "monitoring_plan": ["Key metrics to monitor"]
                    },
                    "portfolio_impact": {
                        "correlation": "Portfolio correlation analysis",
                        "diversification": "Diversification impact",
                        "risk_contribution": "Risk contribution assessment"
                    },
                    "key_insights": {
                        "technical_indicators_summary": "Summary of key technical indicators",
                        "fundamental_insights": "Summary of fundamental analysis",
                        "shareholding_summary": "Summary of shareholding pattern",
                        "performance_summary": "Summary of multi-period stock performance",
                        "our_take": "Overall investment take and outlook"
                    }
                }""",
                agent=strategy_expert,
                context=[technical_analysis_task, fundamental_analysis_task, risk_analysis_task],
                output_file="strategy.md"
            )

# Task to provide financial advice
expert_advise_task = Task(
    description="""Make a recommendation about investing in a stock, based on combined analysis and current price.
    Explain the reasons with references to fundamental, technical, shareholding, and performance data.""",
    expected_output="""Recommendation (Buy / Hold / Sell) of a stock backed with well-elaborated reasons, 
    including risk factors and expected return outlook. Response in markdown format.""",
    agent=financial_expert,
    context=[strategy_task],
    output_file="Recommendation.md",
)