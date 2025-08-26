from datetime import datetime

from crewai import Crew, Process

from src.agents import(news_info_explorer,data_explorer,
                        market_researcher,technical_analyst,
                        fundamental_analyst,risk_analyst,
                        strategy_expert,financial_expert,shareholding_agent)

from src.tasks import (get_company_financials_task,get_company_news_task,
                       market_research_task,technical_analysis_task,
                       fundamental_analysis_task,risk_analysis_task,
                       strategy_task,expert_advise_task, get_shareholding_pattern_task)

from src.utils import timestamp

# Define the crew with agents and tasks in sequential process
crew = Crew(
    agents=[news_info_explorer,data_explorer,market_researcher,technical_analyst,
            fundamental_analyst,risk_analyst,strategy_expert,financial_expert,shareholding_agent],

    tasks=[get_company_financials_task,get_company_news_task,market_research_task,technical_analysis_task,
            fundamental_analysis_task,risk_analysis_task, strategy_task,expert_advise_task, get_shareholding_pattern_task],
    verbose=True,
    Process=Process.sequential,
    step_callback=timestamp,
)

# Run the crew with a specific stock
result = crew.kickoff(inputs={"stock": "RELIANCE"})

# Print the final result
print("Final Result:", result)
