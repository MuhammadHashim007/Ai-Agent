
import os

from crewai import Agent, Task, Crew, Process, LLM
from crewai.tools import tool
from ddgs import DDGS


# DuckDuckGo search tool
@tool("DuckDuckGo Web Search")
def search_web(query: str) -> str:
    """Search the internet using DuckDuckGo and return relevant results."""

    try:
        results = DDGS().text(
            query,
            max_results=8
        )

        if not results:
            return "No search results found."

        formatted_results = []

        for result in results:
            formatted_results.append(
                f"""
                Title: {result.get('title', 'N/A')}
                URL: {result.get('href', 'N/A')}
                Description: {result.get('body', 'N/A')}
                """
            )

        return "\n".join(formatted_results)

    except Exception as e:
        return f"Search error: {str(e)}"


def run_research(topic: str, api_key: str):

    # Connect to OpenRouter
    llm = LLM(
        model="openrouter/openai/gpt-4o-mini",
        api_key=api_key,
        base_url="https://openrouter.ai/api/v1",
        temperature=0.3
    )

    # Create one research agent
    researcher = Agent(
        role="AI Research Analyst",

        goal=(
            "Research topics thoroughly using reliable "
            "online sources and produce accurate reports."
        ),

        backstory=(
            "You are an experienced research analyst. "
            "You investigate topics, compare information, "
            "identify important findings, and write "
            "well-organized research reports."
        ),

        tools=[search_web],

        llm=llm,

        verbose=False,

        allow_delegation=False,

        max_iter=8
    )

    # Create research task
    research_task = Task(

        description=f"""
        Conduct detailed research on the following topic:

        {topic}

        Instructions:

        1. Search the internet for relevant information.
        2. Use multiple relevant search queries.
        3. Prioritize trustworthy and recent sources.
        4. Analyze and compare the information.
        5. Do not invent facts, statistics, or citations.
        6. Include source URLs in the report.
        7. Clearly identify information that is uncertain.

        Write the report using this structure:

        # Research Report

        ## 1. Executive Summary

        ## 2. Introduction

        ## 3. Background

        ## 4. Detailed Analysis

        ## 5. Key Findings

        ## 6. Challenges and Limitations

        ## 7. Future Outlook

        ## 8. Conclusion

        ## 9. References

        Write a detailed, professional, easy-to-understand report.
        """,

        expected_output=(
            "A detailed research report in Markdown format "
            "with findings, analysis, conclusion, and "
            "clickable source URLs."
        ),

        agent=researcher
    )

    # Create and execute the crew
    crew = Crew(
        agents=[researcher],
        tasks=[research_task],
        process=Process.sequential,
        verbose=False
    )

    result = crew.kickoff()

    return str(result)
