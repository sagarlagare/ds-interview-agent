from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage
from langgraph.graph import StateGraph
from typing import TypedDict
import os
from dotenv import load_dotenv

# Search tool
from langchain_community.tools import DuckDuckGoSearchRun

# Load env
load_dotenv()

# LLM
llm = ChatGroq(
    groq_api_key=os.getenv("GROQ_API_KEY"),
    model_name="llama-3.3-70b-versatile",
    temperature=0.7
)

search_tool = DuckDuckGoSearchRun()

# -------------------------------
# STATE
# -------------------------------
class AgentState(TypedDict):
    query: str
    research: str
    analysis: str
    example: str
    final: str


# -------------------------------
# 1. Research Agent (with search)
# -------------------------------
def research_agent(state: AgentState):
    query = state["query"]

    # Search from internet
    search_results = search_tool.run(query)

    prompt = f"""
    You are a research agent.

    Query: {query}

    Web Search Results:
    {search_results}

    Extract:
    - Key concepts
    - Important technical details
    - Clean structured knowledge
    """

    response = llm.invoke([HumanMessage(content=prompt)])
    return {"research": response.content}


# -------------------------------
# 2. Analysis Agent
# -------------------------------
def analysis_agent(state: AgentState):
    prompt = f"""
    You are a senior data scientist.

    Analyze deeply:

    {state['research']}

    Add:
    - Intuition
    - Why it matters
    - When to use
    """

    response = llm.invoke([HumanMessage(content=prompt)])
    return {"analysis": response.content}


# -------------------------------
# 3. Example Agent
# -------------------------------
def example_agent(state: AgentState):
    prompt = f"""
    Give a strong real-world example for:

    {state['query']}

    Make it practical and industry-based.
    """

    response = llm.invoke([HumanMessage(content=prompt)])
    return {"example": response.content}


# -------------------------------
# 4. Final Answer Agent
# -------------------------------
def answer_agent(state: AgentState):
    prompt = f"""
    Create a final structured answer.

    Research:
    {state['research']}

    Analysis:
    {state['analysis']}

    Example:
    {state['example']}

    Format:
    1. Simple explanation
    2. Key points
    3. Real-world example
    4. When to use

    Keep it clear and interview-ready.
    """

    response = llm.invoke([HumanMessage(content=prompt)])
    return {"final": response.content}


# -------------------------------
# BUILD GRAPH
# -------------------------------
builder = StateGraph(AgentState)

builder.add_node("research", research_agent)
builder.add_node("analysis", analysis_agent)
builder.add_node("example", example_agent)
builder.add_node("answer", answer_agent)

# Flow
builder.set_entry_point("research")
builder.add_edge("research", "analysis")
builder.add_edge("analysis", "example")
builder.add_edge("example", "answer")

graph = builder.compile()


# -------------------------------
# RUN
# -------------------------------
if __name__ == "__main__":
    query = input("Ask your ML question: ")

    result = graph.invoke({"query": query})

    print("\n=== FINAL ANSWER ===\n")
    print(result["final"])