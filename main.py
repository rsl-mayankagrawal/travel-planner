'''
# pip install langgraph langchain langchain-openai langchain-groq langchain-community langchain-tavily psycopg[binary] psycopg_pool python-dotenv tavily-python pip install requests streamlit

# install PostgresSql and create database
CREATE DATABASE langgraph_memory;  ( or open pgadmin4 and create database there )
'''
# LangGraph Multi-Agent Travel Booking System with Long-Term Memory

# main.py

import os
from pathlib import Path
from typing import TypedDict, Annotated, Literal
import operator

import psycopg
from pydantic import BaseModel
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.postgres import PostgresSaver
from langchain_core.messages import (
    AnyMessage,
    HumanMessage,
    AIMessage,
    SystemMessage,
)

from langchain_groq import ChatGroq

from tools.tavily_tool import tavily_search
from tools.flight_tool import search_flights
from dotenv import load_dotenv
load_dotenv(dotenv_path=Path(__file__).resolve().with_name(".env"))

DATABASE_URL = os.getenv("DATABASE_URL")

# LLM
llm = ChatGroq(
    # model="llama-3.3-70b-versatile"
    model= "openai/gpt-oss-120b"
)


class RouteDecision(BaseModel):
    route: Literal["full_plan", "flights", "hotels", "itinerary", "general"]
    reason: str


router_llm = llm.with_structured_output(RouteDecision)

# State
class TravelState(TypedDict):
    messages: Annotated[list[AnyMessage], operator.add]
    user_query: str
    route: str
    flight_results: str
    hotel_results: str
    itinerary: str
    general_answer: str
    final_response: str
    agents_run: Annotated[list[str], operator.add]
    llm_calls: int


def router_agent(state: TravelState):
    prompt = f"""
    Classify this travel request into exactly one route.

    Routes:
    - full_plan: complete end-to-end trip plan with multiple components such as
      flights, hotels and sightseeing (e.g. "7-day Japan under 2 lakh")
    - flights: mainly asking about flights, fares or flight availability
    - hotels: mainly asking about hotels or accommodation
    - itinerary: asking what to see/do or a day-by-day plan, without asking
      for flights or hotels
    - general: weather, visa, currency, general travel facts or anything
      outside trip planning

    Request: {state['user_query']}
    """

    try:
        decision = router_llm.invoke([
            SystemMessage(content="You route travel requests to the right specialist."),
            HumanMessage(content=prompt),
        ])
        route = decision.route
        reason = decision.reason
    except Exception:
        route = "full_plan"
        reason = "Routing failed; defaulting to a full plan."

    return {
        "route": route,
        "messages": [AIMessage(content=f"Routed to {route}: {reason}")],
        "agents_run": ["router_agent"],
        "llm_calls": state.get("llm_calls", 0) + 1,
    }


def route_after_router(state: TravelState):
    routes = {
        "full_plan": ["flight_agent", "hotel_agent"],
        "flights": ["flight_agent"],
        "hotels": ["hotel_agent"],
        "itinerary": ["itinerary_agent"],
        "general": ["general_agent"],
    }
    return routes.get(state.get("route", "full_plan"), routes["full_plan"])


def route_after_research(state: TravelState):
    return "itinerary_agent" if state.get("route") == "full_plan" else "final_agent"


# Flight Agent
def flight_agent(state: TravelState):
    query = state["user_query"]
    flight_data = search_flights(query)
    return {
        "flight_results": flight_data,
        "messages": [
            AIMessage(content="Flight results fetched")
        ],
        "agents_run": ["flight_agent"]
    }

# Hotel Agent
def hotel_agent(state: TravelState):
    query = f"Best hotels for {state['user_query']}"
    hotel_results = tavily_search(query)

    return {
        "hotel_results": hotel_results,
        "messages": [
            AIMessage(content="Hotel information fetched")
        ],
        "agents_run": ["hotel_agent"]
    }

# Itinerary Agent
def itinerary_agent(state: TravelState):
    sections = [f"User Query:\n{state['user_query']}"]

    if state.get("flight_results"):
        sections.append(f"Flight Results:\n{state['flight_results']}")

    if state.get("hotel_results"):
        sections.append(f"Hotel Results:\n{state['hotel_results']}")

    prompt = "Create a travel itinerary.\n\n" + "\n\n".join(sections)

    response = llm.invoke([
        SystemMessage(
            content="You are an expert travel planner"
        ),
        HumanMessage(content=prompt)
    ])

    return {
        "itinerary": response.content,
        "messages": [response],
        "agents_run": ["itinerary_agent"],
        "llm_calls": state.get("llm_calls", 0) + 1
    }


def general_agent(state: TravelState):
    query = state["user_query"]
    web_results = tavily_search(query)

    prompt = f"""
    Answer the traveller's question directly using the web results.

    Question:
    {query}

    Web Results:
    {web_results}
    """

    response = llm.invoke([
        SystemMessage(content="You are a helpful travel assistant."),
        HumanMessage(content=prompt)
    ])

    return {
        "general_answer": response.content,
        "messages": [response],
        "agents_run": ["general_agent"],
        "llm_calls": state.get("llm_calls", 0) + 1
    }

# Final Response Agent
def final_agent(state: TravelState):
    query = state["user_query"]
    route = state.get("route", "full_plan")

    if route == "general":
        final_prompt = f"""
        Answer the traveller's question clearly and concisely.

        User Query:
        {query}

        Research Answer:
        {state.get('general_answer', '')}
        """
    elif route in ("flights", "hotels"):
        final_prompt = f"""
        Give a concise, useful answer to the traveller's request.

        User Query:
        {query}

        Search Results:
        {state.get('flight_results', '') or state.get('hotel_results', '')}
        """
    else:
        final_prompt = f"""
        Generate the final travel response for the traveller.

        User Query:
        {query}

        Flight Results:
        {state.get('flight_results', '')}

        Hotel Results:
        {state.get('hotel_results', '')}

        Itinerary:
        {state.get('itinerary', '')}
        """

    response = llm.invoke([
        SystemMessage(content="You are an expert travel planner"),
        HumanMessage(content=final_prompt)
    ])

    return {
        "final_response": response.content,
        "messages": [response],
        "agents_run": ["final_agent"],
        "llm_calls": state.get("llm_calls", 0) + 1
    }


graph = StateGraph(TravelState)

graph.add_node("router_agent", router_agent)
graph.add_node("flight_agent", flight_agent)
graph.add_node("hotel_agent", hotel_agent)
graph.add_node("itinerary_agent", itinerary_agent)
graph.add_node("general_agent", general_agent)
graph.add_node("final_agent", final_agent)

graph.add_edge(START, "router_agent")
graph.add_conditional_edges("router_agent", route_after_router)
graph.add_conditional_edges("flight_agent", route_after_research)
graph.add_conditional_edges("hotel_agent", route_after_research)
graph.add_edge("itinerary_agent", "final_agent")
graph.add_edge("general_agent", "final_agent")
graph.add_edge("final_agent", END)


# Persistent connection so both CLI and Streamlit can share the compiled app
if not DATABASE_URL:
    raise RuntimeError("DATABASE_URL is not set")

_conn = psycopg.connect(DATABASE_URL, autocommit=True)
checkpointer = PostgresSaver(_conn)
checkpointer.setup()

app = graph.compile(checkpointer=checkpointer)


if __name__ == "__main__":
    config = {
        "configurable": {
            "thread_id": "user_mayank"
        }
    }

    user_input = input("Enter travel request: ")

    result = app.invoke(
        {
            "messages": [
                HumanMessage(content=user_input)
            ],
            "user_query": user_input,
            "route": "",
            "flight_results": "",
            "hotel_results": "",
            "itinerary": "",
            "general_answer": "",
            "final_response": "",
            "agents_run": [],
            "llm_calls": 0
        },
        config=config
    )

    print("\nFINAL RESPONSE:\n")
    print(result.get("final_response", ""))
