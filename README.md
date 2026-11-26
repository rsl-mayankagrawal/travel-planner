# AI Travel Booking System

A routed, multi-agent travel assistant built with **LangGraph**. An LLM router classifies each request and sends it only to the agents it needs, so a weather question never triggers a flight search. A Streamlit UI streams each agent's output live and saves the final plan as Markdown.

## Workflow

```
START
  │
  ▼
router_agent  (LLM, structured output)
  ├── full_plan ──► flight_agent ──┐
  │                 hotel_agent ──┴──► itinerary_agent ──► final_agent ──► END
  ├── flights ─────► flight_agent ─────────────────────────► final_agent ──► END
  ├── hotels ──────► hotel_agent ──────────────────────────► final_agent ──► END
  ├── itinerary ───► itinerary_agent ──────────────────────► final_agent ──► END
  └── general ─────► general_agent ────────────────────────► final_agent ──► END
```

Flight and hotel agents run in parallel for `full_plan`, and `itinerary_agent` waits for both. Routing uses conditional edges in `main.py:257-263`. If classification fails, the router defaults to `full_plan`.

## Agents

| Node | Role | Tool / model |
| --- | --- | --- |
| `router_agent` | Classifies the query into one of five routes | Groq LLM with `with_structured_output(RouteDecision)` |
| `flight_agent` | Looks up flights for the query | `search_flights()` — AviationStack REST API |
| `hotel_agent` | Researches accommodation | `tavily_search("Best hotels for …")` |
| `itinerary_agent` | Builds a day-by-day plan from available results | Groq LLM |
| `general_agent` | Answers weather, visa, currency and other travel questions | Tavily + Groq LLM |
| `final_agent` | Produces the final, route-aware response | Groq LLM |

All nodes share the `TravelState` TypedDict (`main.py:51`). `messages` and `agents_run` append via an `operator.add` reducer; other keys are last-write-wins. `llm_calls` counts actual LLM invocations only (tool-only nodes do not increment it).

## Setup

Requires Python 3.9+ and PostgreSQL.

```bash
python -m venv venv
source venv/bin/activate
pip install langgraph langchain-core langchain-groq psycopg[binary] python-dotenv tavily-python requests streamlit
```

Create the checkpoint database:

```sql
CREATE DATABASE langgraph_memory;
```

Create a `.env` file in the project root (it is gitignored) with:

- `GROQ_API_KEY` — Groq API key, used by every LLM node
- `AVIATION_API_KEY` — AviationStack key (`AVIATIONSTACK_API_KEY` also accepted as a fallback)
- `TAVILY_API_KEY` — Tavily search key
- `DATABASE_URL` — PostgreSQL connection string, e.g. `postgresql://user:password@localhost/langgraph_memory`

The model is `openai/gpt-oss-120b` on Groq (`main.py:37`); `llama-3.3-70b-versatile` is available as a commented alternative.

## Running

CLI, with a fixed thread ID of `user_mayank`:

```bash
python main.py
```

Streamlit UI, where the User ID field controls the checkpoint `thread_id`:

```bash
streamlit run frontend.py
```

The UI shows each agent's output as it runs, displays the chosen route, and reports agents run and LLM calls. Completed plans are written to `travel_plans/travel_plan_YYYYmmdd_HHMMSS.md` with query, route, flight/hotel/itinerary sections, the final answer, and a download button.

## Notes

- The flight tool extracts IATA codes or common city names from the query. AviationStack's free plan rejects `flight_date`, so the tool retries without it on HTTP 403.
- Flight errors are returned as text (for example `Flight lookup unavailable: HTTPError`) instead of crashing the graph.
- `PostgresSaver` stores messages per `thread_id`, but previous messages are not currently injected into prompts.

## Layout

- `main.py` — state, agents, routing logic, compiled graph, CLI entry point
- `frontend.py` — Streamlit UI and Markdown plan persistence
- `tools/flight_tool.py` — AviationStack flight search
- `tools/tavily_tool.py` — Tavily web search wrapper
- `travel_plans/` — generated plan files
