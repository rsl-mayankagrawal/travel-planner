# Example free API usage
# - AviationStack


# create api key
# https://aviationstack.com/ 
# pip install requests


    
import os
import re
import requests
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("AVIATION_API_KEY") or os.getenv("AVIATIONSTACK_API_KEY")

CITY_IATA = {
    "new delhi": "DEL", "delhi": "DEL", "mumbai": "BOM", "bangalore": "BLR",
    "bengaluru": "BLR", "hyderabad": "HYD", "chennai": "MAA", "kolkata": "CCU",
    "goa": "GOI", "mangalore": "IXE", "udupi": "IXE", "pune": "PNQ",
    "jaipur": "JAI", "ahmedabad": "AMD", "kochi": "COK", "kerala": "COK",
    "dubai": "DXB", "paris": "CDG", "london": "LHR", "tokyo": "HND",
    "bangkok": "BKK", "bali": "DPS", "denpasar": "DPS", "rome": "FCO",
    "singapore": "SIN", "new york": "JFK", "san francisco": "SFO",
    "osaka": "KIX", "seoul": "ICN", "doha": "DOH", "istanbul": "IST",
}


def _extract_airports(query):
    codes = re.findall(r"\b[A-Z]{3}\b", query)
    codes += [
        code.upper()
        for code in re.findall(r"\b(?:from|to|via)\s+([a-zA-Z]{3})\b", query, re.IGNORECASE)
    ]

    lower_query = query.lower()
    found = []
    for city, code in CITY_IATA.items():
        match = re.search(r"\b" + re.escape(city) + r"\b", lower_query)
        if match:
            found.append((match.start(), len(city), code))

    airports = []
    for code in codes + [code for _, _, code in sorted(found)]:
        if code not in airports:
            airports.append(code)

    if not airports:
        return None, None
    if len(airports) == 1:
        return None, airports[0]
    return airports[0], airports[1]


def search_flights(query):
    if not API_KEY:
        return "Flight lookup unavailable: AVIATION_API_KEY is not configured."

    departure, arrival = _extract_airports(query)

    if not departure and not arrival:
        return "No airports identified. Include codes or cities (e.g. 'DEL to BOM')."

    params = {
        "access_key": API_KEY,
        "limit": 5,
    }
    if departure:
        params["dep_iata"] = departure
    if arrival:
        params["arr_iata"] = arrival

    date_match = re.search(r"\b\d{4}-\d{2}-\d{2}\b", query)
    if date_match:
        params["flight_date"] = date_match.group(0)

    try:
        response = requests.get(
            "https://api.aviationstack.com/v1/flights",
            params=params,
            timeout=10,
        )
        if response.status_code == 403 and "flight_date" in params:
            params.pop("flight_date")
            response = requests.get(
                "https://api.aviationstack.com/v1/flights",
                params=params,
                timeout=10,
            )
        data = response.json()
    except (requests.RequestException, ValueError) as exc:
        return f"Flight lookup unavailable: {type(exc).__name__}"

    if not response.ok or "error" in data:
        error = data.get("error", {}) if isinstance(data, dict) else {}
        info = error.get("info") or error.get("message") or f"HTTP {response.status_code}"
        return f"Flight lookup unavailable: {info}"

    flights = []
    for flight in data.get("data", [])[:5]:
        airline = flight.get("airline", {}).get("name", "Unknown")
        departure_airport = flight.get("departure", {}).get("airport", "Unknown")
        arrival_airport = flight.get("arrival", {}).get("airport", "Unknown")
        status = flight.get("flight_status", "Unknown")
        flights.append(
            f"Airline: {airline}\n"
            f"Departure: {departure_airport}\n"
            f"Arrival: {arrival_airport}\n"
            f"Status: {status}"
        )

    return "\n\n".join(flights) or "No flights found."
