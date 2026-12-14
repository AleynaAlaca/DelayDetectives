"""Prediction for one flight (used by the website). Written in Phase 8.

Needs preprocess.py and features.py in the same folder, and the model files from Phase 8:
regression_model.joblib, classification_model.joblib, categories.joblib,
origin_traffic.csv, dest_traffic.csv, route_table.csv, airline_routes.csv
"""
import joblib
import pandas as pd
import preprocess
import features


def load_model_files(folder):
    """Load the models and tables once, when the website starts."""
    code_types = {"ORIGIN_AIRPORT": str, "DESTINATION_AIRPORT": str}
    files = {}
    files["regression"] = joblib.load(folder + "/regression_model.joblib")
    files["classification"] = joblib.load(folder + "/classification_model.joblib")
    files["categories"] = joblib.load(folder + "/categories.joblib")
    files["origin_traffic"] = pd.read_csv(folder + "/origin_traffic.csv", dtype=code_types)
    files["dest_traffic"] = pd.read_csv(folder + "/dest_traffic.csv", dtype=code_types)
    files["routes"] = pd.read_csv(folder + "/route_table.csv", dtype=code_types)
    files["airline_routes"] = pd.read_csv(folder + "/airline_routes.csv", dtype=str)
    return files


def risk_level(probability):
    """0.17 is the classification threshold chosen in Phase 6b."""
    if probability < 0.17:
        return "low"
    elif probability < 0.30:
        return "medium"
    else:
        return "high"


def check_input(files, airline, origin, destination, departure_time):
    """Stop with a clear message if the input cannot be predicted."""
    pairs = files["airline_routes"]

    if airline not in set(pairs["AIRLINE"]):
        raise ValueError("Unknown airline: " + airline)

    same_flight = pairs[(pairs["AIRLINE"] == airline) &
                        (pairs["ORIGIN_AIRPORT"] == origin) &
                        (pairs["DESTINATION_AIRPORT"] == destination)]
    if len(same_flight) == 0:
        raise ValueError(airline + " did not fly " + origin + " -> " + destination + " in the data")

    check_time("Departure time", departure_time)


def check_time(name, hhmm):
    if hhmm < 0 or hhmm > 2359 or hhmm % 100 > 59:
        raise ValueError(name + " must be HHMM between 0000 and 2359, got " + str(hhmm))


def predict_flight(files, airline, origin, destination, date, departure_time, arrival_time=None):
    """departure_time and arrival_time as HHMM, for example 1430. date as 'YYYY-MM-DD'.
    arrival_time is the arrival on the ticket (optional); without it, the route's typical arrival is used.
    Any year is accepted: the year is not a model feature (see the Phase 8 report)."""
    airline = airline.strip().upper()
    origin = origin.strip().upper()
    destination = destination.strip().upper()
    departure_time = int(departure_time)
    check_input(files, airline, origin, destination, departure_time)

    routes = files["routes"]
    route = routes[(routes["ORIGIN_AIRPORT"] == origin) & (routes["DESTINATION_AIRPORT"] == destination)]
    if len(route) == 0:
        raise ValueError("No flights on this route in the data: " + origin + " -> " + destination)
    route = route.iloc[0]

    try:
        date = pd.Timestamp(date)
    except ValueError:
        raise ValueError("Date must look like YYYY-MM-DD, got " + str(date))

    dep_min = preprocess.hhmm_to_minutes(departure_time)
    if arrival_time is None:
        arr_min = (dep_min + int(route["ARR_OFFSET"])) % 1440
        arrival_source = "route_table"
    else:
        arrival_time = int(arrival_time)
        check_time("Arrival time", arrival_time)
        arr_min = preprocess.hhmm_to_minutes(arrival_time)
        arrival_source = "ticket"
    arrival_time = (arr_min // 60) * 100 + arr_min % 60

    flight = pd.DataFrame({
        "MONTH": [date.month],
        "DAY_OF_WEEK": [date.isoweekday()],
        "AIRLINE": [airline],
        "ORIGIN_AIRPORT": [origin],
        "DESTINATION_AIRPORT": [destination],
        "SCHEDULED_DEPARTURE": [departure_time],
        "SCHEDULED_ARRIVAL": [arrival_time],
        "SCHEDULED_TIME": [route["SCHEDULED_TIME"]],
        "DISTANCE": [route["DISTANCE"]],
        "DATE": [date],
    })
    flight = preprocess.add_features(flight)
    flight = features.add_new_features(flight, files["origin_traffic"], files["dest_traffic"])
    X = features.make_table(flight, files["categories"])

    delay = float(files["regression"].predict(X)[0])
    probability = float(files["classification"].predict_proba(X)[0, 1])

    # Predicted arrival = scheduled arrival + predicted delay (local clock at the destination)
    scheduled_day = 1 if arr_min < dep_min else 0
    predicted_min = arr_min + round(delay)
    predicted_day = scheduled_day + predicted_min // 1440
    predicted_min = predicted_min % 1440

    return {
        "expected_delay_min": round(delay, 1),
        "delay_probability": round(probability, 3),
        "risk": risk_level(probability),
        "arrival_time": int(arrival_time),
        "arrival_source": arrival_source,
        "scheduled_arrival_day": scheduled_day,
        "predicted_arrival_time": int((predicted_min // 60) * 100 + predicted_min % 60),
        "predicted_arrival_day": int(predicted_day),
        "scheduled_duration_min": int(route["SCHEDULED_TIME"]),
        "predicted_duration_min": int(round(route["SCHEDULED_TIME"] + delay)),
    }
