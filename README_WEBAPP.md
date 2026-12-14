# DelayDetectives web interface

The Phase 8 model is already available in `model/`. This interface calls the exported `src/predict.py` function through a small local HTTP API.

## Run locally

1. Use Python 3.11 or 3.13 and install the project's pinned dependencies:

   | System | Command |
   |---|---|
   | Windows | `py -3.11 -m pip install -r requirements.txt` |
   | macOS / Linux | `python3 -m pip install -r requirements.txt` |

2. From the repository root, run:

   | System | Command |
   |---|---|
   | Windows | `py -3.11 app.py` |
   | macOS / Linux | `python3 app.py` |

3. Open `http://localhost:8000`. If port 8000 is busy, give another one after `app.py`, for example `python3 app.py 8080`.

`app.py` serves two pages that use the same model:

| Address | Page |
|---|---|
| `http://localhost:8000/` | The website in `web/` (English) |
| `http://localhost:8000/webapp/` | The first interface in `webapp/` (Turkish) |

The lists of the form (airlines, airports, routes) are the CSV tables in `model/`; `app.py` gives them under `/data/`.

The first five form fields are the model's supported inputs: airline, origin, destination, date and scheduled departure time. Route choices are filtered using `model/airline_routes.csv`. Predictions use the saved regression and classification models and return expected delay in minutes, probability of an arrival delay over 15 minutes, risk band, and estimated local arrival time.

## Prediction API

`POST /api/predict` accepts JSON:

```json
{
  "airline": "AA",
  "origin": "JFK",
  "destination": "LAX",
  "date": "2026-12-23",
  "departure_time": 1900
}
```

`departure_time` can be HHMM or `HH:MM`. The response is produced by `src/predict.py`.

The model was trained on US domestic flights from 2015. A date in another year uses the month, weekday and holiday pattern, not year-specific current flight operations. See `reports/phase8_report.md` for metrics and calibration limitations.
