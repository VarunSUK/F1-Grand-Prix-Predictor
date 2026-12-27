# F1 Grand Prix Predictor

Estimates each driver's chance of winning a Grand Prix from the starting grid, qualifying pace and form so far that season. Covers every race from 2021 to 2026.

![Predicted winner of the 2026 Australian Grand Prix, with the ranking and the inputs behind it](docs/prediction.png)

## Results

The model was trained on 2021 to 2024 (90 races) and tested on the 47 races of 2025 and 2026, which it had never seen:

| | Model | Always pick pole position |
|---|---|---|
| Correct winner | 29 of 47 (62%) | 31 of 47 (66%) |
| Winner among its top 3 | 96% | 91% |
| Podium places correct | 67% | 67% |

**The model does not beat picking the pole sitter as the winner.** What it adds is a probability for every driver, so a clear favourite looks different from an open race. It did better in 2026 (17 of 23) than in 2025 (12 of 24). Full numbers are in [`backend/model/metrics.json`](backend/model/metrics.json).

The app says so when you pick a race from the training years, because predictions look better there than they would on a new race.

## How it works

The model is LightGBM, and it only uses what is known before the race:

| Input | Share of the model's decisions |
|---|---|
| Gap to the fastest qualifying time | 35% |
| Points so far, compared with the leading driver | 22% |
| Grid position | 21% |
| Team points so far, compared with the leading team | 15% |
| Average of the last three finishes | 7% |

It does not know about weather, tyres, strategy or how hard a track is to overtake on.

| Path | Contents |
|---|---|
| `backend/` | FastAPI service, trained model and race data |
| `frontend/` | React app |
| `train_model.py` | Trains and tests the model |

## Run it locally

You need Python 3.10 to 3.12 and Node.js 18 or newer. The trained model and race data are included.

**Backend**

```bash
git clone https://github.com/VarunSUK/F1-Grand-Prix-Predictor.git
cd F1-Grand-Prix-Predictor/backend
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn main:app
```

**Frontend** (new terminal, from the repo root), then open http://localhost:5173

```bash
cd frontend
npm install
npm run dev
```

**Retrain the model** (from the repo root, with the backend environment active)

```bash
python train_model.py
```

**Run the tests**

```bash
cd backend && python -m pytest
cd frontend && npx vitest run
```

## API

| Endpoint | Purpose |
|---|---|
| `GET /api/v1/predict/{season}/{round}` | Winner and win chances for every driver |
| `GET /api/v1/features/{season}/{round}` | The inputs for each driver |
| `GET /api/v1/seasons/{season}/races` | Races in a season |
| `GET /api/v1/model/info` | Model status |
| `GET /health` | Service status |

Races after the bundled data are fetched from the Jolpica API.

## Data

Race and qualifying results come from the [Jolpica F1 API](https://github.com/jolpica/jolpica-f1), the community successor to Ergast. The bundled copy, `backend/data/race_results.csv`, is reshaped from that data and is shared under its licence, [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), which allows non-commercial use only. This is an unofficial project and is not associated with Formula 1. Team logos belong to their owners.

## Author

Varun Sukhavasi · [LinkedIn](https://linkedin.com/in/varun-sukhavasi/) · [GitHub](https://github.com/VarunSUK)

The code is released under the [MIT License](LICENSE). The race data is not covered by it (see Data).
