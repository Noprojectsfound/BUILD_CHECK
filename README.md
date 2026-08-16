# BUILDCheck India

Pre-submission advisory system for checking architectural building plans
against Indian municipal building regulations (current target: Bengaluru /
BBMP-style regulations, kept externally configurable — see
`ARCHITECTURE.md`).

## Status

Phase 1 complete: foundation, architecture, and shared data contracts.
See `PROJECT_SCOPE.md` for what's implemented vs. what's owned by later
phases, and `ARCHITECTURE.md` for the full pipeline and module boundaries.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # fill in GROQ_API_KEY etc. locally; never commit .env
```

## Run tests

```bash
pytest tests/ -v
```

## Run the API skeleton

```bash
uvicorn backend.app.main:app --reload
# -> GET http://localhost:8000/health
```

## Directory structure

```
backend/
    app/            # FastAPI app wiring
    schemas/        # all shared models/enums — THE contract
    cv_extraction/  # extractor interfaces (Phase 2 implements logic)
    compliance/     # compliance interfaces (Phase 4 implements logic)
    rag/            # Phase 3
    runtime_rules/  # runtime rule + rule engine interfaces
    tools/          # unit conversion, logging
    config.py       # centralized settings
frontend/           # Phase 6
data/
    regulations/    # source regulation documents
    runtime_rules/  # compiled RuntimeRuleDefinition records (JSON/YAML)
    test_plans/     # sample plans for testing
    vector_store/   # FAISS/BM25 index artifacts
tests/
```

## Contributing (team contract)

If you're building against this: import from `backend/schemas/`,
`backend/compliance/interfaces.py`, `backend/cv_extraction/interfaces.py`,
or `backend/runtime_rules/contracts.py` — not from each other's
work-in-progress modules. See `ARCHITECTURE.md` for exactly which stage
owns which contract.
