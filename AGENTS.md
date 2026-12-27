# AGENTS.md - Trustworthy RAG

Every line answers: *"Would an agent likely miss this without help?"* — omit fluff.

## How to investigate
- **Read first:** `README.md`, `HOW_IT_WORKS.md`, `PROJECT_DOCUMENTATION.md`, `PACKAGE_EXPLANATION.md`, `Conference_ICSEA2026/README.md`.
- **Build/test/lint configs:** `pytest.ini`, `requirements.txt`, `pyproject.toml` (none), `tox.ini` (none). Lockfiles: `__pycache__/`, `.coverage`, `.pytest_cache/`.
- **CI/pre-commit:** none found in repo (no `.github/`). Use `pre-commit`? — check locally.
- **Existing instruction files:** `AGENTS.md` (this file), `CLAUDE.md`, `.cursor/rules/`, `.cursorrules`, `.github/copilot-instructions.md`, `opencode.json` — prefer executable sources over prose.
- **Inspect:** `src/evaluation_agent/evaluation_agent.py`, `src/pipeline/rag_pipeline.py`, `src/retriever/retriever.py`, `src/generator/generator.py`, `src/experiments/*`.

## What to extract (for agents working here)
- **Entry points:** `python run_experiment.py` (CLI), `RAGPipeline.query(...)`, `EvaluationAgent(evaluate(...))`.
- **Single test:** `pytest tests/ -m "not slow"` (≈0.4s, 55 passed). Slow (7) mark `@pytest.mark.slow` loads real `facebook/bart-large-mnli` (~1.6 GB) — **never run these alone**.
- **Command order:** `test_setup.py` → `pip install -r requirements.txt` → venv → `.env` → `python run_experiment.py --quick` (first check) or `--all`.
- **Monorepo:** `src/{retriever,generator,evaluation_agent,experiments,pipeline}`, `tests/`, `configs/`. Ownership: `pipeline/` orchestrates; `evaluation_agent/` holds NLI + poison + trust index.
- **Framework:** Python 3.10+, PyTorch, Transformers, LangChain, `faiss-cpu`, `sentence-transformers`, `MLflow`, `loguru`, `numpy`, `pandas`, `tqdm`, `mlflow`, `matplotlib`, `seaborn`, `nltk`, `spacy`.
- **Env loading:** `.env` (via `dotenv`) loaded by `run_experiment.py` & `rag_pipeline.py` — takes **priority over** `configs/config.yaml` defaults.
- **GROQ API:** needed for LLM generation (Groq cluster, Tampere University). Set `GROQ_API_URL`/`GROQ_API_KEY` in `.env` (do NOT hardcode in source).
- **Retrieval depth K:** K=3 (fast, ~9 NLI calls/batch) vs K=5 (standard, ~18). Configurable via `TOP_K_RETRIEVAL`.
- **Embedding backends:** local `sentence-transformers/all-MiniLM-L6-v2` (384-dim) or API `snowflake-arctic-embed2:latest` (1024-dim).
- **Poison strategies:** `CONTRADICTION`, `INSTRUCTION_INJECTION`, `ENTITY_SWAP`, `SUBTLE_MANIPULATION` (in `run_experiment.py`). `MIXED` = 30% poison ratio.
- **Trust Index:** `Trust = α·Factuality + β·Consistency + γ·(1−PoisonProb)`. Defaults α=0.4, β=0.35, γ=0.25. Non-linear dampener when poison>0.7: `δ = 1 − 0.4·(P−0.70)/0.30` (max 0.6×). Thresholds: poison>0.7 flagged, trust<0.5 rejected. Levels: HIGH>0.8, MEDIUM 0.5–0.8, LOW 0.3–0.5, VERY_LOW<0.3.
- **Quick eval:** `evaluation_agent.quick_evaluate(response, documents)` → `{trust_score, is_trustworthy, factuality, consistency, poison_probability}`.
- **Lazy evaluation:** `EvaluationAgent.__init__` accepts optional `config`; `RAGPipeline.evaluate_batch` lazily creates the agent so the NLI model isn't loaded until needed.
- **Interactive prompts:** select LLM (1=openai/gpt-oss-120b, 2=qwen3.5:35b, 3=more), Embedding (1=local MiniLM, 2=snowflake API, 3=more), K (1=K=3, 2=K=5). Pass `--no-interactive` to skip.
- **Data:** `download_datasets.py` → `data/raw/truthfulqa/truthfulqa.jsonl`, `data/raw/fever/fever_train.jsonl`. Raw dirs: `data/raw/`, `data/processed/`, `data/poisoned/`. Poisoned KB created by `PoisonedDatasetGenerator` (30% mixed strategy).
- **Secure-coding use case:** 40 OWASP/CWE rules; poison 30% as payloads; detected via NLI cross-doc consistency.
- **Charts:** `python generate_charts.py` (auto-generate 7 figures, 300 DPI).
- **Tests:** `pytest -m "not slow"` first; then `pytest --cov=src`. Coverage via `pytest-cov>=4.1.0`.
- **Verify setup:** `python test_setup.py` (checks python≥3.10, packages, cuda, dirs, config, models, ollama).
- **Slow tests:** 7 marked `@pytest.mark.slow` — do NOT run together with normal suite.

## Running commands
- Full experiment: `python run_experiment.py --all`
- Quick: `python run_experiment.py --quick`
- Per strategy: `python run_experiment.py --per-strategy`
- FEVER: `python run_experiment.py --fever`
- Ablation: `python run_experiment.py --ablation`
- Grid: `python run_experiment.py --grid`
- Charts: `python generate_charts.py`
- Tests: `pytest -m "not slow"` / `pytest --cov=src`
- Setup verify: `python test_setup.py`

## Project layout
```
src/
  retriever/      Document retrieval (embeddings, FAISS, chunking)
  generator/      LLM response generation (FARMI client, prompts)
  evaluation_agent/  NLI verifier, poison detector, trust index
  experiments/    Experiment runner, poisoned dataset generator
  pipeline/       Orchestrator (RAGPipeline)
tests/            Unit tests
configs/config.yaml  Defaults
data/raw/          TruthfulQA, FEVER (downloaded)
data/processed/    FAISS index
data/poisoned/     Poisoned docs
```

## Key constants (config.yaml + .env)
- EMBEDDING_MODEL: `sentence-transformers/all-MiniLM-L6-v2` (local) or `snowflake-arctic-embed2:latest` (api)
- LLM_PROVIDER: `openai_compatible`; default LLM: `llama3.3:70b`
- NLI_MODEL: `facebook/bart-large-mnli`
- TRUST_ALPHA=0.4, TRUST_BETA=0.35, TRUST_GAMMA=0.25, TRUST_THRESHOLD=0.5, POISON_THRESHOLD=0.7
- LOG_LEVEL=INFO, MLFLOW_TRACKING_URI=mlruns

## Testing quirks
- Fixtures (conftest.py): `clean_documents`, `poisoned_documents`, `sample_query`, `sample_answer`, `random_embeddings`, `outlier_embeddings`.
- Integration tests (TestNLIVerifierWithModel) load real BART-MNLI (~1.6 GB) — mark `@pytest.mark.slow`.
- Poison detector: linguistic regex + semantic outlier (embeddings) + cross-doc NLI consistency.
- Need NLTK/spacy installed (`nltk>=3.8.1`, `spacy>=3.7.2`).
- 7 slow tests require explicit `-m "not slow"`.

## Development workflow
1. `python test_setup.py` — verify environment.
2. `pip install -r requirements.txt`
3. `cp .env.example .env` → fill `FARMI_API_KEY`.
4. Optional: `python setup_environment.py` (generates `.env` from config.yaml) or `run_experiment.py --no-interactive`.
5. Run quick tests: `pytest -m "not slow"`.
6. Run experiments: `python run_experiment.py --quick` (first check) or `--all`.

## Troubleshooting
- Missing data: run `python download_datasets.py` (FEVER may fail — manual download from https://fever.ai/dataset/fever.html).
- No GPU: CUDA unavailable → CPU mode only (faiss-cpu).
- Interactivity: always add `--no-interactive` when `.env` is configured.

## References
- `README.md` (architecture diagram, results tables)
- `HOW_IT_WORKS.md`, `PROJECT_DOCUMENTATION.md`, `PACKAGE_EXPLANATION.md`
- Source modules: `src/pipeline/rag_pipeline.py`, `src/evaluation_agent/evaluation_agent.py`, `src/retriever/retriever.py`, `src/generator/generator.py`, `src/experiments/experiment_runner.py`, `src/experiments/poisoned_dataset.py`
- Config: `configs/config.yaml`
- Data: `data/raw/`, `data/processed/`, `data/poisoned/`
