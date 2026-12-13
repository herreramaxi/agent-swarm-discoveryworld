# Collaborative Multi-Agent Swarms for Scientific Discovery in DiscoveryWorld

**Module:** Advanced Architectures and Applications in Agentic AI (Dundalk Institute of Technology)  
**Author:** Maximiliano Herrera (D00296830)

This repository implements **AgentSwarmV3**, a decentralized multi-agent architecture built with LangChain for collaborative scientific discovery in [DiscoveryWorld](https://github.com/allenai/discoveryworld), alongside single-agent baselines, a continual episodic and procedural memory pipeline, LangSmith evaluation notebooks, and **Swarm Monitor** (live and offline replay UI).

---

## Key Features

- **Five-Stage Architecture Evolution:** Non-agentic baselines (`RandomAgent`, `SingleLLMAgent`, `SingleLLMAgentDelta`) -> single-agent ReAct (`AgenticPlayer`) -> `AgentSwarm` (`V1` wake-up loop) -> `AgentSwarmV2` (continuous ReAct + prompt/tool synchronization) -> **`AgentSwarmV3`** (deterministic `PhaseBarrier` auto-ticking + zero-token `wait_for_message`).
- **System 1 / System 2 Split:** Deliberative ReAct planning and post-run learning on `gpt-6-luna` (System 2) paired with fast single-pass `Noul` recipient routing on `jev-latest` via `typesafe-sdk` / OpenRouter (`RouterSystem1`, System 1) over a SQLite WAL `Blackboard`.
- **Continual Dual Memory:** Local ChromaDB episodic memory (`text-embedding-3-small`) + Markdown procedural skills (`SKILL.md` with progressive disclosure) updated post-episode from sanitized trajectories (`sanitize_scorecard`).
- **Observability & Evaluation:** Unified multi-thread traces and train/test benchmarking in LangSmith (`eu.smith.langchain.com`) plus **Swarm Monitor** (FastAPI + Streamlit live viewer and offline run replay).

---

## Repository Structure

```text
project_code/
├── src/a4ai_project/
│   ├── llm.py                        # Central LLM registry (OpenAI, Groq, DeepSeek)
│   ├── dataset_manager.py            # LangSmith train/test dataset management
│   ├── video.py                      # Step-frame to MP4 video exporter
│   ├── agents/
│   │   ├── AgentsFactory.py          # Unified factory for baselines & AgenticPlayer
│   │   ├── shared_model.py           # Pydantic schemas (WorldAction, DialogueChoice, PassStep, FinishEpisode)
│   │   ├── baselines/                # RandomAgent, SingleLLMAgent, SingleLLMAgentDelta, AgentRunnerBaselines
│   │   └── agentic/
│   │       ├── AgenticPlayer/        # Single-agent LangChain ReAct baseline
│   │       ├── AgentSwarm/           # Swarm V1 + SharedEnvironment + RouterSystem1 + RunStatusAPI
│   │       ├── AgentSwarmV2/         # Swarm V2 (continuous ReAct + prompt/tool synchronization)
│   │       ├── AgentSwarmV3/         # Swarm V3 (Swarm, SwarmAgentHarness, PhaseBarrier, DiscoveryAgent)
│   │       └── common/               # ChromaDB episodic memory, SKILL.md manager, middlewares, learners
│   └── ui/                           # Swarm Monitor (Streamlit UI + BoardDataManager)
├── notebooks/                        # Interactive test & LangSmith benchmark notebooks (v5-v9)
├── results/                          # Exported CSV benchmark results (evaluation_results_v5.csv - v8.csv)
├── scripts/userstudy.py              # Original DiscoveryWorld interactive Pygame UI
├── .env.example                      # Template environment variables
└── pyproject.toml                    # uv dependencies + pinned forked DiscoveryWorld Git source
```

---

## Setup & Installation

### 1. Prerequisites
- **Python 3.13+** and **[uv](https://docs.astral.sh/uv/)**

### 2. Install Dependencies
`pyproject.toml` pins the forked [`herreramaxi/discoveryworld`](https://github.com/herreramaxi/discoveryworld) repository directly from Git (including the NPC dialogue observation fix and Python 3.12+ compatibility fix):

```powershell
uv sync
```

### 3. Environment Variables (`.env`)
Copy `.env.example` to `.env` in the project root and fill in your API keys:

```powershell
Copy-Item .env.example .env
```

```env
OPENAI_API_KEY=sk-...
OPENROUTER_API_KEY=sk-or-...

# Required on module import by src/a4ai_project/llm.py (placeholder values work if only running OpenAI models)
GROQ_API_KEY=gsk_placeholder
DEEPSEEK_API_KEY=sk-placeholder

# Optional: LangSmith EU tracing & evaluation
LANGSMITH_TRACING=true
LANGSMITH_ENDPOINT=https://eu.smith.langchain.com
LANGSMITH_API_KEY=lsv2_...
LANGSMITH_PROJECT=a4ai-discoveryworld
```

---

## Running Agents & Swarm Monitor

### 1. Run a Swarm V3 Episode (Python / Notebook)
See `notebooks/test_agentic_player_blackboard-v3.ipynb` for interactive single-episode runs, or run directly from Python:

```python
from a4ai_project.llm import get_llm
from a4ai_project.agents.agentic.AgentSwarm.runners.runner_configuration import RunnerConfiguration
from a4ai_project.agents.agentic.AgentSwarmV3.runners.swarm_agent_runner_ui import SwarmAgentRunnerUIV3

config = RunnerConfiguration(
    scenarioName="Proteomics",
    difficultyStr="Challenge",
    seed=3,
    numSteps=100,
    numUserAgents=2,
    model=get_llm("gpt-6-luna"),
    use_memory=True,
    learn_memory=False,
)

# Use SwarmAgentRunnerUIV3 to serve live updates to Swarm Monitor, or SwarmAgentRunnerV3 for headless runs
result = SwarmAgentRunnerUIV3(config=config).run()
```

### 2. Launch Swarm Monitor (Live & Replay UI)
In a separate terminal, start the Streamlit dashboard. During an active `SwarmAgentRunnerUIV3` run it connects automatically to the background FastAPI status server (`127.0.0.1:8082`); otherwise it replays any saved `frames-thread<id>/` folder from disk:

```powershell
uv run streamlit run .\src\a4ai_project\ui\main_page_streamlit.py
```

### 3. Export MP4 Video Replays & Original Pygame GUI
```powershell
# Compile saved step frames into an MP4 video (default 2 fps; use --fps 4 to speed up playback)
uv run python -m a4ai_project.video notebooks/video/frames-thread920114 --fps 4

# Optional: play DiscoveryWorld manually in its original Pygame window
uv run python scripts/userstudy.py
```

*(Note: if `scripts/userstudy.py` reports a missing `assets/logo/logo.png` file in the upstream package, copy `logo.png` from the DiscoveryWorld repository into `.venv/Lib/site-packages/discoveryworld/assets/logo/logo.png`.)*

---

## Reproducing Report Benchmarks

Key notebooks in `notebooks/` and their corresponding CSV outputs in `results/`:

| Notebook | Description | Output CSV |
| :--- | :--- | :--- |
| `evaluation_pipeline-v5.ipynb` | Initial 80-step baselines (`LLMAgent`) and early `v5` cross-seed skill-overfitting diagnosis | `results/evaluation_results_v5.csv` |
| `evaluation_pipeline-v6.ipynb` | **Main benchmark (100 steps):** `AgenticPlayer` (1x) vs. `SwarmV3 No-Mem` (2x) vs. `SwarmV3 + Mem` (2x) across continual train (`seeds 0-2`) and held-out test (`seeds 3-4`) | `results/evaluation_results_v6.csv` |
| `evaluation_pipeline-v7.ipynb` | Context compaction ablation (`30k` token trigger) | `results/evaluation_results_v7.csv` |
| `evaluation_pipeline-v8.ipynb` | 3-agent swarm scaling ablation (`numUserAgents=3`) | `results/evaluation_results_v8.csv` |
| `system1.ipynb` | Standalone `RouterSystem1` (`jev-latest`) routing probability checks | - |
