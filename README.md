# BWA · Blog Writing Agent

A multi-agent system built with **LangGraph** that turns a single topic into a
complete, well-structured technical blog draft — routing research, planning an
outline, writing every section in parallel, and optionally generating
illustrations. It ships with a polished **Streamlit** UI that streams each step
of the workflow live.

<p align="center">
  <img src="docs/screenshot.png" alt="Blog Writing Agent Streamlit interface" width="720">
</p>

---

## Highlights

- **Agentic workflow, not a single prompt.** A LangGraph state graph coordinates
  a router, a planner (orchestrator), parallel section writers, and an
  illustrator — the orchestrator–worker pattern.
- **Smart research routing.** The router classifies each topic as *closed book*
  (evergreen), *hybrid* (needs fresh examples), or *open book* (news roundup) and
  only searches the web when it helps.
- **Grounded output.** In open-book mode, factual claims must be backed by
  retrieved source URLs, which are cited inline; unsupported claims are flagged
  rather than invented.
- **Parallel drafting.** Sections fan out to concurrent workers with LangGraph
  `Send`, then are reassembled in order — faster drafts without losing structure.
- **Structured generation throughout.** Pydantic schemas (`Plan`, `Task`,
  `RouteDecision`, `ImagePlan`) keep every LLM step typed and validated.
- **Production-minded UX.** Live progress streaming, graceful handling of auth /
  rate-limit / connection errors, and Markdown / ZIP export.

## Architecture

```mermaid
flowchart LR
    START([Topic]) --> R[Router]
    R -->|needs research| RES[Web Research]
    R -->|evergreen| O[Orchestrator / Planner]
    RES --> O
    O -->|fan out sections| W1[Worker]
    O --> W2[Worker]
    O --> W3[Worker]
    W1 --> M[Assemble Draft]
    W2 --> M
    W3 --> M
    M -->|illustrations on| I[Illustrator]
    M -->|off| F[Finish]
    I --> END([Markdown draft])
    F --> END
```

| Node | Responsibility |
| --- | --- |
| **Router** | Decides `closed_book` / `hybrid` / `open_book` and drafts search queries. |
| **Research** | Retrieves and de-duplicates sources via Tavily, or OpenAI web search as a fallback. |
| **Orchestrator** | Produces a validated 5–9 section `Plan` with goals, bullets, and word targets. |
| **Workers** | Write one section each, concurrently, grounded in the plan and evidence. |
| **Assemble** | Merges sections back into ordered Markdown. |
| **Illustrator** | Optionally generates up to two illustrations with inline alt text and captions. |

## Tech stack

**LangGraph** · **LangChain** · **OpenAI** (`gpt-4.1-mini`, image model) ·
**Tavily** (optional web search) · **Pydantic v2** · **Streamlit** · Python 3.11

## Quickstart

Requires Python 3.11.

```bash
# 1. Install
python -m pip install -r requirements.txt

# 2. Add your key (optional — you can also paste keys in the app)
cp .env.example .env            # then edit .env and set OPENAI_API_KEY

# 3. Run
python -m streamlit run streamlit_app.py
```

Then open the local URL Streamlit prints. Enter a topic, adjust the draft
settings, and generate. Without a local `.env`, the app shows a field to paste an
OpenAI key (and optionally a Tavily key) at runtime.

## How it works

1. **Route** — the topic is classified and, if needed, turned into scoped search
   queries.
2. **Research** — sources are fetched and de-duplicated by URL (skipped for
   evergreen topics).
3. **Plan** — the orchestrator returns a typed outline: audience, tone, blog
   kind, and 5–9 sections each with a goal, bullets, and a word target.
4. **Write** — sections are dispatched to parallel workers; each worker follows
   its section spec and cites evidence when required.
5. **Assemble** — sections are sorted by ID and merged into one Markdown document.
6. **Illustrate** *(optional)* — the illustrator plans and generates images and
   embeds them with alt text and captions.

The whole run streams node-by-node to the UI, so you watch the outline appear,
then sections fill in, then the draft assemble.

## Project structure

```
blog-writing-agent/
├── streamlit_app.py        # Entrypoint (wires up src/ and launches the UI)
├── src/bwa/
│   ├── agent.py            # LangGraph graph, nodes, and Pydantic schemas
│   └── ui.py               # Streamlit interface
├── docs/
│   └── screenshot.png
├── requirements.txt
├── pyproject.toml
└── .env.example
```

Reuse the agent without the UI:

```python
from bwa.agent import app, Credentials

result = app.invoke(
    {"topic": "A gentle introduction to vector databases", "generate_images": False},
    context=Credentials(openai="sk-..."),
)
print(result["final"])   # Markdown draft
```

## Deploy to Streamlit Community Cloud

1. Push this repository to GitHub.
2. In [Streamlit Community Cloud](https://share.streamlit.io/), choose **Create
   app**, select the repo and branch, and set the entrypoint to
   `streamlit_app.py` (Python 3.11 under Advanced settings).
3. Leave hosted secrets empty so visitors supply their own API keys, or set
   `OPENAI_API_KEY` / `TAVILY_API_KEY` as app secrets.

## Notes

- Generation calls the OpenAI API and incurs usage cost on your key.
- In auto mode, BWA may return a draft with a notice when it needs research but
  finds no usable sources — always review time-sensitive claims and links before
  publishing.
