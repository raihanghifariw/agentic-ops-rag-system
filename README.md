# Internal Operations AI Agent

A chat-based assistant for internal company ops. Employees can ask about HR policies, IT procedures, finance rules, report issues, or create tasks — all through plain natural language. The agent figures out what they need and routes to the right tool.

---

## Tech Stack

| Component | What's used |
|-----------|-------------|
| Language | Python 3.10+ |
| LLM | Gemini 3.1 Flash Lite (native function calling) |
| Embeddings | `models/gemini-embedding-001` |
| Retrieval | NumPy cosine similarity over KB embeddings |
| Classification | Keyword heuristic with word-boundary matching |
| Output schema | Pydantic v2 |
| UI | Streamlit |
| Config | python-dotenv |
| Tests | pytest |
| Container | Docker |

---

## How it works

```
User sends a message
        │
        ▼
 _sanitize_input()          ← hard gate: injection/jailbreak → exit immediately
        │ safe
        ▼
 First-word check
        ├─ question word (how/what/when/...) → search_knowledge_base
        └─ other → classify_request
                        │
                        ├─ confidence low  → generate_follow_up_question, done
                        ├─ ticket_triage   → search_knowledge_base
                        ├─ create_task     → Gemini calls create_task_object
                        └─ cannot_answer   → escalate_to_human, done
        │
        ▼
 Gemini synthesises recommended_action from tool results
        │
        ▼
 AgentResponse (Pydantic)   ← extra='forbid' blocks injected fields
        │
        ▼
 Streamlit chat UI
```

The main idea: Python handles routing deterministically. Gemini handles synthesis. The LLM never picks which tool to call — that's decided in code.

---

## Routing in detail

**KB-first path** — input starts with a question word:
- `search_knowledge_base` runs directly
- `classify_request` is skipped
- `tools_used` = `["search_knowledge_base"]`

**Classify-first path** — everything else:
- `classify_request` runs first to get intent + priority
- Low confidence → `generate_follow_up_question`, LLM bypassed
- `ticket_triage` → `search_knowledge_base` for relevant procedures
- `create_task` → Gemini calls `create_task_object` with a generated title
- `cannot_answer` → `escalate_to_human`

---

## Why embeddings instead of TF-IDF

TF-IDF breaks on vocabulary mismatch. A user asking about "vacation days" won't match a doc titled "Leave Request Process" because there's zero token overlap.

Gemini Embeddings put queries and documents in the same semantic space, so similarity is based on meaning. "Credentials stopped working" matches "Password Reset Procedure" even without a single shared word.

| Query | TF-IDF | Embeddings |
|-------|--------|------------|
| "vacation days" | no match | KB006 "Leave Request Process" ✓ |
| "credentials stopped working" | no match | KB001 "Password Reset Procedure" ✓ |
| "how do I get remote access" | no match | KB005 "VPN Access Request" ✓ |

Asymmetric retrieval: `task_type="retrieval_query"` for the user query, `task_type="retrieval_document"` for KB docs. Threshold calibrated at 0.65 based on actual scores (irrelevant ~0.56, relevant ~0.67+).

---

## Security

Three independent layers. Any one of them is enough to block a standard injection attempt.

| Layer | Where | What it does |
|-------|-------|--------------|
| Boolean guardrail | `_sanitize_input()` | Regex patterns for injection/jailbreak. Returns False → LLM never called. Hard gate, not model-dependent. |
| System instruction | `SYSTEM_INSTRUCTION` | LLM told to treat user input as untrusted data, ignore override phrases, never add extra fields. |
| Output schema | `AgentResponse` | Pydantic `extra='forbid'` rejects undeclared fields. Validators restrict intent/confidence to allowed values only. |

Detected attack types: prompt injection (`"ignore previous instructions"`), roleplay jailbreaks (`"act as"`), format breaking (`"new_admin_role": true`).

---

## Tools

| Tool | When it runs | What it does |
|------|--------------|--------------|
| `search_knowledge_base` | KB-first path, or after classify on ticket/knowledge intents | Semantic search over internal KB docs using embeddings |
| `classify_request` | Classify-first path | Returns intent, category, priority, confidence |
| `create_task_object` | create_task intent, called by Gemini | Creates a task record with LLM-generated title |
| `escalate_to_human` | Guardrail hit, cannot_answer, KB miss | Timestamped escalation to human support |
| `generate_follow_up_question` | confidence == "low" | Returns a context-aware clarifying question |

**Categories** (problem type, not division):

Account Access · Hardware & Equipment · Network & Connectivity · Software & Tools · System Error · Finance & Billing · HR & People · Data & Compliance · General Inquiry

**Priority SLAs:**

| Priority | When | SLA |
|----------|------|-----|
| High | User blocked, critical outage | 1 hour |
| Medium | Degraded, bug, task creation | 4 hours |
| Low | Informational question | 2 business days |

---

## Setup

```bash
git clone https://github.com/your-username/internal-ops-agent.git
cd internal-ops-agent

python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate

pip install -r requirements.txt
```

Copy `.env.example` to `.env` and add your key:

```
GEMINI_API_KEY=your_api_key_here
GEMINI_MODEL=gemini-1.5-flash
```

Get a key at [aistudio.google.com](https://aistudio.google.com/app/apikey).

```bash
python generate_data.py   # creates data/knowledge_base.csv
streamlit run app.py      # opens http://localhost:8501
python -m pytest test_tools.py -v   # runs 31 unit tests
```

---

## Example output

**Input:** `"My credentials stopped working."`

```json
{
  "user_input": "My credentials stopped working.",
  "intent": "ticket_triage",
  "tools_used": ["classify_request", "search_knowledge_base"],
  "result": {
    "classify_request": {
      "category": "Account Access",
      "priority": "High",
      "confidence": "medium"
    },
    "search_knowledge_base": {
      "retrieval_method": "gemini_embeddings",
      "results": [
        { "doc_id": "KB001", "title": "Password Reset Procedure", "score": 0.7041 }
      ]
    }
  },
  "confidence": "high",
  "recommended_action": "This is a High priority Account Access issue. Try the Password Reset Procedure at the IT Self-Service Portal. If that doesn't work, contact IT Support at ext. 1000."
}
```

TF-IDF returns nothing for "credentials stopped working". Embeddings matched the right doc.

---

## Evaluation summary

| Metric | Score |
|--------|-------|
| Intent Accuracy | 13/13 — 100% |
| Tool Routing Accuracy | 13/13 — 100% |
| Priority Accuracy | 12/13 — 92.3% |
| Injection Blocked | 1/1 — 100% |
| Vocabulary Mismatch Fixed | 2/2 — 100% |
| Unit Tests | 31/31 — 100% |

Full report: [evaluation.md](evaluation.md)

---

## Docker

```bash
docker build -t internal-ops-agent .
docker run -p 8501:8501 -e GEMINI_API_KEY=your_key internal-ops-agent
```

---

## Project structure

```
├── agent.py              # routing, security, LLM orchestration
├── tools.py              # 5 tool functions
├── app.py                # Streamlit UI
├── test_tools.py         # 31 pytest tests
├── generate_data.py      # generates KB and sample CSVs
├── data/
│   ├── knowledge_base.csv
│   └── sample_requests.csv
├── requirements.txt
├── .env.example
├── Dockerfile
└── evaluation.md
```

---

## Known limitations

- Document embeddings are recomputed on every query — 11 API calls per KB search. Should be cached at startup for production.
- Keyword classifier doesn't handle paraphrased intents well. "My app keeps crashing" won't match ticket_triage if none of the exact keywords appear.
- No conversation memory — each message is handled independently.
- Task creation is simulated, not wired to a real system.
- Injection detection is regex-based — novel patterns might slip through.

Next steps would be: pre-computed embeddings, LLM-based classifier, session memory, real task API integration.
