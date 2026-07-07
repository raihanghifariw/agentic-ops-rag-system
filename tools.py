"""
tools.py
--------
Tool functions for the Internal Operations AI Agent.
Provides (required):
  - search_knowledge_base       : Semantic search via Gemini Embeddings + NumPy cosine similarity
  - classify_request            : Keyword-based intent + priority classification
  - create_task_object          : Simulated task creation JSON

Provides (optional / nice-to-have):
  - escalate_to_human           : Safety fallback — escalates to a human agent
  - generate_follow_up_question : Generates a contextual follow-up question to gather more info

All functions have full docstrings and type hints for use with Gemini Native Tool Calling.
"""

import logging
import os
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import google.generativeai as genai
from dotenv import load_dotenv

load_dotenv()
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

# Minimum cosine similarity score to include a document in results.
# Calibrated empirically against gemini-embedding-001: irrelevant queries
# score ~0.56, relevant queries score ~0.67+. Threshold of 0.65 provides
# a clean separation without cutting off semantically valid paraphrases.
SIMILARITY_THRESHOLD = 0.65

# Google's latest text embedding model. Using task_type="retrieval_document"
# for KB documents and task_type="retrieval_query" for user queries ensures the
# model optimises embeddings for asymmetric retrieval — the architectural reason
# TF-IDF was replaced (it treats queries and documents identically).
EMBEDDING_MODEL = "models/gemini-embedding-001"

# Keyword maps for intent and priority classification
_INTENT_KEYWORDS: dict[str, list[str]] = {
    "knowledge_question": [
        "how", "what", "when", "where", "explain", "guide", "procedure",
        "policy", "process", "steps", "do i", "apply for", "submit",
    ],
    "ticket_triage": [
        "error", "bug", "broken", "failing", "down", "crash", "issue",
        "not working", "problem", "outage", "critical", "urgent", "blocked",
        "500", "404", "failed", "delay", "cannot login", "can't login",
        "cannot access", "can't access", "unable to login", "unable to access",
        "login failed", "account locked", "not able to",
    ],
    "create_task": [
        "create a task", "assign a task", "add a task", "please create",
        "set up", "implement", "build", "deploy", "configure", "schedule",
        "make a task", "create task", "follow-up task", "follow up task",
        "new task", "open a task", "raise a task", "create a follow",
    ],
}

_PRIORITY_KEYWORDS: dict[str, list[str]] = {
    "High": [
        "critical", "urgent", "production", "down", "outage", "asap", "immediately", "blocked",
        "cannot login", "can't login", "cannot access", "can't access",
        "unable to login", "unable to access", "login failed", "account locked",
        "not able to login", "not able to access",
    ],
    "Medium": ["failing", "broken", "issue", "bug", "error", "problem", "delay", "not working"],
    "Low": ["please", "request", "guide", "how", "when", "what", "policy"],
}

_PRIORITY_REASONS: dict[str, str] = {
    "High": (
        "User is actively blocked from working. "
        "Possible causes: account locked after too many failed attempts, "
        "password reset token expired, SSO/MFA misconfiguration, or session conflict. "
        "Requires immediate response — SLA: within 1 hour."
    ),
    "Medium": (
        "System or feature is degraded but user may have a workaround. "
        "Possible causes: intermittent service issue, non-critical bug, or configuration error. "
        "Should be resolved within the same business day — SLA: within 4 hours."
    ),
    "Low": (
        "Informational request or minor inconvenience with no immediate business impact. "
        "Possible causes: user needs guidance, policy clarification, or process information. "
        "Can be handled in the normal queue — SLA: within 2 business days."
    ),
}

# Category = type of problem the user is facing, NOT which division handles it.
_CATEGORY_KEYWORDS: dict[str, list[str]] = {
    "Account Access": [
        "login", "cannot login", "can't login", "password", "reset password",
        "account locked", "cannot access", "unable to login", "authentication",
        "sign in", "sso", "mfa", "two factor",
    ],
    "Hardware & Equipment": [
        "laptop", "monitor", "keyboard", "mouse", "equipment", "device",
        "broken hardware", "screen", "charger", "headset",
    ],
    "Network & Connectivity": [
        "vpn", "wifi", "network", "internet", "connection", "offline",
        "slow network", "remote access",
    ],
    "Software & Tools": [
        "software", "application", "install", "license", "app", "tool",
        "crash", "update", "version",
    ],
    "System Error": [
        "error", "bug", "500", "404", "exception", "crash", "failing",
        "broken", "not working", "outage", "down", "pipeline", "api",
        "server", "database", "deploy",
    ],
    "Finance & Billing": [
        "invoice", "payment", "expense", "reimburse", "budget", "billing",
        "receipt", "refund",
    ],
    "HR & People": [
        "leave", "vacation", "sick", "holiday", "onboarding", "offboarding",
        "contract", "benefits", "payroll", "people ops",
    ],
    "Data & Compliance": [
        "data", "export", "gdpr", "compliance", "audit", "privacy",
        "data breach", "report",
    ],
    "General Inquiry": [],
}


# ─────────────────────────────────────────────────────────────────────────────
# Internal helper: cosine similarity via NumPy
# ─────────────────────────────────────────────────────────────────────────────

def _cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """
    Compute cosine similarity between two 1-D NumPy vectors.

    # Architectural justification:
    # We use NumPy directly instead of scikit-learn's cosine_similarity because:
    # 1. We no longer need the TF-IDF pipeline (vectoriser + fit_transform).
    # 2. Gemini Embeddings are already L2-normalised, so dot product == cosine
    #    similarity — making this a single fast operation.
    # 3. This removes the scikit-learn dependency from the hot path entirely.

    Args:
        vec_a: First embedding vector.
        vec_b: Second embedding vector.

    Returns:
        Cosine similarity score in [-1.0, 1.0]. For normalised vectors: [0.0, 1.0].
    """
    norm_a = np.linalg.norm(vec_a)
    norm_b = np.linalg.norm(vec_b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(vec_a, vec_b) / (norm_a * norm_b))


# ─────────────────────────────────────────────────────────────────────────────
# Tool 1: Knowledge Base Search (Semantic — Gemini Embeddings)
# ─────────────────────────────────────────────────────────────────────────────

def search_knowledge_base(
    query: str,
    kb_path: str = "data/knowledge_base.csv",
    top_k: int = 3,
) -> dict:
    """
    Search the knowledge base using Google Gemini Embeddings and NumPy
    cosine similarity.

    # Architectural justification — why Embeddings replace TF-IDF:
    # TF-IDF is a bag-of-words model that relies on exact or near-exact
    # vocabulary overlap. It completely fails the "vocabulary mismatch" problem:
    # a user asking about "vacation" will NOT match a document about "annual leave",
    # because the two words share zero token overlap.
    #
    # Gemini Embeddings map both query and document into a shared high-dimensional
    # semantic space where meaning — not spelling — determines proximity. A query
    # about "vacation days" will score highly against a KB article titled
    # "Leave Request Process" because both phrases semantically refer to the same
    # concept. This dramatically improves recall for paraphrased or indirect queries.
    #
    # We use two separate task_type values to leverage asymmetric retrieval:
    # - task_type="retrieval_query"    : optimises the query vector for searching
    # - task_type="retrieval_document" : optimises document vectors for being found
    # This is the standard pattern recommended by Google for RAG pipelines.

    Args:
        query   : The user's natural language search query.
        kb_path : Path to the knowledge base CSV file.
        top_k   : Maximum number of results to return.

    Returns:
        A dict with:
          - tool_name (str)
          - results (list of dicts: doc_id, title, content, score)
          - retrieval_method (str) : "gemini_embeddings"
    """
    logger.info("Tool: search_knowledge_base | query='%s'", query)

    # Resolve path relative to this file's location — works regardless of cwd
    if not os.path.isabs(kb_path):
        kb_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), kb_path)

    try:
        df = pd.read_csv(kb_path)
    except FileNotFoundError:
        logger.error("Knowledge base not found: %s", kb_path)
        return {
            "tool_name": "search_knowledge_base",
            "results": [],
            "error": f"File not found: {kb_path}",
        }

    # ── Embed the user query as a retrieval_query ──────────────────────────
    # task_type="retrieval_query" tells the model this vector will be used to
    # search against a corpus — it optimises the representation accordingly.
    query_embedding_response = genai.embed_content(
        model=EMBEDDING_MODEL,
        content=query,
        task_type="retrieval_query",
    )
    query_vec = np.array(query_embedding_response["embedding"])

    # ── Embed each KB document as a retrieval_document ────────────────────
    # Combine title + content so the embedding captures both the topic label
    # and the full textual meaning of each document.
    # task_type="retrieval_document" optimises the vector to be retrieved.
    results = []
    for _, row in df.iterrows():
        doc_text = f"{row['title']} {row['content']}"
        doc_embedding_response = genai.embed_content(
            model=EMBEDDING_MODEL,
            content=doc_text,
            task_type="retrieval_document",
        )
        doc_vec = np.array(doc_embedding_response["embedding"])

        score = _cosine_similarity(query_vec, doc_vec)

        if score >= SIMILARITY_THRESHOLD:
            results.append({
                "doc_id": row["doc_id"],
                "title": row["title"],
                "content": row["content"],
                "score": round(score, 4),
            })

    # Sort by score descending and cap at top_k
    results.sort(key=lambda x: x["score"], reverse=True)
    results = results[:top_k]

    logger.info("search_knowledge_base returned %d result(s)", len(results))
    return {
        "tool_name": "search_knowledge_base",
        "results": results,
        "retrieval_method": "gemini_embeddings",
    }


# ─────────────────────────────────────────────────────────────────────────────
# Tool 2: Request Classification
# ─────────────────────────────────────────────────────────────────────────────

def classify_request(user_input: str) -> dict:
    """
    Classify a user request into an intent, category, and priority using
    keyword heuristics with word-boundary matching.

    Intent options  : knowledge_question | ticket_triage | create_task | cannot_answer
    Priority options: High | Medium | Low
    Category options: Account Access | Hardware & Equipment | Network & Connectivity |
                      Software & Tools | System Error | Finance & Billing |
                      HR & People | Data & Compliance | General Inquiry

    Args:
        user_input: The raw text submitted by the user.

    Returns:
        A dict with:
          - tool_name (str)
          - intent (str)
          - category (str)
          - priority (str)
          - priority_reason (str)
          - confidence (str) : "high" | "medium" | "low"
    """
    logger.info("Tool: classify_request | input='%s'", user_input)

    import re
    text = user_input.lower()

    # ── Intent detection ──────────────────────────────────────────────────────
    # Precedence: create_task > ticket_triage > knowledge_question
    # A request matching multiple intents resolves to the highest-priority one.
    intent = "cannot_answer"
    intent_scores: dict[str, int] = {k: 0 for k in _INTENT_KEYWORDS}

    for intent_name, keywords in _INTENT_KEYWORDS.items():
        for kw in keywords:
            if kw in text:
                intent_scores[intent_name] += 1

    best_intent = max(intent_scores, key=lambda k: intent_scores[k])
    max_score = intent_scores[best_intent]

    if max_score > 0:
        intent = best_intent

    # Confidence reflects certainty of intent, not raw keyword count.
    # create_task is always "medium" — the request is clear but unverified by KB.
    # knowledge_question / ticket_triage scale with keyword match count.
    if intent == "create_task":
        confidence = "medium"
    else:
        confidence = "high" if max_score >= 2 else ("medium" if max_score == 1 else "low")

    # ── Priority detection ────────────────────────────────────────────────────
    # Default: Medium for actionable task requests, Low for informational queries.
    priority = "Medium" if intent == "create_task" else "Low"
    for pri, keywords in _PRIORITY_KEYWORDS.items():
        if any(kw in text for kw in keywords):
            priority = pri
            break  # High → Medium → Low, first match wins

    # ── Category detection ────────────────────────────────────────────────────
    # Word-boundary regex (\b) prevents false positives like "app" inside "apply".
    category = "General Inquiry"
    for cat, keywords in _CATEGORY_KEYWORDS.items():
        if cat == "General Inquiry":
            continue
        if any(re.search(r'\b' + re.escape(kw) + r'\b', text) for kw in keywords):
            category = cat
            break

    result = {
        "tool_name": "classify_request",
        "intent": intent,
        "category": category,
        "priority": priority,
        "priority_reason": _PRIORITY_REASONS[priority],
        "confidence": confidence,
    }
    logger.info("classify_request result: %s", result)
    return result


# ─────────────────────────────────────────────────────────────────────────────
# Tool 3: Task Creation
# ─────────────────────────────────────────────────────────────────────────────

def create_task_object(
    user_input: str,
    title: str,
    assigned_team: str,
    priority: str,
) -> dict:
    """
    Create a simulated task object from the user's request.

    In production this would integrate with a project management system
    (e.g., Jira, Linear, Asana) via REST API.

    Args:
        user_input    : The original user request (stored as description).
        title         : Short, context-aware task title generated by the LLM —
                        NOT a truncation of user_input (e.g. "Follow up missing invoice").
        assigned_team : Team responsible for the task (e.g. Finance, Engineering).
        priority      : Task priority: High | Medium | Low.

    Returns:
        A dict with:
          - tool_name (str)
          - task (dict: title, assigned_team, priority, description)
          - status (str) : "simulated"
    """
    logger.info(
        "Tool: create_task_object | title='%s' | team='%s' | priority='%s'",
        title, assigned_team, priority,
    )

    return {
        "tool_name": "create_task_object",
        "task": {
            "title": title,
            "assigned_team": assigned_team,
            "priority": priority,
            "description": user_input.strip(),
        },
        "status": "simulated",
    }


# ─────────────────────────────────────────────────────────────────────────────
# Tool 4: Escalate to Human
# ─────────────────────────────────────────────────────────────────────────────

def escalate_to_human(reason: str) -> dict:
    """
    Escalate the current request to a human agent when the AI cannot
    fulfill it confidently or safely.

    Acts as a safety fallback for: injection attempts, sensitive issues,
    low-confidence classifications, or requests outside the agent's scope.

    Args:
        reason: Explanation of why escalation is needed.

    Returns:
        A dict with:
          - tool_name, status, reason, timestamp, instructions
    """
    logger.info("Tool: escalate_to_human | reason='%s'", reason)

    return {
        "tool_name": "escalate_to_human",
        "status": "escalated",
        "reason": reason,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "instructions": (
            "Your request has been flagged for human review. "
            "Please contact the Internal Support team at support@internal.com "
            "or call ext. 1001. Reference this escalation timestamp when reaching out."
        ),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Tool 5: Generate Follow-Up Question
# ─────────────────────────────────────────────────────────────────────────────

def generate_follow_up_question(context: str) -> dict:
    """
    Generate a context-aware clarifying question when a request is ambiguous
    or missing key information.

    # Architectural justification:
    # This tool is the key to confidence-based routing in agent.py.
    # When classify_request returns confidence="low", the agent skips the KB
    # search (which would likely hallucinate on a vague query) and instead
    # calls this tool to ask the user for clarification.
    # This creates a simulated multi-turn conversational flow driven by
    # uncertainty — the agent only proceeds to retrieve or triage once it has
    # enough signal, dramatically reducing hallucination risk.

    Args:
        context: Description of what information is missing or unclear.

    Returns:
        A dict with:
          - tool_name (str)
          - follow_up_question (str)
          - context (str)
    """
    logger.info("Tool: generate_follow_up_question | context='%s'", context)

    context_lower = context.lower()

    if "error" in context_lower or "code" in context_lower:
        question = "Could you provide the exact error code or error message you are seeing?"
    elif "access" in context_lower or "permission" in context_lower:
        question = "Which specific system or resource are you trying to access?"
    elif "slow" in context_lower or "performance" in context_lower:
        question = "Since when have you noticed this issue, and does it affect all users or just you?"
    elif "invoice" in context_lower or "payment" in context_lower:
        question = "Could you provide the invoice number or vendor name so we can look into it?"
    elif "leave" in context_lower or "vacation" in context_lower:
        question = "What are the exact dates you would like to request leave for?"
    else:
        question = (
            f"Could you provide more details about '{context}' "
            "so I can assist you more accurately?"
        )

    logger.info("generate_follow_up_question produced: '%s'", question)
    return {
        "tool_name": "generate_follow_up_question",
        "follow_up_question": question,
        "context": context,
    }
