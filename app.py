import streamlit as st

# ─────────────────────────────────────────────────────────────────────────────
# Page configuration
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Internal Ops AI Agent",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# Session state initialisation
# Must happen before any widget that reads session state.
# ─────────────────────────────────────────────────────────────────────────────

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "display_text": (
                "Hello! I am your Internal Ops Assistant. "
                "How can I help you today?"
            ),
            "raw_response": None,
        }
    ]

# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.title("Internal Ops Agent")
    st.markdown("---")
    st.markdown("### Capabilities")
    st.markdown(
        """
        **Knowledge Base Search**
        Ask questions about internal policies, procedures, and guidelines.

        **Ticket Triage**
        Report issues — auto-classified by priority and category.

        **Task Creation**
        Request task creation and assignment to the right team.

        **Out-of-Scope Detection**
        Clearly identifies requests it cannot handle.
        """
    )
    st.markdown("---")
    st.markdown("### Available Tools")
    st.code(
        "• search_knowledge_base\n"
        "• classify_request\n"
        "• create_task_object\n"
        "• escalate_to_human\n"
        "• generate_follow_up_question",
        language="text",
    )
    st.markdown("---")
    st.markdown("### Try these examples")
    example_questions = [
        "How do I reset my password?",
        "The production API is returning 500 errors.",
        "Create a task for DevOps to set up the staging environment.",
        "How do I apply for annual leave?",
        "When does the company process invoice payments?",
        "I cannot login to my account.",
    ]
    for q in example_questions:
        if st.button(q, use_container_width=True, key=f"ex_{q[:24]}"):
            st.session_state["example_input"] = q
            st.rerun()

    st.markdown("---")
    st.caption("Powered by Gemini 3.1 Flash Lite + Gemini Embeddings")

# ─────────────────────────────────────────────────────────────────────────────
# Header
# ─────────────────────────────────────────────────────────────────────────────

st.title("Internal Operations AI Assistant")
st.markdown(
    "Ask me anything about internal policies, report an issue, or create a task. "
    "I'll route your request to the right tool automatically."
)
st.markdown("---")

# ─────────────────────────────────────────────────────────────────────────────
# extract conversational display text from agent response
# ─────────────────────────────────────────────────────────────────────────────

def _extract_display_text(response_data: dict) -> str:
    """
    Extract a human-readable reply from the agent's JSON response.

    Priority order:
    1. follow_up_question — agent is asking for clarification
    2. task confirmation  — friendly message for create_task intent
    3. recommended_action — the agent's synthesised answer

    Args:
        response_data: The AgentResponse dict from run_agent().model_dump().

    Returns:
        A plain text string suitable for display in a chat bubble.
    """
    intent = response_data.get("intent", "")
    result = response_data.get("result", {})

    # Priority 1: follow-up question
    follow_up = result.get("generate_follow_up_question", {})
    if follow_up.get("follow_up_question"):
        return follow_up["follow_up_question"]

    # Priority 2: task created
    if intent == "create_task":
        task_result = result.get("create_task_object", {})
        task = task_result.get("task", {})
        if task:
            team = task.get("assigned_team", "the relevant team")
            title = task.get("title", "your task")
            priority = task.get("priority", "Medium")
            return (
                f"Task **\"{title}\"** has been successfully simulated and assigned to "
                f"**{team}** with **{priority}** priority."
            )
        return "Your task has been successfully created and simulated."

    # Priority 3: recommended action from agent
    return response_data.get("recommended_action") or "_No response generated._"


# ─────────────────────────────────────────────────────────────────────────────
# render a single assistant message (bubble + expander)
# ─────────────────────────────────────────────────────────────────────────────

def _render_assistant_message(display_text: str, raw_response: dict | None) -> None:
    """
    Render one assistant turn: conversational text in the bubble, full JSON
    in a collapsible Technical Details expander below it.

    Args:
        display_text : The human-readable reply extracted from the agent response.
        raw_response : The full AgentResponse dict, or None for the greeting.
    """
    # ── Conversational bubble ──
    st.markdown(display_text)

    # ── Metadata badges (only when we have a real agent response) ──
    if raw_response:
        intent = raw_response.get("intent", "unknown")
        confidence = raw_response.get("confidence", "low")
        tools = raw_response.get("tools_used", [])

        intent_icon = {
            "knowledge_question": "🔵",
            "ticket_triage": "🔴",
            "create_task": "🟢",
            "cannot_answer": "⚫",
        }.get(intent, "⚪")

        conf_label = {
            "high": "🟢 High",
            "medium": "🟡 Medium",
            "low": "🔴 Low",
        }.get(confidence, confidence)

        col1, col2, col3 = st.columns(3)
        col1.metric("Intent", f"{intent_icon} {intent.replace('_', ' ').title()}")
        col2.metric("Confidence", conf_label)
        col3.metric("Tools Used", ", ".join(tools) if tools else "None")

        # ── Technical Details expander (for recruiters / debugging) ──
        with st.expander("Technical Details / Tool Outputs", expanded=False):
            st.markdown("**Full Agent Response JSON:**")
            st.json(raw_response)


# ─────────────────────────────────────────────────────────────────────────────
# Render chat history
# ─────────────────────────────────────────────────────────────────────────────

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "user":
            st.write(msg["content"])
        else:
            _render_assistant_message(
                msg["display_text"],
                msg.get("raw_response"),
            )

# ─────────────────────────────────────────────────────────────────────────────
# Chat input + processing
# ─────────────────────────────────────────────────────────────────────────────

# Handle sidebar example button clicks
prefill = st.session_state.pop("example_input", None)
user_input: str | None = (
    st.chat_input("Ask me anything about internal operations...") or prefill
)

if user_input:
    # ── Display and store user message ────────────────────────────────────────
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.write(user_input)

    # ── Run agent and render response ─────────────────────────────────────────
    with st.chat_message("assistant"):
        with st.spinner("Processing request..."):
            try:
                from agent import run_agent 

                agent_response = run_agent(user_input)
                response_data = agent_response.model_dump()

                display_text = _extract_display_text(response_data)
                _render_assistant_message(display_text, response_data)

                # Persist the assistant turn in chat history
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "display_text": display_text,
                        "raw_response": response_data,
                    }
                )

            except Exception as exc:
                error_text = (
                    f"An error occurred while processing your request: `{exc}`\n\n"
                    "Please make sure `GEMINI_API_KEY` is set in your `.env` file "
                    "and all dependencies are installed with "
                    "`pip install -r requirements.txt`."
                )
                st.error(error_text)
                # Store the error so it persists in chat history
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "display_text": error_text,
                        "raw_response": None,
                    }
                )
