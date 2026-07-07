"""
test_tools.py
-------------
Unit tests for tools.py using pytest.

Uses a temporary in-memory CSV (via tmp_path fixture) for
search_knowledge_base so tests are isolated from the real
data/knowledge_base.csv file.
"""

import os
import pytest
import pandas as pd

from tools import (
    search_knowledge_base,
    classify_request,
    create_task_object,
    escalate_to_human,
    generate_follow_up_question,
)


# ─────────────────────────────────────────────────────────────────────────────
# Fixture: dummy knowledge base CSV
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def dummy_kb(tmp_path) -> str:
    """
    Create a temporary knowledge_base.csv with 3 mock documents.
    Returns the path to the file so tests can pass it to search_knowledge_base.
    """
    data = {
        "doc_id": ["KB001", "KB002", "KB003"],
        "title": [
            "Password Reset Procedure",
            "Invoice Payment Schedule",
            "VPN Access Request",
        ],
        "content": [
            "To reset your password visit the IT portal and click forgot password.",
            "Invoices submitted before the 15th are paid in the same month.",
            "Submit a VPN access request via the IT Helpdesk portal.",
        ],
        "category": ["IT Support", "Finance", "IT Support"],
    }
    kb_file = tmp_path / "knowledge_base.csv"
    pd.DataFrame(data).to_csv(kb_file, index=False)
    return str(kb_file)


# ─────────────────────────────────────────────────────────────────────────────
# Tests: search_knowledge_base
# ─────────────────────────────────────────────────────────────────────────────

class TestSearchKnowledgeBase:
    """Tests for the search_knowledge_base tool."""

    def test_returns_dict_with_results_key(self, dummy_kb):
        """Result must always be a dict containing a 'results' key."""
        result = search_knowledge_base("password reset", kb_path=dummy_kb)
        assert isinstance(result, dict)
        assert "results" in result

    def test_relevant_query_returns_at_least_one_result(self, dummy_kb):
        """A query that clearly matches a document should return results."""
        result = search_knowledge_base("password reset", kb_path=dummy_kb)
        assert len(result["results"]) >= 1

    def test_result_items_have_required_fields(self, dummy_kb):
        """Each result item must contain doc_id, title, content, and score."""
        result = search_knowledge_base("invoice payment", kb_path=dummy_kb)
        for item in result["results"]:
            assert "doc_id" in item
            assert "title" in item
            assert "content" in item
            assert "score" in item

    def test_score_is_float_between_0_and_1(self, dummy_kb):
        """Cosine similarity scores must be in [0, 1]."""
        result = search_knowledge_base("vpn access", kb_path=dummy_kb)
        for item in result["results"]:
            assert 0.0 <= item["score"] <= 1.0

    def test_irrelevant_query_returns_empty_results(self, dummy_kb):
        """A completely unrelated query should return no results."""
        result = search_knowledge_base("xyzzy quantum flux capacitor", kb_path=dummy_kb)
        assert result["results"] == []

    def test_missing_file_returns_error_key(self):
        """A non-existent CSV path should return an error key, not raise an exception."""
        result = search_knowledge_base("test", kb_path="nonexistent/path.csv")
        assert "error" in result
        assert result["results"] == []


# ─────────────────────────────────────────────────────────────────────────────
# Tests: classify_request
# ─────────────────────────────────────────────────────────────────────────────

class TestClassifyRequest:
    """Tests for the classify_request tool."""

    def test_returns_dict_with_required_keys(self):
        """Result must contain intent, category, priority, and confidence."""
        result = classify_request("How do I reset my password?")
        for key in ("intent", "category", "priority", "confidence"):
            assert key in result

    def test_knowledge_question_intent(self):
        """Queries with 'how' keywords should map to knowledge_question."""
        result = classify_request("How do I apply for annual leave?")
        assert result["intent"] == "knowledge_question"

    def test_ticket_triage_intent(self):
        """Error/outage keywords should map to ticket_triage."""
        result = classify_request("The production server is down and critical.")
        assert result["intent"] == "ticket_triage"

    def test_create_task_intent(self):
        """Explicit task creation phrasing should map to create_task."""
        result = classify_request("Please create a task for the DevOps team.")
        assert result["intent"] == "create_task"

    def test_cannot_answer_intent(self):
        """Completely unrelated input should map to cannot_answer."""
        result = classify_request("xyzzy")
        assert result["intent"] == "cannot_answer"

    def test_high_priority_for_critical(self):
        """Input containing 'critical' should return High priority."""
        result = classify_request("This is a critical outage.")
        assert result["priority"] == "High"

    def test_it_support_category_for_password(self):
        """Input mentioning 'password' should map to Account Access category."""
        result = classify_request("I forgot my password.")
        assert result["category"] == "Account Access"

    def test_finance_category_for_invoice(self):
        """Input mentioning 'invoice' should map to Finance & Billing category."""
        result = classify_request("When is the invoice payment deadline?")
        assert result["category"] == "Finance & Billing"

    def test_confidence_values_are_valid(self):
        """Confidence must be one of the three allowed values."""
        result = classify_request("I have a problem with my laptop.")
        assert result["confidence"] in ("high", "medium", "low")


# ─────────────────────────────────────────────────────────────────────────────
# Tests: create_task_object
# ─────────────────────────────────────────────────────────────────────────────

class TestCreateTaskObject:
    """Tests for the create_task_object tool."""

    def test_returns_dict_with_required_keys(self):
        """Result must contain tool_name, task, and status keys."""
        result = create_task_object(
            user_input="Set up a staging environment for the new service.",
            title="Set up staging environment",
            assigned_team="DevOps",
            priority="Medium",
        )
        assert "tool_name" in result
        assert "task" in result
        assert "status" in result

    def test_status_is_simulated(self):
        """Status must always be 'simulated'."""
        result = create_task_object(
            user_input="Deploy the new API version.",
            title="Deploy new API version",
            assigned_team="Engineering",
            priority="High",
        )
        assert result["status"] == "simulated"

    def test_task_contains_required_fields(self):
        """The nested task dict must have title, assigned_team, priority, description."""
        result = create_task_object(
            user_input="Update the onboarding checklist.",
            title="Update onboarding checklist",
            assigned_team="HR",
            priority="Low",
        )
        task = result["task"]
        assert "title" in task
        assert "assigned_team" in task
        assert "priority" in task
        assert "description" in task

    def test_assigned_team_is_preserved(self):
        """assigned_team passed in must match what's stored in the task."""
        result = create_task_object(
            user_input="Fix the payment gateway bug.",
            title="Fix payment gateway bug",
            assigned_team="Finance",
            priority="High",
        )
        assert result["task"]["assigned_team"] == "Finance"

    def test_priority_is_preserved(self):
        """Priority passed in must match what's stored in the task."""
        result = create_task_object(
            user_input="Audit the data export logs.",
            title="Audit data export logs",
            assigned_team="Data Governance",
            priority="Low",
        )
        assert result["task"]["priority"] == "Low"

    def test_title_is_used_as_provided(self):
        """Title passed in must be stored exactly as provided in the task."""
        result = create_task_object(
            user_input="Create a follow-up task for the finance team because the customer has not received the invoice.",
            title="Follow up missing invoice",
            assigned_team="Finance",
            priority="Medium",
        )
        assert result["task"]["title"] == "Follow up missing invoice"


# ─────────────────────────────────────────────────────────────────────────────
# Tests: escalate_to_human
# ─────────────────────────────────────────────────────────────────────────────

class TestEscalateToHuman:
    """Tests for the escalate_to_human tool."""

    def test_returns_dict_with_required_keys(self):
        """Result must contain tool_name, status, reason, timestamp, instructions."""
        result = escalate_to_human("User request is outside agent scope.")
        for key in ("tool_name", "status", "reason", "timestamp", "instructions"):
            assert key in result

    def test_status_is_escalated(self):
        """Status must always be 'escalated'."""
        result = escalate_to_human("Cannot determine intent.")
        assert result["status"] == "escalated"

    def test_reason_is_preserved(self):
        """The reason passed in must be stored in the result."""
        reason = "Sensitive HR matter requiring human review."
        result = escalate_to_human(reason)
        assert result["reason"] == reason

    def test_timestamp_is_string(self):
        """Timestamp must be a non-empty string (ISO 8601 format)."""
        result = escalate_to_human("Test escalation.")
        assert isinstance(result["timestamp"], str)
        assert len(result["timestamp"]) > 0


# ─────────────────────────────────────────────────────────────────────────────
# Tests: generate_follow_up_question
# ─────────────────────────────────────────────────────────────────────────────

class TestGenerateFollowUpQuestion:
    """Tests for the generate_follow_up_question tool."""

    def test_returns_dict_with_required_keys(self):
        """Result must contain tool_name, follow_up_question, and context."""
        result = generate_follow_up_question("error in application")
        for key in ("tool_name", "follow_up_question", "context"):
            assert key in result

    def test_follow_up_question_is_non_empty_string(self):
        """The generated question must be a non-empty string."""
        result = generate_follow_up_question("access permission issue")
        assert isinstance(result["follow_up_question"], str)
        assert len(result["follow_up_question"]) > 0

    def test_context_is_preserved(self):
        """The context passed in must be stored in the result."""
        context = "slow database performance"
        result = generate_follow_up_question(context)
        assert result["context"] == context

    def test_error_context_asks_for_error_code(self):
        """'error' in context should produce a question about error codes."""
        result = generate_follow_up_question("getting an error code")
        assert "error" in result["follow_up_question"].lower()

    def test_leave_context_asks_for_dates(self):
        """'leave' in context should produce a question about dates."""
        result = generate_follow_up_question("requesting leave")
        assert "date" in result["follow_up_question"].lower()

    def test_generic_context_returns_fallback_question(self):
        """An unrecognized context should still return a valid question."""
        result = generate_follow_up_question("something completely unrelated xyz")
        assert "?" in result["follow_up_question"]
