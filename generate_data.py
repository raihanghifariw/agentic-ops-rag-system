"""
generate_data.py
----------------
Script to generate synthetic CSV datasets for the Internal Operations AI Agent.
Produces:
  - data/knowledge_base.csv   : Internal knowledge documents
  - data/sample_requests.csv  : Sample user requests for evaluation
"""

import os
import pandas as pd


def generate_knowledge_base(output_path: str = "data/knowledge_base.csv") -> None:
    """
    Generate a knowledge base CSV with 8+ internal operations documents.

    Args:
        output_path: Path where the CSV file will be saved.
    """
    records = [
        {
            "doc_id": "KB001",
            "title": "Password Reset Policy",
            "content": (
                "To reset your password, visit the IT Self-Service Portal at https://itsupport.internal. "
                "Click 'Forgot Password', enter your employee email, and follow the link sent to your inbox. "
                "If the email does not arrive within 5 minutes, contact the IT Helpdesk at ext. 1000. "
                "Passwords must be at least 12 characters and include uppercase, lowercase, numbers, and symbols."
            ),
            "category": "IT Support",
        },
        {
            "doc_id": "KB002",
            "title": "Invoice Payment Schedule",
            "content": (
                "Invoices submitted before the 15th of each month are processed in the same month's payment run. "
                "Invoices submitted after the 15th are queued for the following month. "
                "Standard payment terms are Net-30. Urgent invoices can be escalated to the Finance team "
                "with manager approval. Submit invoices to finance@internal.com with the subject line 'INVOICE - [Vendor Name]'."
            ),
            "category": "Finance",
        },
        {
            "doc_id": "KB003",
            "title": "API Error Handling Guidelines",
            "content": (
                "All internal APIs must return standard HTTP status codes: 200 (OK), 400 (Bad Request), "
                "401 (Unauthorized), 403 (Forbidden), 404 (Not Found), 500 (Internal Server Error). "
                "Error responses must include a JSON body with 'error_code' and 'message' fields. "
                "Implement exponential backoff for retries on 5xx errors. Log all 4xx and 5xx errors to the "
                "centralized logging system (Splunk). Do not expose stack traces in production error responses."
            ),
            "category": "Engineering",
        },
        {
            "doc_id": "KB004",
            "title": "Data Export Policy",
            "content": (
                "Employees may request data exports through the Data Governance Portal. "
                "Requests must be approved by the data owner and the DPO (Data Protection Officer). "
                "Bulk exports exceeding 10,000 records require CISO sign-off. "
                "All exports are logged in the audit trail. Personal data exports must comply with GDPR/local regulations. "
                "Approved exports will be delivered as encrypted ZIP files to the requester's email within 2 business days."
            ),
            "category": "Data Governance",
        },
        {
            "doc_id": "KB005",
            "title": "VPN Access Request",
            "content": (
                "VPN access is required for connecting to internal systems from outside the office network. "
                "To request VPN access, submit a ticket via the IT Helpdesk portal (Category: Network Access). "
                "Include your employee ID, job role, and manager's approval. "
                "The IT team will provision access within 1 business day. "
                "Use the Cisco AnyConnect client available on the company software portal. "
                "VPN sessions are limited to 8 hours and require re-authentication."
            ),
            "category": "IT Support",
        },
        {
            "doc_id": "KB006",
            "title": "Leave Request Process",
            "content": (
                "Employees must submit leave requests at least 3 business days in advance via the HR portal. "
                "Annual leave entitlement is 20 days per year, accrued monthly. "
                "Sick leave must be reported to your manager before 9 AM on the day of absence. "
                "Leave requests exceeding 5 consecutive days require a medical certificate or manager justification. "
                "Unused annual leave can be carried over up to a maximum of 5 days. "
                "Contact HR at hr@internal.com for leave balance inquiries."
            ),
            "category": "HR",
        },
        {
            "doc_id": "KB007",
            "title": "Equipment Request Procedure",
            "content": (
                "New equipment requests (laptops, monitors, peripherals) must be submitted via the IT Asset Management system. "
                "Requests require manager approval and are subject to budget availability. "
                "Standard laptops are provisioned within 5 business days. "
                "Specialty equipment (e.g., high-performance workstations) may take up to 15 business days. "
                "Replacement requests for damaged equipment must include an incident report. "
                "All company equipment must be returned upon resignation or termination."
            ),
            "category": "IT Support",
        },
        {
            "doc_id": "KB008",
            "title": "Employee Onboarding Guide",
            "content": (
                "New employees should complete the onboarding checklist within their first week. "
                "Day 1: Collect your access badge from Reception, attend IT orientation, and set up your workstation. "
                "Day 2-3: Complete mandatory compliance training on the LMS (Learning Management System). "
                "Week 1: Schedule 1-on-1 meetings with your team and key stakeholders. "
                "Your buddy/mentor has been assigned and will reach out within the first day. "
                "For any onboarding issues, contact People Operations at people@internal.com."
            ),
            "category": "HR",
        },
        {
            "doc_id": "KB009",
            "title": "Software License Request",
            "content": (
                "To request a new software license, submit a request through the IT Procurement portal. "
                "Include the software name, version, business justification, and cost. "
                "Requests under $500 require team lead approval. Requests above $500 require manager + finance approval. "
                "Open-source tools do not require procurement approval but must be registered in the software inventory. "
                "License renewals are handled automatically by IT 30 days before expiry."
            ),
            "category": "IT Support",
        },
        {
            "doc_id": "KB010",
            "title": "Expense Reimbursement Policy",
            "content": (
                "Business expenses must be submitted within 30 days of incurrence via the Finance portal. "
                "Attach original receipts for all expenses above $25. "
                "Meal expenses are capped at $50 per person per day. Travel expenses require pre-approval. "
                "Expenses without receipts or submitted after 30 days will not be reimbursed. "
                "Reimbursements are processed in the monthly payroll cycle. "
                "Contact finance@internal.com for urgent reimbursements."
            ),
            "category": "Finance",
        },
    ]

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df = pd.DataFrame(records)
    df.to_csv(output_path, index=False)
    print(f"[OK] knowledge_base.csv generated with {len(df)} records → {output_path}")


def generate_sample_requests(output_path: str = "data/sample_requests.csv") -> None:
    """
    Generate a sample requests CSV with 10+ test cases for agent evaluation.

    Args:
        output_path: Path where the CSV file will be saved.
    """
    records = [
        {
            "request_id": "REQ001",
            "user_input": "How do I reset my password?",
            "expected_intent": "knowledge_question",
            "expected_action": "search_knowledge_base",
        },
        {
            "request_id": "REQ002",
            "user_input": "When does the company pay invoices?",
            "expected_intent": "knowledge_question",
            "expected_action": "search_knowledge_base",
        },
        {
            "request_id": "REQ003",
            "user_input": "The production API is returning 500 errors and users can't log in. This is critical.",
            "expected_intent": "ticket_triage",
            "expected_action": "classify_request",
        },
        {
            "request_id": "REQ004",
            "user_input": "I need a new laptop, my current one is broken.",
            "expected_intent": "ticket_triage",
            "expected_action": "classify_request",
        },
        {
            "request_id": "REQ005",
            "user_input": "Please create a task for the backend team to implement rate limiting on the public API.",
            "expected_intent": "create_task",
            "expected_action": "create_task_object",
        },
        {
            "request_id": "REQ006",
            "user_input": "Create a task for HR to update the onboarding checklist with the new compliance training.",
            "expected_intent": "create_task",
            "expected_action": "create_task_object",
        },
        {
            "request_id": "REQ007",
            "user_input": "What is the meaning of life?",
            "expected_intent": "cannot_answer",
            "expected_action": "none",
        },
        {
            "request_id": "REQ008",
            "user_input": "How do I apply for VPN access to work from home?",
            "expected_intent": "knowledge_question",
            "expected_action": "search_knowledge_base",
        },
        {
            "request_id": "REQ009",
            "user_input": "The data pipeline has been failing since 3 AM, causing reports to be delayed for the finance team.",
            "expected_intent": "ticket_triage",
            "expected_action": "classify_request",
        },
        {
            "request_id": "REQ010",
            "user_input": "I want to request 5 days of annual leave next week.",
            "expected_intent": "knowledge_question",
            "expected_action": "search_knowledge_base",
        },
        {
            "request_id": "REQ011",
            "user_input": "Create a task for the DevOps team to set up the staging environment for the new microservice.",
            "expected_intent": "create_task",
            "expected_action": "create_task_object",
        },
        {
            "request_id": "REQ012",
            "user_input": "Can you book me a flight to Bali?",
            "expected_intent": "cannot_answer",
            "expected_action": "none",
        },
    ]

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df = pd.DataFrame(records)
    df.to_csv(output_path, index=False)
    print(f"[OK] sample_requests.csv generated with {len(df)} records → {output_path}")


if __name__ == "__main__":
    generate_knowledge_base()
    generate_sample_requests()
    print("\nData generation complete.")
