"""Configuration for the Smart Email Auto-Reply and Sorter."""

import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

DATA_PATH = BASE_DIR / "data" / "emails_dataset.csv"
MODEL_PATH = BASE_DIR / "models" / "email_classifier.joblib"

IMAP_HOST = "imap.gmail.com"
IMAP_PORT = 993
SMTP_HOST = "smtp.gmail.com"
SMTP_PORT = 465

GMAIL_EMAIL = os.getenv("GMAIL_EMAIL", "")
GMAIL_APP_PASSWORD = os.getenv("GMAIL_APP_PASSWORD", "")
POLL_INTERVAL_SECONDS = int(os.getenv("POLL_INTERVAL_SECONDS", "60"))
DRY_RUN = os.getenv("DRY_RUN", "true").strip().lower() in ("1", "true", "yes")

CATEGORIES = ("Query", "Complaint", "Urgent")

# Template replies per category. None means no auto-reply should be sent.
REPLY_TEMPLATES = {
    "Query": (
        "Hello,\n\n"
        "Thank you for reaching out to us! We have received your inquiry and our "
        "support team will get back to you shortly with the details you requested.\n\n"
        "Best regards,\n"
        "Customer Support Team"
    ),
    "Complaint": (
        "Hello,\n\n"
        "We sincerely apologize for the inconvenience you have experienced. "
        "Your complaint has been logged as a priority, and a support representative "
        "will review and respond to your issue within 24 hours.\n\n"
        "Thank you for your patience,\n"
        "Customer Support Team"
    ),
    "Urgent": None,
}
