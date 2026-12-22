"""Main automation runner for Smart Email Auto-Reply and Sorter."""

import argparse
import logging
from pathlib import Path
import time

from config import (
    BASE_DIR,
    DATA_PATH,
    DRY_RUN,
    GMAIL_EMAIL,
    MODEL_PATH,
    POLL_INTERVAL_SECONDS,
    REPLY_TEMPLATES,
)
from src.classifier import load_model, predict_category, train_and_save
from src.email_client import GmailClient, IncomingEmail

SAMPLE_INBOX = [
    IncomingEmail(
        uid="demo-1",
        sender="customer1@example.com",
        subject="Store hours",
        body="Hi, what time do you open on Saturday?",
    ),
    IncomingEmail(
        uid="demo-2",
        sender="customer2@example.com",
        subject="Damaged package",
        body="My order arrived damaged and the box was crushed, I want a refund.",
    ),
    IncomingEmail(
        uid="demo-3",
        sender="customer3@example.com",
        subject="URGENT payment issue",
        body="Payment failed during checkout and my card was charged twice, need help now!",
    ),
]


def setup_logging() -> logging.Logger:
    """Configure console and file logging for the automation loop."""
    log_dir: Path = BASE_DIR / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("smart_email_sorter")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(fmt)
        file_handler = logging.FileHandler(log_dir / "automation.log", encoding="utf-8")
        file_handler.setFormatter(fmt)
        logger.addHandler(stream_handler)
        logger.addHandler(file_handler)
    return logger


def ensure_model():
    """Load trained model, or train it automatically if missing."""
    if not MODEL_PATH.exists():
        return train_and_save(DATA_PATH, MODEL_PATH)
    return load_model(MODEL_PATH)


def process_email(
    model,
    item: IncomingEmail,
    client: GmailClient | None,
    dry_run: bool,
    logger: logging.Logger,
) -> str:
    """Classify one email and apply label + template auto-reply (or flag if Urgent)."""
    if item.auto_submitted or (
        GMAIL_EMAIL and item.sender.lower() == GMAIL_EMAIL.lower()
    ):
        logger.info("Skipping automated/self email from %s (uid=%s)", item.sender, item.uid)
        return "Skipped"

    category, confidence = predict_category(model, item.subject, item.body)
    template = REPLY_TEMPLATES.get(category)
    is_urgent = category == "Urgent"

    if dry_run or client is None:
        action = (
            "Flag Urgent (no auto-reply)"
            if is_urgent
            else f"Send '{category}' template reply"
        )
        logger.info(
            "[DRY-RUN] From=%s | Subject=%r | Predicted=%s (%.1f%%) | Action=%s + Label=%s",
            item.sender,
            item.subject,
            category,
            confidence * 100,
            action,
            category,
        )
        return category

    if template:
        client.send_reply(
            to_address=item.sender,
            original_subject=item.subject,
            reply_body=template,
            in_reply_to=item.message_id,
        )
    client.apply_label_and_mark_read(
        uid=item.uid,
        label=category,
        flag_urgent=is_urgent,
    )
    logger.info(
        "Processed From=%s | Subject=%r | Predicted=%s (%.1f%%) | Labeled=%s | Replied=%s",
        item.sender,
        item.subject,
        category,
        confidence * 100,
        category,
        bool(template),
    )
    return category


def run_cycle(
    model,
    dry_run: bool,
    logger: logging.Logger,
    client: GmailClient | None = None,
) -> int:
    """Run one check-classify-act cycle. Returns number of emails processed."""
    if dry_run:
        logger.info("Running in DRY-RUN demo mode with %d sample emails.", len(SAMPLE_INBOX))
        for item in SAMPLE_INBOX:
            process_email(model, item, client=None, dry_run=True, logger=logger)
        return len(SAMPLE_INBOX)

    if client is None:
        client = GmailClient()
    unread = client.fetch_unread_emails(limit=5, min_uid=client.last_uid)
    if not unread:
        logger.info("No unread emails found.")
        return 0

    logger.info("Found %d unread email(s).", len(unread))
    for item in unread:
        process_email(model, item, client=client, dry_run=False, logger=logger)
    return len(unread)


def main() -> None:
    parser = argparse.ArgumentParser(description="Smart Email Auto-Reply and Sorter")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=DRY_RUN,
        help="Run using sample emails without connecting to Gmail.",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Force live Gmail IMAP/SMTP mode (overrides DRY_RUN).",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Run a single polling cycle and exit.",
    )
    args = parser.parse_args()

    dry_run = False if args.live else args.dry_run
    logger = setup_logging()
    model = ensure_model()
    client = None if dry_run else GmailClient()

    if args.once:
        run_cycle(model, dry_run=dry_run, logger=logger, client=client)
        return

    logger.info(
        "Starting Smart Email Auto-Reply and Sorter (interval=%ds, dry_run=%s).",
        POLL_INTERVAL_SECONDS,
        dry_run,
    )
    try:
        while True:
            try:
                run_cycle(model, dry_run=dry_run, logger=logger, client=client)
            except Exception as exc:
                logger.exception("Error during polling cycle: %s", exc)
            time.sleep(POLL_INTERVAL_SECONDS)
    except KeyboardInterrupt:
        logger.info("Automation stopped by user.")


if __name__ == "__main__":
    main()
