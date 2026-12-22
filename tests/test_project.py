"""Unit and integration tests for Smart Email Auto-Reply and Sorter."""

from email.message import EmailMessage
import logging
from unittest.mock import MagicMock

import pytest

from config import DATA_PATH
from main import process_email
from src.classifier import build_pipeline, clean_text, load_dataset, predict_category, train_and_save
from src.email_client import IncomingEmail, decode_mime_words, extract_body, is_automated


def test_clean_text_normalizes_urls_emails_and_symbols():
    raw = "URGENT!! Check https://example.com or email help@test.com NOW!!!"
    cleaned = clean_text(raw)
    assert cleaned == "urgent check or email now"


def test_dataset_is_balanced_and_valid():
    texts, labels = load_dataset(DATA_PATH)
    assert len(texts) >= 90
    assert set(labels) == {"Query", "Complaint", "Urgent"}


def test_classifier_predicts_core_examples(tmp_path):
    model_file = tmp_path / "model.joblib"
    model = train_and_save(DATA_PATH, model_file)
    assert model_file.exists()

    q_label, _ = predict_category(model, "Hours", "What time do you open?")
    c_label, _ = predict_category(model, "Damaged", "My order arrived damaged, I want a refund.")
    u_label, _ = predict_category(model, "Urgent", "Payment failed, need help now!")

    assert q_label == "Query"
    assert c_label == "Complaint"
    assert u_label == "Urgent"


def test_process_email_actions_with_mock_client(tmp_path):
    model = build_pipeline()
    texts, labels = load_dataset(DATA_PATH)
    model.fit(texts, labels)
    logger = logging.getLogger("test_logger")

    mock_client = MagicMock()

    # Query -> sends reply + applies Query label (not flagged)
    query_email = IncomingEmail(
        uid="1",
        sender="user@example.com",
        subject="Opening hours",
        body="What time do you open?",
    )
    result_q = process_email(model, query_email, client=mock_client, dry_run=False, logger=logger)
    assert result_q == "Query"
    mock_client.send_reply.assert_called_once()
    mock_client.apply_label_and_mark_read.assert_called_with(
        uid="1", label="Query", flag_urgent=False
    )

    mock_client.reset_mock()

    # Urgent -> NO auto-reply + applies Urgent label + flagged
    urgent_email = IncomingEmail(
        uid="2",
        sender="vip@example.com",
        subject="URGENT payment failed",
        body="Payment failed during checkout, need help now!",
    )
    result_u = process_email(model, urgent_email, client=mock_client, dry_run=False, logger=logger)
    assert result_u == "Urgent"
    mock_client.send_reply.assert_not_called()
    mock_client.apply_label_and_mark_read.assert_called_with(
        uid="2", label="Urgent", flag_urgent=True
    )


def test_unknown_encoding_falls_back_gracefully():
    assert decode_mime_words("=?unknown-8bit?Q?Hello_World?=") == "Hello World"

    msg = EmailMessage()
    msg.set_payload(b"Test body content")
    msg.add_header("Content-Type", "text/plain", charset="unknown-8bit")
    assert extract_body(msg) == "Test body content"



@pytest.mark.parametrize(
    ("headers", "sender"),
    [
        ({"Auto-Submitted": "auto-replied"}, "person@example.com"),
        ({"List-Unsubscribe": "<https://example.com/u>"}, "news@example.com"),
        ({"Precedence": "bulk"}, "news@example.com"),
        ({}, "no-reply@example.com"),
        ({}, "account_noreply@example.com"),
        ({}, "donotreply@example.com"),
    ],
)
def test_automated_mail_is_detected(headers, sender):
    msg = EmailMessage()
    for name, value in headers.items():
        msg[name] = value
    assert is_automated(msg, sender)


def test_mail_from_a_person_is_not_automated():
    assert not is_automated(EmailMessage(), "nora.reply@example.com")


def test_automated_mail_is_never_answered():
    client = MagicMock()
    item = IncomingEmail(uid="3", sender="no-reply@example.com", subject="Hi", body="", auto_submitted=True)
    result = process_email(None, item, client=client, dry_run=False, logger=logging.getLogger("test"))
    assert result == "Skipped"
    client.send_reply.assert_not_called()
    client.apply_label_and_mark_read.assert_not_called()
