"""Gmail IMAP (reading/labeling) and SMTP (auto-reply) client."""

from dataclasses import dataclass
import email
from email.header import decode_header
from email.message import EmailMessage, Message
from email.utils import parseaddr
import imaplib
import re
import smtplib

from config import (
    GMAIL_APP_PASSWORD,
    GMAIL_EMAIL,
    IMAP_HOST,
    IMAP_PORT,
    SMTP_HOST,
    SMTP_PORT,
)


@dataclass
class IncomingEmail:
    """Represents a parsed unread email from the inbox."""

    uid: str
    sender: str
    subject: str
    body: str
    message_id: str | None = None
    auto_submitted: bool = False


def _decode_bytes(data: bytes, encoding: str | None) -> str:
    """Decode bytes using the given encoding, falling back to utf-8 on unknown encodings."""
    try:
        return data.decode(encoding or "utf-8", errors="replace")
    except LookupError:
        return data.decode("utf-8", errors="replace")


def decode_mime_words(value: str | None) -> str:
    """Decode RFC 2047 encoded header strings into plain text."""
    if not value:
        return ""
    parts: list[str] = []
    for chunk, encoding in decode_header(value):
        if isinstance(chunk, bytes):
            parts.append(_decode_bytes(chunk, encoding))
        else:
            parts.append(chunk)
    return "".join(parts).strip()


def extract_body(msg: Message) -> str:
    """Extract plain text body from an email message."""
    if msg.is_multipart():
        html_fallback = ""
        for part in msg.walk():
            content_type = part.get_content_type()
            disposition = str(part.get("Content-Disposition") or "")
            if "attachment" in disposition.lower():
                continue
            payload = part.get_payload(decode=True)
            if payload is None:
                continue
            text = _decode_bytes(payload, part.get_content_charset())
            if content_type == "text/plain":
                return text.strip()
            if content_type == "text/html" and not html_fallback:
                html_fallback = re.sub(r"<[^>]+>", " ", text)
        return re.sub(r"\s+", " ", html_fallback).strip()

    payload = msg.get_payload(decode=True)
    if payload is None:
        return ""
    return _decode_bytes(payload, msg.get_content_charset()).strip()


def is_automated(msg: Message, sender: str) -> bool:
    """Return True for bulk, auto-generated or no-reply mail that must not get a reply."""
    if (msg.get("Auto-Submitted") or "no").strip().lower() != "no":
        return True
    if (msg.get("Precedence") or "").strip().lower() in {"bulk", "junk", "list"}:
        return True
    if msg.get("List-Unsubscribe") or msg.get("List-Id"):
        return True
    local_part = sender.split("@", 1)[0].lower()
    return bool(re.search(r"(^|[._-])(no|do[._-]?not)[._-]?reply|^mailer-daemon$", local_part))


class GmailClient:
    """Handles IMAP reading/labeling and SMTP auto-replies for Gmail."""

    def __init__(
        self,
        email_address: str = GMAIL_EMAIL,
        app_password: str = GMAIL_APP_PASSWORD,
    ) -> None:
        self.email_address = email_address
        self.app_password = app_password
        self.last_uid: int | None = None
        if not self.email_address or not self.app_password:
            raise ValueError(
                "GMAIL_EMAIL and GMAIL_APP_PASSWORD must be set in .env or environment."
            )

    def fetch_unread_emails(
        self, limit: int | None = 5, min_uid: int | None = None
    ) -> list[IncomingEmail]:
        """Connect over IMAP SSL and return recent unread emails in INBOX."""
        emails: list[IncomingEmail] = []
        with imaplib.IMAP4_SSL(IMAP_HOST, IMAP_PORT) as imap:
            imap.login(self.email_address, self.app_password)
            imap.select("INBOX")
            status, data = imap.uid("search", None, "UNSEEN")
            if status != "OK" or not data or not data[0]:
                return emails

            all_uids = data[0].split()
            if min_uid is not None:
                uids = [u for u in all_uids if int(u) > min_uid]
            elif limit is not None and limit > 0:
                uids = all_uids[-limit:]
            else:
                uids = all_uids

            self.last_uid = max(int(u) for u in all_uids)

            for uid_bytes in uids:
                uid = uid_bytes.decode("utf-8")
                fetch_status, msg_data = imap.uid("fetch", uid, "(BODY.PEEK[])")
                if fetch_status != "OK" or not msg_data:
                    continue
                raw_bytes = None
                for item in msg_data:
                    if isinstance(item, tuple) and len(item) >= 2:
                        raw_bytes = item[1]
                        break
                if not raw_bytes:
                    continue

                msg = email.message_from_bytes(raw_bytes)
                _, sender_addr = parseaddr(decode_mime_words(msg.get("From")))
                subject = decode_mime_words(msg.get("Subject"))
                body = extract_body(msg)
                message_id = msg.get("Message-ID")

                emails.append(
                    IncomingEmail(
                        uid=uid,
                        sender=sender_addr,
                        subject=subject,
                        body=body,
                        message_id=message_id,
                        auto_submitted=is_automated(msg, sender_addr),
                    )
                )
        return emails

    def apply_label_and_mark_read(
        self, uid: str, label: str, flag_urgent: bool = False
    ) -> None:
        """Apply a Gmail label, optionally star Urgent emails, and mark as read."""
        with imaplib.IMAP4_SSL(IMAP_HOST, IMAP_PORT) as imap:
            imap.login(self.email_address, self.app_password)
            imap.select("INBOX")
            # Ensure the label/folder exists in Gmail, then apply via X-GM-LABELS.
            imap.create(label)
            imap.uid("store", uid, "+X-GM-LABELS", f'("{label}")')
            if flag_urgent:
                imap.uid("store", uid, "+FLAGS", "(\\Flagged)")
            imap.uid("store", uid, "+FLAGS", "(\\Seen)")

    def send_reply(
        self,
        to_address: str,
        original_subject: str,
        reply_body: str,
        in_reply_to: str | None = None,
    ) -> None:
        """Send a template auto-reply via Gmail SMTP SSL."""
        reply = EmailMessage()
        reply["From"] = self.email_address
        reply["To"] = to_address
        subject = original_subject if original_subject.lower().startswith("re:") else f"Re: {original_subject}"
        reply["Subject"] = subject
        reply["Auto-Submitted"] = "auto-replied"
        if in_reply_to:
            reply["In-Reply-To"] = in_reply_to
            reply["References"] = in_reply_to
        reply.set_content(reply_body)

        with smtplib.SMTP_SSL(SMTP_HOST, SMTP_PORT) as smtp:
            smtp.login(self.email_address, self.app_password)
            smtp.send_message(reply)
