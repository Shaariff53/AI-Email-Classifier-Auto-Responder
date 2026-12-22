# Smart Email Sorter

A Python tool that reads unread Gmail messages, classifies each as a **query**, **complaint** or **urgent** with a locally trained model, then labels it and sends a suitable template reply. Urgent mail is starred and left for a person.

## The problem

A support inbox mixes routine questions, complaints and time-critical issues. Sorting by hand is slow, and urgent messages can be buried. This project automates the first pass with a small, explainable model that runs locally, with no paid AI service.

| Category | Example | Action |
|---|---|---|
| Query | "What time do you open?" | Reply with an acknowledgement, label, mark read |
| Complaint | "My order arrived damaged, I want a refund." | Reply with an apology, label, mark read |
| Urgent | "Payment failed, need help now!" | No reply. Label, star and mark read |

## Features

- TF-IDF and Multinomial Naive Bayes text classifier with a confidence score
- Gmail integration over encrypted IMAP and SMTP, using an app password
- Loop protection: skips its own mail, automatic replies, mailing lists and no-reply senders
- Dry-run mode that shows every decision on sample emails without a Gmail account
- Continuous polling with logging and recovery from network errors

## Architecture

```mermaid
flowchart LR
    A[Gmail inbox] -->|IMAP| B[Parse headers and body]
    B --> C{Automated mail?}
    C -->|Yes| D[Skip]
    C -->|No| E[Clean text and TF-IDF]
    E --> F[Naive Bayes]
    F -->|Query or Complaint| G[Template reply via SMTP]
    F -->|Urgent| H[Star for a person]
    G --> I[Apply Gmail label]
    H --> I
```

## Quick start

Requires Python 3.10 or later.

```bash
git clone https://github.com/Shaariff53/AI-Email-Classifier-Auto-Responder.git
cd AI-Email-Classifier-Auto-Responder
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python train.py                  # train and save the model
python evaluate.py               # print held-out metrics
python main.py --dry-run --once  # process sample emails, no account needed
```

Example decision from the dry run:

```text
From=customer2@example.com | Subject='Damaged package' | Predicted=Complaint | Action=Send 'Complaint' template reply + Label=Complaint
```

## Use with Gmail

> Live mode sends real replies from your account. Try it on a test inbox first.

1. Turn on 2-Step Verification and create a [Google app password](https://myaccount.google.com/apppasswords).
2. Copy the example configuration with `cp .env.example .env` and fill it in.
3. Run `python main.py --live --once` for one cycle, or `python main.py --live` to keep polling.

| Variable | Purpose | Default |
|---|---|---|
| `GMAIL_EMAIL` | Account to process | none |
| `GMAIL_APP_PASSWORD` | App password, not your normal password | none |
| `POLL_INTERVAL_SECONDS` | Delay between cycles | `60` |
| `DRY_RUN` | Use sample emails instead of Gmail | `true` |

`.env` is ignored by Git. Reply templates are in `config.py`.

### Use the classifier directly

```python
from src.classifier import load_model, predict_category

model = load_model()
label, confidence = predict_category(model, "Damaged package", "I want a refund.")
```

## Results

The dataset has 150 hand-written emails, 50 per class. On a stratified 25% test split (38 emails):

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| Query | 1.00 | 1.00 | 1.00 |
| Complaint | 1.00 | 0.83 | 0.91 |
| Urgent | 0.87 | 1.00 | 0.93 |
| **Accuracy** | | | **94.7%** |

Five-fold cross-validation over the full dataset gave a mean accuracy of 90.7% (± 5.3%), which is the more reliable estimate for so little data. Both test errors were complaints classified as urgent, so they would reach a person.

## Tests

```bash
pytest
```

The tests cover text cleaning, the dataset, core predictions, reply and label actions with a mocked Gmail client, header decoding and automated-mail detection.

## Project structure

```text
├── main.py                 # Polling loop and command-line options
├── train.py, evaluate.py   # Train the model and report metrics
├── config.py               # Settings and reply templates
├── data/emails_dataset.csv
├── src/
│   ├── classifier.py       # Text cleaning and scikit-learn pipeline
│   └── email_client.py     # Gmail IMAP and SMTP client
└── tests/
```

## Limitations

- The training set is small, hand-written and in English, so accuracy on real mail will be lower
- Every message gets one of three labels, even when it fits none of them
- Each cycle starts from the newest messages, and the first processes at most five unread emails

## Possible next steps

- Collect more varied, real-world training data
- Leave low-confidence messages for manual review
- Move from app passwords to OAuth 2.0

## Team

Built by Shaariff Mujtaba Bhatti, Laiba Tahir and Aliza Ibrar as an Artificial Intelligence lab project at Bahria University, Islamabad.
