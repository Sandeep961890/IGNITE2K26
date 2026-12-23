# Intelligent Email Intelligence

An email-intelligence platform for importing, classifying, prioritizing, and
reviewing email workflows. It combines a Flask web application, local SQLite
storage, machine-learning and NLP services, optional read-only Gmail
synchronization, and the IEI AI assistant powered by a local Ollama model.

## Features

- User authentication and user-scoped email data.
- Email classification, priority and urgency analysis, NLP extraction, and
  department routing.
- Inbox, action-item, conversation, dashboard, and analytics views.
- Optional Gmail OAuth with read-only access and bounded synchronization.
- IEI AI chat using locally hosted Ollama (`llava-llama3:8b`), with controlled
  user-owned email context.
- SQLite persistence and repeatable database initialization.

## Technology stack

Python 3.10.9, Flask, Flask-SQLAlchemy, Flask-Login, Flask-WTF, SQLite,
scikit-learn, spaCy, Google Gmail API, Ollama, HTML, CSS, and JavaScript.

## Project architecture

- `app/`: Flask factory, configuration, models, routes, services, ML/NLP code,
  templates, and static assets.
- `scripts/`: dataset generation/validation/import and model training or
  inference commands.
- `data/`: sample email dataset and generated evaluation data.
- `trained_models/`: trained classifier artifacts and metadata.
- `tests/`: Flask, API, model, and pipeline tests.
- `docs/`: dashboard and pipeline documentation.
- `run.py`: application entry point.

## Installation and quick start (Windows PowerShell)

From the project root:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Edit `.env` locally and set a strong, private `SECRET_KEY`. Gmail integration
is optional; configure its OAuth values only if you intend to connect Gmail.
Initialize the database and start the development server:

```powershell
python -m flask --app run.py init-db
python run.py
```

Open [http://127.0.0.1:5000/health](http://127.0.0.1:5000/health) in a browser
to confirm that the application is running. The endpoint returns a JSON status.

Set `APP_ENV=production` to enable production configuration checks; production
startup fails clearly if `SECRET_KEY` is missing. `DATABASE_URL` may override
the default SQLite database URI, but it must continue to use SQLite.

## Application screenshots

- Dashboard: _Screenshot placeholder — add a current dashboard capture here._
- IEI AI assistant: _Screenshot placeholder — add a current chat capture here._
- Gmail settings: _Screenshot placeholder — add a settings capture here._

## Sign-up, sign-in, and appearance

After updating an existing database, apply the additive schema update before
starting the app. It adds the optional `full_name` field to existing user
records without deleting data:

```powershell
.\venv\Scripts\python.exe -m flask --app run.py init-db
.\venv\Scripts\python.exe run.py
```

Open `http://127.0.0.1:5000/signup` to create a regular account. Public
registration cannot grant administrator access; use the existing `create-user
--admin` CLI option only for trusted administrators. Sign-in accepts a username
or email address. The theme button switches between light and dark appearance,
and the selection is saved in the browser for later pages and visits.

Run the test suite from PowerShell with:

```powershell
.\venv\Scripts\python.exe -m pytest
```

## Generate and validate the sample email dataset

From the project root, run:

```powershell
python -m scripts.generate_email_dataset
python -m scripts.validate_email_dataset
```

The generator writes `data/raw/sample_emails.csv`. Validation reports missing
values, duplicates, label distributions, and other errors; it writes
`data/processed/validated_emails.csv` only when all records pass. Generating
the CSV does not insert records into SQLite. After initializing the database,
import the sample records and process pending visible emails with the existing
intelligence pipeline:

```powershell
.\venv\Scripts\python.exe -m flask --app run.py init-db
.\venv\Scripts\python.exe -m scripts.import_sample_emails
.\venv\Scripts\python.exe -m scripts.process_pending_emails
```

The import is idempotent by `external_email_id`. The processing command uses
the application context and existing visibility rules; it does not process
Gmail messages without an authenticated owning user context.

## Train and use the email classifier

After generating and validating the dataset, train the TF-IDF and Logistic
Regression pipeline from the project root:

```powershell
python -m scripts.train_email_classifier
```

The command validates `data/processed/validated_emails.csv`, uses a stratified
80/20 train/test split, and saves the model to
`trained_models/email_classifier.joblib`. Held-out metrics are written to
`data/processed/model_evaluation.json`, with the confusion matrix in
`data/processed/confusion_matrix.csv`. Training is explicit; Flask startup does
not train or reload the model.

Test a saved model from PowerShell:

```powershell
python -m scripts.predict_email --subject "Invoice payment failed" --body "The latest invoice payment was declined and needs review."
```

The same prediction is available as a non-persisting JSON endpoint:

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:5000/api/classify -ContentType "application/json" -Body '{"subject":"Invoice payment failed","body":"The latest invoice payment was declined and needs review."}'
```

The response contains a category, probability estimates for every category,
model version, and indicative terms. Confidence values are estimates, not
guarantees; the endpoint does not modify stored emails or analysis records.

## Train and use the priority and urgency engine

Train the priority model separately. It uses only the email subject and body;
priority is the target, while category and department are excluded from model
features:

```powershell
python -m scripts.train_priority_classifier
```

Training validates the priority labels, records, and text, then uses a seeded
stratified 80/20 split. The TF-IDF vectorizer is fit only on the training rows.
The saved model is `trained_models/email_priority_classifier.joblib`.
Evaluation metrics and the confusion matrix are written to
`data/processed/priority_model_evaluation.json` and
`data/processed/priority_confusion_matrix.csv`.

Run an on-demand sample prediction:

```powershell
python -m scripts.predict_email_priority --subject "Production service unavailable" --body "Customers cannot access the application."
```

Priority analysis is available from `POST /api/analyze-priority` using JSON
fields `subject` and `body`. Supplying an optional `email_id` analyzes the
stored email contents and saves the result to the existing `EmailAnalysis`
fields; omitting it returns a non-persisting prediction. Example:

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:5000/api/analyze-priority -ContentType "application/json" -Body '{"subject":"Production service unavailable","body":"Customers cannot access the application."}'
```

The urgency score combines the expected ML priority score (65%) and the
strongest contextual rule score (35%). When rules identify high or critical
signals, a documented score floor prevents strong direct evidence from being
washed out by an unrelated model estimate. Scores map to Critical (80–100),
High (60–79), Medium (30–59), and Low (0–29). Negated and already-resolved
signals are excluded. Cases with a low top-class probability or a two-or-more
level model/rule disagreement are flagged for human review. Scores and
probabilities are estimates, not guarantees.

## NLP entity and action extraction

The NLP service combines the subject and body, masks HTML tags without changing
source offsets, runs spaCy NER when the English model is installed, and applies
regex extraction for structured entities, references, dates, URLs, emails, and
deadlines. Regex and action-rule results are marked as rule-based, not as
machine-learning confidence scores. Run the following command to enable spaCy
NER if `en_core_web_sm` is missing:

```powershell
.\venv\Scripts\python.exe -m spacy download en_core_web_sm
```

Until then, extraction continues with regex and the API returns
`processing_status: "partial"` with an installation warning; application
startup remains unaffected.

Run a one-email extraction from PowerShell:

```powershell
.\venv\Scripts\python.exe -m scripts.extract_email_intelligence --subject "Please approve invoice INV-2026-105" --body "Kindly process the payment before Friday. Contact finance@example.com." --received-at "2026-12-22T00:00:00+00:00"
```

The API endpoint is `POST /api/extract-intelligence` with JSON `subject`,
`body`, and optional ISO-8601 `received_at`. Add `email_id` to analyze the
stored message and save extracted entities and action items. Existing
`ExtractedEntity` fields store type/value/offset/source/method, while action
items and deadlines are serialized into the existing
`EmailAnalysis.extracted_action` field. No records are processed on Flask
startup.

After updating an existing SQLite database, run this additive, repeatable
migration before using entity persistence:

```powershell
.\venv\Scripts\python.exe -m flask --app run.py init-db
```

The migration adds nullable extraction metadata columns to the existing
`extracted_entities` table and leaves existing rows untouched. The detail page
labels spaCy, regex, and rule-based action results separately; unresolved
relative deadlines retain their original expressions instead of guessing a
date.

## Local Ollama AI assistant

The authenticated bottom-center assistant uses the local Ollama API by default:

```text
OLLAMA_BASE_URL=http://127.0.0.1:11434
OLLAMA_MODEL=llava-llama3:8b
OLLAMA_TIMEOUT_SECONDS=120
```

Verify local availability with `ollama list`. The assistant does not contact
cloud AI services. It adds only the relevant visible email, conversation,
workflow, or analytics context permitted by the current user's ownership and
HR restrictions. Assistant chat memory is limited to the signed-in user's Flask
session.

## Read-only Gmail integration

Gmail access is optional and is never started during application startup.
Each signed-in application user authorizes their own account through Google
OAuth 2.0. The integration requests only
`https://www.googleapis.com/auth/gmail.readonly`, lists messages in the Gmail
`INBOX`, and imports message content and metadata on demand. It does not send,
reply, forward, delete, archive, mark messages read, or modify messages or
labels. Attachment contents are not downloaded.

### Google Cloud and local OAuth setup

1. Open the [Google Cloud Console](https://console.cloud.google.com/) and create
   or select a project.
2. Enable the Gmail API for that project.
3. Configure the OAuth consent screen. Select the user type appropriate for
   the project and complete the required application information.
4. If the consent screen is in testing mode, add the Google accounts that will
   connect as test users.
5. Create an OAuth client ID with application type **Web application**.
6. Add this exact authorized redirect URI:
   `http://127.0.0.1:5000/gmail/oauth/callback`
7. In the project root, create a private local environment file from the
   template and generate separate application and token-encryption keys:

   ```powershell
   Copy-Item .env.example .env
   python -c "import secrets; print(secrets.token_urlsafe(48))"
   python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
   ```

8. Edit `.env` locally. Set `SECRET_KEY` to the first generated value, set
   `GOOGLE_CLIENT_ID` and `GOOGLE_CLIENT_SECRET` to the OAuth client values,
   and set `GOOGLE_TOKEN_ENCRYPTION_KEY` to the Fernet key. Keep this
   encryption key stable and backed up securely: stored Gmail credentials
   cannot be decrypted if the key is lost or changed. Do not paste secrets
   into source files or commit `.env`.
9. Confirm that `GOOGLE_REDIRECT_URI` in `.env` exactly matches the URI
   configured in Google Cloud. `GMAIL_MAX_EMAILS` controls the per-sync limit
   (1–5000; default 500).
   `GMAIL_SYNC_INTERVAL_MINUTES` controls automatic in-process synchronization
   (5–1440 minutes; default 30).
10. Verify the local configuration without printing secret values:

   ```powershell
   .\venv\Scripts\python.exe -m flask --app run.py gmail-config-status
   ```

The repository ignores `.env`, local SQLite databases, and common Google client
secret/token files. Gmail credentials are encrypted in the database using the
Fernet key and associated with one application user. Imported email content
remains in the local SQLite database; protect database files and backups as
sensitive data. Disconnecting Gmail removes the stored OAuth credentials but
does not delete previously imported messages.

### Initialize, connect, synchronize, and disconnect

From PowerShell in the project root:

```powershell
.\venv\Scripts\python.exe -m flask --app run.py init-db
.\venv\Scripts\python.exe -m flask --app run.py create-user analyst analyst@example.com
.\venv\Scripts\python.exe run.py
```

The `create-user` command prompts for a password. Use `--admin` only if the
account needs existing administrator-only workflow controls. Open
`http://127.0.0.1:5000/`, sign in, and visit **Settings → Gmail Integration**.
Select **Connect Gmail**, approve the read-only permission, then select
**Synchronize emails**. Synchronization is manual, bounded by the configured
maximum, paginated, and limited to Inbox messages. Optionally select the
checkbox to process newly imported messages with the existing classification,
priority/urgency, NLP, conversation, and routing services. This processing
does not reprocess previously imported emails or automatically execute the
recommended actions. Select **Disconnect Gmail** to remove the local
credentials.

The inbox's source filter separates **All email sources**, **Sample Dataset**,
and **Gmail**. Gmail records and connection status are scoped to their
authenticated application owner. The OAuth callback validates a single-use
state value; authorization denial and revoked/expired grants are handled
without exposing tokens. A failed or partial run is reported as such, and
messages already imported before an error are retained.

### Troubleshooting and security limitations

- **Configuration unavailable:** check the four `GOOGLE_*` values in `.env`.
  A syntactically valid Fernet key is required before starting authorization.
- **Redirect URI mismatch:** ensure Google Cloud and `GOOGLE_REDIRECT_URI`
  both use the exact callback URI above; `localhost` and `127.0.0.1` are not
  interchangeable.
- **Access blocked in testing:** add the connecting Google account to the
  OAuth consent screen's test users and verify that the Gmail API is enabled.
- **Credentials cannot be decrypted:** restore the original
  `GOOGLE_TOKEN_ENCRYPTION_KEY` or disconnect and authorize again. Do not
  replace the key while encrypted credentials are in use.
- **Authorization revoked or expired:** reconnect the Google account from
  Settings. The application attempts refresh when a refresh token is available.
- **Database not initialized:** run the repeatable `init-db` command above.

Automated tests mock Google API and OAuth responses and do not use personal
Gmail credentials. The application stores message text in SQLite and does not
encrypt email content at rest; use appropriate filesystem permissions and
database-backup controls for a real deployment.

## Advanced enterprise dashboard

The overview includes database-backed email, pipeline, priority, complaint,
action-item, and Gmail-connection summaries. Filter by date range, category,
priority, department, source, and processing status; charts and email/action
lists update together. Dashboard analytics APIs require an active signed-in
user, enforce Gmail ownership, and apply the existing HR visibility policy.
Action items and deadlines are displayed only when present in saved NLP
analysis records.

See [docs/ADVANCED_DASHBOARD.md](docs/ADVANCED_DASHBOARD.md) for data semantics,
filter parameters, endpoint details, and test commands.