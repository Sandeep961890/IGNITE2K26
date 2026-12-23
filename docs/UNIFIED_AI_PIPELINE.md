# Unified AI Intelligence Pipeline

## Architecture

`app/services/email_intelligence_pipeline.py` is the shared orchestration layer
for sample/CSV and Gmail records. It delegates model and extraction logic to the
existing classification, urgency, NLP, conversation, routing, and workflow
services. Gmail synchronization calls this service only when processing newly
imported messages is enabled.

The pipeline does not train models, call external AI services, or alter
messages in Gmail. It runs synchronously in the Flask request and does not add
Celery, Redis, or another worker system.

```mermaid
flowchart TD
    A[Email object or ID] --> B[Atomic processing claim]
    B --> C[Validate required fields]
    C -->|invalid| F[Persist Failed status]
    C -->|valid| D[Normalize and validate text]
    D -->|usable| E[Classify category]
    E --> G[Predict priority and urgency]
    G --> H[Extract entities, deadlines, and actions]
    H --> I[Detect conversations in permitted scope]
    I --> J[Recommend department and next action]
    J --> K[Transactional persistence]
    K --> L[Unified EmailAnalysis upsert]
    K --> M[Replace extracted entities]
    K --> N[Persist conversation and workflow]
    K --> O[Persist stage results and final status]
    E -. stage failure .-> G
    G -. stage failure .-> H
    H -. optional failure .-> I
    I -. optional failure .-> J
    J -. optional failure .-> K
    K -->|database error| P[Rollback and report Failed]
```

## Processing sequence and state

1. Validate the sender, recipient, date, source, text types, and usable subject
   or body. Empty subject or body is supported when the other contains usable
   text.
2. Normalize the email text with the existing NLP preprocessing helper.
3. Run the saved category classifier and urgency/priority predictor.
4. Extract entities, explicit deadlines, and action items through the existing
   NLP service. If spaCy's model is unavailable, its existing regex fallback is
   retained and the NLP stage is marked partial.
5. Detect conversations only among emails visible to the current user. Gmail
   conversation matching is limited to the owning connection.
6. Generate a routing recommendation through the configured routing rules and
   preserve workflow manual overrides.
7. Save results in one transaction: upsert the single `analysis_kind="unified"`
   `EmailAnalysis`, replace that email's extracted entities on successful NLP,
   synchronize the scoped conversation, and save the workflow recommendation.

`Email.status` is not used for pipeline tracking because it has existing
conversation semantics. Pipeline states are stored separately on `Email`:
`Pending`, `Processing`, `Completed`, `Partially Completed`, and `Failed`.
Per-stage state and sanitized error text are stored in `processing_stages`.
An atomic conditional update prevents a second request from claiming an email
already marked `Processing`. Completed and partially completed emails require
an explicit `reprocess=true` option to run again.

An optional-stage failure does not discard successful classifier, urgency, or
NLP results. If all three core analysis stages fail, the email is marked
`Failed`; if at least one succeeds but any stage fails or is partial, it is
marked `Partially Completed`. A failed result transaction is rolled back, then
the processing failure is recorded separately. Category and priority values
backed by `EmailCorrection` records are never overwritten by automatic
processing.

The existing `EmailAnalysis` fields store category/priority predictions,
confidence, urgency, explanation, model versions, and serialized action data.
The existing `ExtractedEntity` and `Workflow` models store entities and routing
results. No email summary is fabricated when no existing service provides one.

## API

All `/api/intelligence` endpoints require an active authenticated user. Gmail
records are restricted to their connection owner, and existing HR visibility
rules are enforced. Session-authenticated POST requests must include the
workspace CSRF token in `X-CSRFToken`.

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `POST` | `/api/intelligence/process/<email_id>` | Process one pending email; send `{"reprocess": true}` only to rerun a terminal state. |
| `POST` | `/api/intelligence/process-batch` | Process selected IDs using `{"email_ids": [1, 2]}` and optional `reprocess`. |
| `POST` | `/api/intelligence/process-pending` | Process every pending email visible to the authenticated user. |
| `GET` | `/api/intelligence/status/<email_id>` | Return current state, timestamps, and stage outcomes. |
| `GET` | `/api/intelligence/result/<email_id>` | Return the latest unified analysis, grouped extracted entities, actions, conversation, and routing data. |
| `GET` | `/api/intelligence/summary` | Return real processing-state, category, priority, and latest workflow counts. |

Processing endpoints return per-email state and batch totals for completed,
partially completed, failed, skipped, and duration. Errors returned to clients
are sanitized; server logs include the email ID, stage, and exception context,
not the message body or credentials.

## Frontend and analytics

Authenticated users can run the pipeline for a detail-page email, selected
inbox emails, or all pending emails. The detail page shows pipeline state,
stage outcomes, category/priority confidences, urgency, and existing NLP,
conversation, and workflow results. The dashboard and analytics API now use
database processing states, stored email categories/priorities, completed
processing timestamps, and the latest saved workflow per email. Presentation
sample statistics are not exposed as analytics.

## Database initialization and tests

The existing repeatable `init-db` command creates tables and applies additive
pipeline-column/index migrations without deleting email or analysis records:

```powershell
.\venv\Scripts\python.exe -m flask --app run.py init-db
```

Run focused and full tests with:

```powershell
.\venv\Scripts\python.exe -m pytest tests\test_email_intelligence_pipeline.py tests\test_dashboard.py
.\venv\Scripts\python.exe -m pytest
```

The pipeline tests use mocked service outputs for deterministic stage-failure
and persistence cases. A separate test exercises the project's saved
classification and priority artifacts with synthetic email records; no Gmail
credentials, personal mailbox, or network access is required.

Start the Flask application with:

```powershell
.\venv\Scripts\python.exe run.py
```
