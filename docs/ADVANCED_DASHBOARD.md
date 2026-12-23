# Advanced Enterprise Dashboard

## Overview

The overview and analytics pages read from the existing `Email`,
`EmailAnalysis`, `Workflow`, `GmailConnection`, and `GmailSyncRun` records.
They do not create or modify email analysis data. No dashboard-specific model
or migration is required.

The dashboard includes:

- Six database-backed KPIs: total emails, processed, pending, high/critical,
  customer complaints, and emails with stored action items.
- Current pipeline-state counts for completed, partially completed, and failed
  records.
- Daily received/completed counts, stored category and priority distributions,
  latest workflow department assignments, and processing-state charts.
- A filtered, sortable, paginated recent-email table and urgent-email panel.
- Action-item panels using JSON already stored in
  `EmailAnalysis.extracted_action`.
- A Gmail connection summary scoped to the signed-in user's own connection.

## Data and display semantics

The selected date range filters emails by `Email.received_at`; the volume chart
uses `Email.processing_completed_at` for its completed series. Supported ranges
are last 7, 30, or 90 days, an inclusive custom date range, and all time. For
all-time views, the volume chart is limited to the latest 30 days ending today;
other dashboard totals and tables continue to use the full selected range.

Category and priority counts use the values currently stored on `Email`, so
manual corrections remain visible. The category chart contains the configured
eight categories, and unclassified records are not presented as a predicted
category. The department chart uses only the latest saved `Workflow` assignment
for each email and displays the seven configured departments; unassigned
records are excluded from that distribution.

Urgent emails are selected from stored `Critical` and `High` priorities and
sorted by the persisted urgency score when available. Action items are read
from the latest non-null `EmailAnalysis.extracted_action` record per email.
The overview displays a person or deadline only when the extraction stored
one. `Workflow.workflow_status` is shown as the existing workflow status; the
application does not infer a separate completion state for individual action
items. A deadline is labeled overdue only when the stored deadline is resolved
and its normalized date is earlier than the current local date.

The Gmail panel shows only connection metadata and imported-message counts
belonging to the signed-in user. It never returns OAuth credentials. The
notification badge reflects the real pending-analysis count; there is no
separate notification model.

## Filters and interactions

The overview, analytics page, urgent-email list, recent-email table, and action
items use the same filters:

| Parameter | Accepted values |
| --- | --- |
| `q` | Search text, up to 200 characters |
| `date_range` | `7d`, `30d`, `90d`, `custom`, or `all` |
| `date_from`, `date_to` | Required ISO dates for `custom`; both endpoints are inclusive |
| `category` | A configured category or `Unclassified` |
| `priority` | `Critical`, `High`, `Medium`, `Low`, or `Unassigned` |
| `department` | A configured department or `Unassigned` |
| `source` | `CSV` or `Gmail` |
| `processing_status` | `Pending`, `Processing`, `Completed`, `Partially Completed`, or `Failed` |

Selecting a category, priority, pipeline-status, or department chart segment
applies that value to the shared filters. The recent-email table additionally
supports sorting by received date, sender, subject, category, or priority, and
pagination. Filter and sort values are validated by the server.

## API

All dashboard data endpoints require an active signed-in user. Gmail records
are limited to the current user's connection, and the existing HR visibility
policy is applied to every query.

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/api/dashboard/stats` | Filtered KPI values and the caller's Gmail connection summary |
| `GET` | `/api/analytics` | Filtered chart data from stored database values |
| `GET` | `/api/emails` | Filtered, sorted, paginated email rows |
| `GET` | `/api/dashboard/urgent-emails` | Filtered Critical/High-priority messages |
| `GET` | `/api/dashboard/action-items` | Paginated, persisted action items and current workflow status |

Invalid filters, dates, sort values, and pagination values return HTTP 400 JSON
errors. Unauthenticated API requests return HTTP 401 JSON errors. The
dashboard pages themselves retain their existing public read-only behavior;
the analytics and action-item data views prompt for sign-in where required.

## Run and test

From the project root in PowerShell:

```powershell
.\venv\Scripts\python.exe -m flask --app run.py init-db
.\venv\Scripts\python.exe -m flask --app run.py create-user analyst analyst@example.com
.\venv\Scripts\python.exe run.py
```

Sign in at `http://127.0.0.1:5000/` to use the filtered dashboard APIs. The
`create-user` command prompts for a password.

Run focused dashboard tests:

```powershell
.\venv\Scripts\python.exe -m pytest tests/test_dashboard.py -q
```

Then run the full project suite:

```powershell
.\venv\Scripts\python.exe -m pytest
```
