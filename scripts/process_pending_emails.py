"""Run the existing intelligence pipeline for pending visible emails."""

import json

from app import create_app
from app.services.email_intelligence_pipeline import process_pending_emails


def main() -> int:
    app = create_app()
    with app.app_context():
        summary = process_pending_emails()

    print(json.dumps(
        {
            key: summary[key]
            for key in (
                "total_emails",
                "completed",
                "partially_completed",
                "failed",
                "skipped",
                "duration_seconds",
            )
        },
        indent=2,
    ))
    return int(summary["failed"] > 0 or summary["partially_completed"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())
