"""Run one email through entity, deadline, and action extraction."""

import argparse
import json
from datetime import datetime

from app.services.nlp_intelligence import NLPInputError, extract_email_intelligence


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subject", required=True)
    parser.add_argument("--body", required=True)
    parser.add_argument(
        "--received-at",
        help="Optional ISO-8601 email received timestamp for relative deadlines.",
    )
    args = parser.parse_args()
    try:
        received_at = (
            datetime.fromisoformat(args.received_at.replace("Z", "+00:00"))
            if args.received_at
            else None
        )
        result = extract_email_intelligence(
            args.subject,
            args.body,
            received_at,
        )
    except ValueError as error:
        parser.error(f"Invalid received-at timestamp: {error}")
    except NLPInputError as error:
        parser.error(str(error))

    print(json.dumps(result, indent=2, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
