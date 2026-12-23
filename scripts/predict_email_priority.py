"""Print an urgency and priority prediction for one email."""

import argparse
import json
from pathlib import Path

from app.services.urgency_service import (
    PriorityModelLoadError,
    UrgencyInputError,
    UrgencyPredictionService,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subject", required=True)
    parser.add_argument("--body", required=True)
    parser.add_argument(
        "--model",
        type=Path,
        default=None,
        help="Optional priority model artifact path.",
    )
    args = parser.parse_args()
    try:
        service = (
            UrgencyPredictionService(args.model)
            if args.model is not None
            else UrgencyPredictionService()
        )
        result = service.predict(args.subject, args.body)
    except (PriorityModelLoadError, UrgencyInputError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
