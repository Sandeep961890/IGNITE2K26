"""Run one email through the saved classifier and print its prediction."""

import argparse
import json

from app.services.classification_service import (
    EmailClassificationService,
    ModelLoadError,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subject", required=True)
    parser.add_argument("--body", required=True)
    args = parser.parse_args()

    try:
        result = EmailClassificationService().predict(args.subject, args.body)
    except ModelLoadError as error:
        parser.error(str(error))
    except ValueError as error:
        parser.error(str(error))

    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
