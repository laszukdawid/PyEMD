import os
import sys


def bump_type(commit_message: str) -> str:
    lines = commit_message.splitlines()
    first_line = lines[0].lower() if lines else ""

    if "breaking change" in commit_message.lower() or "!:" in first_line:
        return "major"
    if first_line.startswith("feat"):
        return "minor"
    return "patch"


def main() -> None:
    commit_message = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("COMMIT_MESSAGE", "")
    print(bump_type(commit_message))


if __name__ == "__main__":
    main()
