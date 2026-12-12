"""Check that every reported number in README.md matches reports/results.md."""

import re

from src.config import BASE_DIR


def extract_section(text: str, heading: str) -> str:
    """Return text under a level-2 markdown heading until the next '---' or '##'."""
    pattern = rf"^## {re.escape(heading)}\s*\n(.*?)(?=^\s*---\s*$|^## |\Z)"
    match = re.search(pattern, text, flags=re.MULTILINE | re.DOTALL)
    return match.group(1) if match else ""


def extract_numbers(text: str) -> list:
    """Extract numeric tokens while ignoring V-feature IDs (e.g., V4, V14, V28)."""
    # Remove V-feature names like V1, V4, V14, V28 before extracting numbers
    cleaned = re.sub(r"\bV\d+\b", "", text)
    # Remove markdown heading prefixes (e.g., '### 1.')
    cleaned = re.sub(r"^#{1,6}\s+.*$", "", cleaned, flags=re.MULTILINE)
    return re.findall(r"[+-]?\d[\d,]*(?:\.\d+)?", cleaned)


def main() -> None:
    """Compare Dataset and Results numbers in README.md against reports/results.md."""
    readme_text = (BASE_DIR / "README.md").read_text(encoding="utf-8")
    results_text = (BASE_DIR / "reports" / "results.md").read_text(encoding="utf-8")

    # Normalize results tokens (keep exact string forms present in results.md)
    results_numbers = set(extract_numbers(results_text))

    sections = ["Dataset", "Results (Copied from `reports/results.md`)"]
    mismatches = []
    checked = 0

    for sec in sections:
        sec_text = extract_section(readme_text, sec)
        tokens = extract_numbers(sec_text)
        for tok in tokens:
            checked += 1
            if tok not in results_numbers:
                mismatches.append((sec, tok))

    print(f"Checked {checked} numeric tokens in README Dataset & Results sections.")
    if mismatches:
        print("MISMATCHES FOUND (not present verbatim in reports/results.md):")
        for sec, tok in mismatches:
            print(f"  - [{sec}] '{tok}'")
        raise SystemExit(1)
    else:
        print("OK: 0 mismatches — every number in README Dataset & Results matches reports/results.md!")


if __name__ == "__main__":
    main()
