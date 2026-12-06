import os
import re
import subprocess
import sys
from pathlib import Path

PREFIXES = ["major", "feat", "add", "setup"]
MAX_ENTRIES = 100
KEEP_RECENT = 10
MERGE_UNTIL = 80
GROUP_SIZE = 10
MAX_GROUPS = 30

START = "<!-- TIMELINE:START -->"
END = "<!-- TIMELINE:END -->"


ENTRY_RE = re.compile(
    r"^- \[(\d{4}-\d{2}-\d{2})\]\((https://github\.com/[^)]+/commit/([0-9a-fA-F]+))\) - (.*)$"
)


def get_git_fallback(format_str: str) -> str:
    try:
        return subprocess.check_output(
            ["git", "log", "-1", f"--format={format_str}"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (subprocess.SubprocessError, OSError):
        return ""


def get_repo_fallback() -> str:
    try:
        url = subprocess.check_output(
            ["git", "remote", "get-url", "origin"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        m = re.search(r"github\.com[:/]([^/]+/[^/.]+)(?:\.git)?", url)
        return m.group(1) if m else ""
    except (subprocess.SubprocessError, OSError):
        return ""


def main() -> None:
    msg = os.environ.get("COMMIT_MSG", "").strip() or get_git_fallback("%B")
    sha = os.environ.get("COMMIT_SHA", "").strip() or get_git_fallback("%H")
    raw_date = os.environ.get("COMMIT_DATE", "").strip() or get_git_fallback("%cI")
    repo = os.environ.get("REPO", "").strip() or get_repo_fallback()

    if not (msg and sha and raw_date and repo):
        print("Missing required commit metadata or REPO. Skipping.")
        sys.exit(0)

    first_line = msg.splitlines()[0].strip()
    pattern = rf"^({'|'.join(PREFIXES)})(\([^)]*\))?!?:\s*(.+)$"
    m = re.match(pattern, first_line, re.IGNORECASE)
    if not m:
        print(
            f"Commit '{first_line}' does not match allowed prefixes {PREFIXES}. Skipping."
        )
        sys.exit(0)

    kind = m.group(1).capitalize()
    text = m.group(3).strip()
    date = raw_date[:10]

    readme_path = Path("README.md")
    if not readme_path.exists():
        sys.exit("Error: README.md not found.")

    content = readme_path.read_text(encoding="utf-8")

    if sha in content:
        print(f"Commit {sha[:7]} is already present in README.md. Skipping.")
        sys.exit(0)

    if START not in content or END not in content:
        sys.exit(
            "Error: TIMELINE markers <!-- TIMELINE:START --> or <!-- TIMELINE:END --> not found in README.md"
        )

    head, rest = content.split(START, 1)
    block, tail = rest.split(END, 1)

    lines = [l for l in block.splitlines() if l.strip()]
    entries = [l for l in lines if ENTRY_RE.match(l)]
    groups = [l for l in lines if l.startswith("- [Archive:")]

    new_entry = (
        f"- [{date}](https://github.com/{repo}/commit/{sha}) - **{kind}:** {text}"
    )
    entries.insert(0, new_entry)

    if len(entries) >= MAX_ENTRIES:
        recent = entries[:KEEP_RECENT]
        middle = entries[KEEP_RECENT:MERGE_UNTIL]

        new_groups = []
        for i in range(0, len(middle), GROUP_SIZE):
            chunk = middle[i : i + GROUP_SIZE]
            if not chunk:
                continue
            newest = ENTRY_RE.match(chunk[0])
            oldest = ENTRY_RE.match(chunk[-1])
            if not (newest and oldest):
                continue

            kinds = {}
            for line in chunk:
                k = re.search(r"\*\*(\w+):\*\*", line)
                if k:
                    k_name = k.group(1)
                    kinds[k_name] = kinds.get(k_name, 0) + 1
            summary = ", ".join(f"{count} {k_name}" for k_name, count in kinds.items())
            compare_url = f"https://github.com/{repo}/compare/{oldest.group(3)}...{newest.group(3)}"
            new_groups.append(
                f"- [Archive: {oldest.group(1)} -> {newest.group(1)}]({compare_url}) - {len(chunk)} changes ({summary})"
            )

        entries = recent
        groups = (new_groups + groups)[:MAX_GROUPS]

    body_lines = entries + groups
    body = "\n".join(body_lines)
    if body:
        new_content = f"{head}{START}\n{body}\n{END}{tail}"
    else:
        new_content = f"{head}{START}\n{END}{tail}"

    readme_path.write_text(new_content, encoding="utf-8")
    print(f"Recorded entry: {new_entry}")


if __name__ == "__main__":
    main()
