"""Print one self-contained HyperLU experiment brief. No LLM or Git access needed."""
import argparse
from pathlib import Path
import re


def load_cards(path):
    text = path.read_text(encoding="utf-8")
    header = re.compile(r"^## ([A-Z][0-9]{2}) \| ([-A-Z0-9,]+) \| (.+)$", re.M)
    matches = list(header.finditer(text))
    if not matches or text.count("\n## ") != len(matches):
        raise ValueError("missing or malformed task headings")
    cards = {}
    for i, item in enumerate(matches):
        code, deps, title = item.groups()
        end = matches[i+1].start() if i+1 < len(matches) else len(text)
        body = text[item.end():end].strip()
        if code in cards or (deps != "-" and not set(deps.split(",")) <= cards.keys()):
            raise ValueError(f"{code}: duplicate task or missing earlier dependency")
        if any(key not in body for key in ("范围", "动作", "验收")):
            raise ValueError(f"{code}: incomplete task")
        cards[code] = (deps, title, body)
    return text[:matches[0].start()].strip(), cards


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("id", nargs="?", help="task ID, omit to show dependencies")
    args = parser.parse_args()
    common, tasks = load_cards(Path(__file__).with_name("luna-tasks.md"))
    if not args.id:
        for code, (deps, title, _) in tasks.items():
            print(f"{code}  {deps:16}  {title}")
    elif args.id not in tasks:
        parser.error(f"unknown task {args.id}")
    else:
        deps, title, body = tasks[args.id]
        print(f"{common}\n\n## {args.id}  {title}\n\n前置任务 {deps}\n\n{body}")
