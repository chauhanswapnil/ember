"""Works out what the user would have noticed from the files that run.py wrote.

    report.py NAME=FILE ...

The part of a prompt that was read ahead is hidden for as long as the user writes or the
tool runs. What is left of it, and the rest of the prompt, is the pause.
"""

import json
import sys

# Seconds before the next request, by what comes in between. Assumed, not recorded.
GAPS = {"user": 30, "run": 5}
OTHER = 0.1  # reading, searching and editing files


def pauses(turns, user):
    gaps = {**GAPS, "user": user}
    for t in turns:
        ahead = t["ready"]["seconds"] if t["ready"] else 0
        yield max(0, ahead - gaps.get(t["gap"], OTHER)) + t["seconds"], t


def main():
    print(f"{'':<28} {'longest':>8} {'turn':>5} {'2nd':>6} {'over 10 s':>9} {'all':>7} {'tokens read':>12}   longest if the user writes for 10 s, 60 s")
    for argument in sys.argv[1:]:
        name, file = argument.split("=", 1)
        turns = [json.loads(line) for line in open(file)]
        found = sorted(pauses(turns, GAPS["user"]), key=lambda p: -p[0])
        read = sum(p["tokens"] - (p["reused"] or 0) for t in turns for p in (t, t["ready"]) if p)
        other = [max(p for p, _ in pauses(turns, user)) for user in (10, 60)]
        print(
            f"{name:<28} {found[0][0]:>7.1f}s {found[0][1]['turn']:>5} {found[1][0]:>5.1f}s "
            f"{sum(p > 10 for p, _ in found):>9} {sum(p for p, _ in found):>6.0f}s {read:>12,}   "
            + ", ".join(f"{p:.1f}s" for p in other)
        )


if __name__ == "__main__":
    main()
