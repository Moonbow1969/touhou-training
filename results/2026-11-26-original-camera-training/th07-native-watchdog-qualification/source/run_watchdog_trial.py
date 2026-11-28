"""Record the original's response to one precisely timed transport stall."""

from pathlib import Path

from run_ordinary_movement_pairs import load, root, run_credit, sha, write


if __name__ == "__main__":
    study = root / "record"
    plan = load(study / "protocol.json")
    row, = plan["lanes"]
    assert (row["role"], row["seed"], row["budget_ms"], row["delay_sequence"], row["delay_seconds"]) == (
        "engineering", 21751701, 1500, 16, 1.05)
    for path, digest in plan["assets"].items():
        assert sha(root / path) == digest
    report = run_credit(study, row)
    receipt = study / f"{row['seed']}-{row['arm']}" / "disposition.json"
    write(receipt, report)
