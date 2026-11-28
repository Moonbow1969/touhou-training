"""Prepare an isolated cadence recorder from a qualified four-head native runner."""

import argparse
from pathlib import Path


def replace_once(source, before, after):
    if source.count(before) != 1:
        raise ValueError(f"Expected one qualified recorder statement: {before}")
    return source.replace(before, after, 1)


def patch(source):
    source = replace_once(
        source,
        "generator=torch.Generator().manual_seed(seed)",
        """generator=torch.Generator().manual_seed(seed)
hold_ticks = plan['move_hold_ticks']
assert registered_arm and plan['arm'] == f'm{hold_ticks}' and hold_ticks in (4, 8, 16)
assert plan['action_history'] == 'none'
last_move_bucket, committed_move = None, None
sampled_actions = []""",
    )
    source = replace_once(
        source,
        "            move,focus,shoot,bomb=action",
        """            sampled_actions.append(action.copy())
            assert tick >= 4
            move_bucket = (tick - 4) // hold_ticks
            if move_bucket != last_move_bucket:
                committed_move = action[0]
                last_move_bucket = move_bucket
            action[0] = committed_move
            move,focus,shoot,bomb=action""",
    )
    source = replace_once(
        source,
        "for h,v in zip(heads[:4],action)",
        "for h,v in zip(heads[:4],sampled_actions[-1])",
    )
    source = replace_once(
        source,
        "logp=np.asarray(logs),",
        "sampled_action=np.asarray(sampled_actions),logp=np.asarray(logs),",
    )
    compile(source, "play_record.py", "exec")
    return source


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("qualified_recorder", type=Path)
    cli.add_argument("isolated_recorder", type=Path)
    args = cli.parse_args()
    source = patch(args.qualified_recorder.read_text(encoding="utf-8"))
    with args.isolated_recorder.open("xb") as stream:
        stream.write(source.encode("utf-8"))
