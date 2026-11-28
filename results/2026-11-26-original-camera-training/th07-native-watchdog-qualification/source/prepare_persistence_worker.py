"""Enable the movement policy's own previous action without changing original input capture."""

from pathlib import Path
import sys


def prepare(path):
    source = path.read_text(encoding="utf-8")
    changes = (
        ("with torch.inference_mode():\n    for _ in range(4):assert [a.numel() for a in model(torch.zeros(1,2,112,96))[:4]]==[9,2,2,2]",
         """uses_previous_movement = plan.get('action_history') == 'own-movement'
previous_movement = torch.full((1,), 4, dtype=torch.long)

def actor_forward(camera):
    if uses_previous_movement:
        return model(camera, previous_movement)
    return model(camera)

with torch.inference_mode():
    for _ in range(4):
        assert [a.numel() for a in actor_forward(torch.zeros(1, 2, 112, 96))[:4]] == [9, 2, 2, 2]"""),
        ("proc=subprocess.Popen(['docker','exec','-i',name,'/tool/record_actor']",
         """assert plan['budget_ms'] == 1500
actor_args=['docker','exec','-i','-e',f"TH07_NATIVE_RESPONSE_BUDGET_MS={plan['budget_ms']}",name,'/tool/record_actor']
proc=subprocess.Popen(actor_args"""),
        ("            heads=model(obs)", "            heads=actor_forward(obs)"),
        ("            move,focus,shoot,bomb=action", "            move,focus,shoot,bomb=action\n            previous_movement.fill_(move)"),
    )
    for previous, revised in changes:
        if source.count(previous) != 1:
            raise ValueError("Changed prospective original driver source")
        source = source.replace(previous, revised)
    compile(source, str(path), "exec")
    path.write_text(source, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
