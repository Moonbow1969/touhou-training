"""Add frozen same-decision TH07 resource readbacks to the bounded native actor."""

from pathlib import Path
import sys


INSERTIONS = (
    ("int main(void){", '#include "resource_view.h"\nint main(void){'),
    ("            Packet packet={3,seq,", "            resource_observe(fd,&current,seq,3,(uint64_t)mono_ns());\n            Packet packet={3,seq,"),
    ("        if(!is_terminal)reduce(im);", "        resource_observe(fd,&current,seq,packet.kind,(uint64_t)last_capture);\n        if(!is_terminal)reduce(im);"),
    ("apply(0);archive_seal();save_timing();return 0;", "apply(0);archive_seal();save_timing();return resource_flush()?0:65;"),
)


if __name__ == "__main__":
    selected = Path(sys.argv[1])
    program = selected.read_text(encoding="utf-8")
    if "configure_response_budget" not in program:
        raise ValueError("Expected the qualified bounded original actor")
    for before, after in INSERTIONS:
        if program.count(before) != 1:
            raise ValueError("Changed original camera/terminal ABI")
        program = program.replace(before, after)
    selected.write_text(program, encoding="utf-8", newline="\n")
