"""Prepare an isolated TH07 original recorder with a read-only projectile sidecar."""

import argparse
from pathlib import Path

from patch_move_cadence import replace_once


def patch(source):
    source = replace_once(
        source, "static void reduce(XI *im){",
        '#include "read_projectile_calibration.h"\nstatic FILE *projectile_capture;\nstatic void reduce(XI *im){',
    )
    source = replace_once(
        source,
        "        if(!is_terminal)reduce(im);",
        """        int projectile_due = !is_terminal && current.stage == 1 &&
            t >= 720 && t < 2320 && (t - 720) % 8 == 0;
        if (projectile_due && !projectile_capture) {
            projectile_capture = fopen("/capture/projectile-sidecar.bin", "wx");
            if (projectile_capture) setvbuf(projectile_capture, NULL, _IOFBF, 1 << 20);
        }
        int projectile_ready = projectile_due && projectile_capture &&
            read_projectile_calibration(fd, current.stage, t, last_capture);
        if (projectile_due && !projectile_ready)
            fprintf(stderr, "Projectile sidecar could not verify original tick %u\\n", t);
        if(!is_terminal)reduce(im);""",
    )
    source = replace_once(
        source,
        "        decision=t;seq++;destroy_image(im);",
        """        if (projectile_ready && !write_projectile_calibration(projectile_capture, im))
            fprintf(stderr, "Projectile sidecar could not save original tick %u\\n", t);
        decision=t;seq++;destroy_image(im);""",
    )
    return source


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("qualified_recorder", type=Path)
    parser.add_argument("instrumented_recorder", type=Path)
    args = parser.parse_args()
    with args.instrumented_recorder.open("xb") as stream:
        stream.write(patch(args.qualified_recorder.read_text(encoding="utf-8")).encode("utf-8"))
