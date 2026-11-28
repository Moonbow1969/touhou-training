"""Select the first observed, controllable four-tick native state in a frozen inclusive band."""
from dataclasses import dataclass,field
from stock_gate import validate


@dataclass
class FirstStableClock:
    start: int
    end: int
    predicate: object = validate
    candidate_log: list = field(default_factory=list,init=False)
    selected_tick: int | None = field(default=None,init=False)
    last_observed_tick: int | None = field(default=None,init=False)

    def __post_init__(self):
        if self.start < 4 or self.start % 4 or self.end % 4 or self.end < self.start:
            raise ValueError("Band must contain whole positive four-tick decision boundaries")

    def observe(self, row):
        """Consumes one incoming original prefix camera. Never reads a future row or a suffix outcome."""
        if self.selected_tick is not None:
            raise ValueError("A selected original anchor cannot be replaced")
        t=row["tick"]
        if self.last_observed_tick is not None and t!=self.last_observed_tick+4:
            raise ValueError("Missing, repeated or out-of-order original clock")
        self.last_observed_tick=t
        if t<self.start:return "before-band"
        if t>self.end:return "no-anchor"
        if not self.candidate_log and t!=self.start:
            raise ValueError("First candidate clock could not be witnessed")
        if row.get("kind")!=1:
            return "original-terminal"
        receipt={"tick":t,"gray_hud_sha256":row["camera_sha256"],"rgb_sha256":row["rgb_sha256"],"gui_pointer":row["gui_pointer"],"message":row["message"],"spares":row["spares"],"bombs":row["bombs"],"native_pair":row["phase_pair"]}
        try:
            self.predicate(row["phase_pair"],row)
        except ValueError as exc:
            receipt.update(disposition="ineligible",reason=str(exc))
            self.candidate_log.append(receipt)
            return "no-anchor" if t==self.end else "wait"
        receipt.update(disposition="selected",reason="first verified predicate success inside prospective band")
        self.candidate_log.append(receipt)
        self.selected_tick=t
        return "anchor"
