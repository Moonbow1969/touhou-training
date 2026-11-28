"""Admission-only native phase fields for the held-out hardware, no action input."""
import struct

FIELDS = ("tick","stageclock","word","previous","slot_event","lives","bombs","misses",
          "power","state","respawn_countdown","border","bomb_active","supervisor",
          "boss_present","active","spell_index","boss_sub","lifetime_callback",
          "timer_callback_tick","timer_callback_sub","x_bits","y_bits")
FRAME = struct.Struct("<23i")
CELL = struct.Struct("<23iII")


def decode(data):
    if len(data) != 2*FRAME.size:
        raise ValueError("partial native phase trailer")
    return [dict(zip(FIELDS,values)) for values in FRAME.iter_unpack(data)]


def validate(pair, camera):
    if len(pair)!=2:
        raise ValueError("missing previous or current native sample")
    before,current=pair
    for t,row in zip((camera["tick"]-1,camera["tick"]),pair):
        if (row["tick"],row["stageclock"])!=(t,t) or t<=0:
            raise ValueError("native tick gap")
        signature=tuple(row[k] for k in ("supervisor","boss_present","active","boss_sub",
                        "lifetime_callback","timer_callback_tick","timer_callback_sub"))
        if signature!=(2,1,0,38,1700,2400,42):
            raise ValueError("unverified first nonspell at the actual pivot")
        if any(row[k] for k in ("state","border","bomb_active","misses")):
            raise ValueError("pivot has an active player state, border, bomb or prior miss")
    if current["previous"]!=before["word"] or current["word"]!=camera["word"]:
        raise ValueError("source/restore action slot seam")
    stock=("lives","bombs","power","respawn_countdown")
    if any(current[k]!=before[k] for k in stock) or (current["lives"],current["bombs"])!=(camera["spares"],camera["bombs"]):
        raise ValueError("unverified current/previous stock or original HUD")
    if not 0<=current["power"]<=128 or min(current["lives"],current["bombs"])<0:
        raise ValueError("out-of-range original inventory")
    return pair


def observable(row):
    before,current=row["phase_pair"]
    return (before["tick"]==before["stageclock"]==row["tick"]-1 and
            current["tick"]==current["stageclock"]==row["tick"] and
            current["word"]==row["word"] and current["previous"]==before["word"] and
            (current["lives"],current["bombs"])==(row["spares"],row["bombs"]))

def anchor(row):
    return 128<=row["tick"]<=1024 and observable(row)

def arm_gate(row,reference):
    if any(row[k]!=reference[k] for k in ("tick","word","spares","bombs","camera_sha256")):
        raise ValueError("reference camera, action or resources differ")
    if validate(row["phase_pair"],row)!=validate(reference["phase_pair"],reference):
        raise ValueError("actual pivot state or phase differs from reference")
