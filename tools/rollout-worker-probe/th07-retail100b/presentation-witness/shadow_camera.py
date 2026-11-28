"""Nonblocking consumer for a separately verified original display watcher. Never changes the action."""
from dataclasses import dataclass
import hashlib
from pathlib import Path
import struct

META=struct.Struct("<16I3Q")
SIZE=112*96+3*16*64


@dataclass(frozen=True)
class ShadowCamera:
    receipt: dict
    camera: bytes | None


def take_shadow(directory: Path, *, native_tick: int, target_ordinal: int,
                previous_word: int, action_deadline_ns: int, ordinary_camera: bytes,
                calibration_sha256: str, max_age: int=2,
                verify_file_publication: bool=False) -> ShadowCamera:
    """Sample once at the ordinary action deadline; caller supplies the preregistered ordinal."""
    if len(ordinary_camera) not in (112*96,SIZE) or target_ordinal<0 or native_tick<0 or max_age<0:
        raise ValueError("Invalid registered ordinal, clock, shadow extent or policy payload")
    receipt=dict(native_tick=native_tick,target_ordinal=target_ordinal,previous_word=previous_word,
                 ordinary_camera_sha256=hashlib.sha256(ordinary_camera).hexdigest(),
                 action_deadline_guest_monotonic_ns=action_deadline_ns,calibration_sha256=calibration_sha256)
    def missing(reason):
        return ShadowCamera(dict(receipt,available=False,reason=reason),None)
    try:
        data=(directory/f"slot-{target_ordinal:03d}.bin").read_bytes()
    except FileNotFoundError:
        return missing("not_committed_when_polled")
    if len(data)!=META.size+SIZE:
        return missing("unsealed_shape")
    u=META.unpack_from(data);before=u[4:9];after=u[9:14]
    if u[:2]!=(target_ordinal,native_tick):
        return missing("another_ordinal_or_tick")
    if not (before[4] and after[4] and before[1]==after[1]==1 and
            native_tick-max_age<=before[0]<=after[0]<=native_tick):
        return missing("unverified_native_clock_or_age")
    if not (u[16]<=u[17]<=u[18]<=action_deadline_ns):
        return missing("unavailable_at_original_action_deadline")
    if verify_file_publication:
        try:
            published=int((directory/f"slot-{target_ordinal:03d}.published").read_text().strip())
        except (FileNotFoundError, ValueError):
            return missing("publication_time_unverified")
        if not u[18]<=published<=action_deadline_ns:
            return missing("unpublished_at_original_action_deadline")
        receipt["slot_published_ns"]=published
    camera=data[META.size:]
    matched=camera[:len(ordinary_camera)]
    receipt.update(available=True,render_request=u[2],read_request=u[3],
                   native_ticks_at_read=[before[0],after[0]],source_word=after[2],
                   source_previous_word=after[3],source_age_ticks=native_tick-after[0],
                   read_start_ns=u[16],read_end_ns=u[17],server_confirmed_ns=u[18],
                   fenced_camera_sha256=hashlib.sha256(camera).hexdigest(),
                   comparison_bytes=len(ordinary_camera),fenced_grayscale_sha256=hashlib.sha256(camera[:10752]).hexdigest(),
                   fenced_hud_sha256=hashlib.sha256(camera[10752:]).hexdigest(),
                   same_as_ordinary=matched==ordinary_camera)
    return ShadowCamera(receipt,camera)
