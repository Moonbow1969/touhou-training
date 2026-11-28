"""Exact original TH07 retail 1.00b Normal Letty native signatures."""

def phase_signature(row):
    if row["supervisor"] != "2":
        return "unknown"
    if row["active"] == "1":
        return {"3":"normal_spell1_id3", "7":"normal_final_spell_id7"}.get(row["spell_index"], "unknown")
    if row["active"] == "0" and row.get("boss_present") == "1":
        callbacks = tuple(row.get(k) for k in ("boss_sub","lifetime_callback","timer_callback_tick","timer_callback_sub"))
        return {("38","1700","2400","42"):"nonspell1_sub38", ("39","2000","2400","48"):"nonspell2_sub39"}.get(callbacks,"unknown")
    return "unknown"
