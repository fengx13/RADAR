"""PY-186: drop bookkeeping metadata from patient JSON before it goes into a prompt.

Provenance blocks (source table, time column, availability basis, inclusion flags) say where a value
came from; the model does not need them to answer, and they were about 40-60% of the A1/A3 patient
JSON. Values, units, sample and result times, statuses, notes and time/MAP basis (which qualify
a value, e.g. dispensing time used as administration time) are kept. Code that decides or
validates still reads the full case, not this view."""

DROP_KEYS = frozenset({
    "source_table", "source_ref", "source_field", "time_column",
    "availability_basis", "included_at_checkpoint", "included_at_t1",
    "event_time", "available_time", "excluded_post_checkpoint_event_counts",
    "excluded_post_t1_event_counts", "excluded_post_checkpoint_results", "excluded_post_t1_results",
})


# Inside a provenance block only a qualification that changes what a value means is kept
# (e.g. a dispensing time standing in for an administration time).
KEEP_IN_PROVENANCE = frozenset({"source_qualification"})


def prompt_view(value):
    if isinstance(value, dict):
        out = {}
        for k, v in value.items():
            if k in DROP_KEYS:
                continue
            if k == "provenance" and isinstance(v, dict):
                kept = {q: v[q] for q in KEEP_IN_PROVENANCE if q in v}
                if kept:
                    out[k] = kept
                continue
            out[k] = prompt_view(v)
        return out
    if isinstance(value, list):
        return [prompt_view(v) for v in value]
    return value
