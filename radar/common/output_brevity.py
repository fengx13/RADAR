"""PY-181: shared length rule for free-text fields in every agent reply (fewer output tokens).

Free text was about two thirds of the output in the X-1 probe (median 17-25 words per finding or
reason). Output tokens cost 5x input tokens. The rule only shortens wording; answers, fields,
citations and validation are unchanged."""

RULE = (
    "\n\nKeep every free-text field short and factual: a patient finding at most 12 words "
    "(values with units, no restated question); an implication, alternative explanation, "
    "condition or reason detail at most 15 words; each missing-information item at most 8 words. "
    "Do not paraphrase a quoted statement."
)
