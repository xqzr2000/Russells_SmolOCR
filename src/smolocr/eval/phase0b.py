"""Opt-in Phase 0B wrapper diagnostic v1. Never applied by the baseline evaluator."""

import re

_HTML = re.compile(r"\s*```html\n(<table\b.*?</table>)\n```\s*", re.S)
_OTSL = re.compile(r"\s*(<otsl>.*?</otsl>)<end_of_utterance>\s*", re.S)
_FORMULA = re.compile(
    r"\s*<formula><loc_0><loc_0><loc_500><loc_500>(.+?)</formula><end_of_utterance>\s*",
    re.S,
)


def unwrap_v1(model_key: str, task: str, raw: str) -> str:
    """Remove one observed wrapper. Leave ambiguous output for strict evaluation."""
    if model_key == "qwen3_5_0_8b" and task == "table":
        match = _HTML.fullmatch(raw)
        if match and raw.count("```") == 2 and raw.count("<table") == raw.count("</table>") == 1:
            return match[1]
    if model_key != "smoldocling_256m_crop" or raw.count("<end_of_utterance>") != 1:
        return raw
    if task == "table":
        match = _OTSL.fullmatch(raw)
        if match and raw.count("<otsl>") == raw.count("</otsl>") == 1:
            return match[1]
    if task == "formula":
        match = _FORMULA.fullmatch(raw)
        if match and match[1].strip() and not re.search(r"</?[a-zA-Z_][\w-]*>", match[1]):
            return match[1]
    return raw
