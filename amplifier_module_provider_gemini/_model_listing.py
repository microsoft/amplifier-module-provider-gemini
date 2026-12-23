"""Provider-local selectors over authentic records, never inference policy.

Common include/exclude/hide_dated semantics follow OpenAI PR141 at 38b7b26.
Gemini adds explicit chat_only/latest_per_tier policy; {} disables both.
"""

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from fnmatch import fnmatchcase
from typing import Any


# Only understood ordinary chat names participate in version recommendations.
# Unknown families/suffixes remain accessible through explicit/unfiltered lists.
_FAMILY = re.compile(
    r"^(?P<scope>publishers/google/models/)?gemini-"
    r"(?P<major>\d+)(?:\.(?P<minor>\d+))?-"
    r"(?P<tier>flash-lite|flash|pro)"
    r"(?P<preview>-(?:preview|exp))?"
    r"(?P<stamp>-(?:\d{4}-\d{2}-\d{2}|\d{2}-\d{4}|\d{2}-\d{2}|\d{3}))?$",
    re.IGNORECASE,
)
_RECOGNIZED_CHAT_FAMILY = re.compile(
    r"^(?P<scope>publishers/google/models/)?gemini-"
    r"(?P<major>\d+)(?:\.(?P<minor>\d+))?-"
    r"(?P<tier>flash-lite|flash|pro|neon|hydrogen|carbon|argon)"
    r"(?P<preview>-(?:preview|exp))?"
    r"(?P<stamp>-(?:\d{4}-\d{2}-\d{2}|\d{2}-\d{4}|\d{2}-\d{2}|\d{3}))?$",
    re.IGNORECASE,
)
_MEDIA = re.compile(r"(?:^|[-/])(?:image|video|audio|tts|embedding|imagen|veo)(?:[-/]|$)", re.I)
_CHAT_METHODS = frozenset({"generateContent", "streamGenerateContent"})
_SCOPE_PREFIX = re.compile(r"^publishers/google/models/", re.IGNORECASE)
_FLASH_LITE_TIER = re.compile(r"^gemini-(?:.+-)?flash-lite(?:$|[-/])", re.IGNORECASE)
_FLASH_TIER = re.compile(r"^gemini-(?:.+-)?flash(?:$|[-/])", re.IGNORECASE)
_FAST_ELEMENT_TIER = re.compile(r"^gemini-4-hydrogen(?:$|[-/])", re.IGNORECASE)
_GLOB_META = ("*", "?", "[")
_VERSION_PREFIX = re.compile(
    r"^gemini-(?P<major>\d+)(?:\.(?P<minor>\d+))?(?:-|$)",
    re.IGNORECASE,
)
_PREVIEW_TOKEN = re.compile(r"(?:^|-)(?:preview|exp)(?:$|-)", re.IGNORECASE)
_RELEASE_PARTS = re.compile(
    r"^(?P<base>.+?)"
    r"(?P<preview>-(?:preview|exp))?"
    r"(?P<stamp>-(?:\d{4}-\d{2}-\d{2}|\d{2}-\d{4}|\d{2}-\d{2}|\d{3}))?$",
    re.IGNORECASE,
)


def is_model_pattern(model_id: str) -> bool:
    """Return True when ``model_id`` contains glob wildcard characters."""
    return isinstance(model_id, str) and any(ch in model_id for ch in _GLOB_META)


def is_chat_eligible_record(record: Mapping[str, Any]) -> bool:
    """Return True when an API model record is eligible for chat pattern matching."""
    model_id = record.get("id")
    if not isinstance(model_id, str) or not model_id:
        return False
    if _MEDIA.search(model_id):
        return False
    methods = record.get("generation_methods")
    if methods is not None:
        return bool(_CHAT_METHODS.intersection(methods))
    return _RECOGNIZED_CHAT_FAMILY.fullmatch(model_id) is not None


def chat_eligible_model_ids(records: Iterable[Mapping[str, Any]]) -> tuple[str, ...]:
    """Extract unique chat-eligible model IDs from raw API discovery records."""
    seen: set[str] = set()
    eligible: list[str] = []
    for record in records:
        if not is_chat_eligible_record(record):
            continue
        model_id = record["id"]
        if model_id not in seen:
            seen.add(model_id)
            eligible.append(model_id)
    return tuple(eligible)


def tier_capabilities(record: Mapping[str, Any]) -> tuple[str, ...]:
    """Return provider-known speed/cost capability tags for a Gemini chat model.

    Tags only recognized Gemini fast/economy chat tiers:
    - Flash-Lite models (e.g. ``gemini-3.5-flash-lite``, ``gemini-2.5-flash-lite``):
      ``("fast", "cheap")``
    - Flash models (e.g. ``gemini-3.8-flash``, ``gemini-3.5-flash``,
      ``gemini-2.5-flash``, ``gemini-3-flash-preview``) and ``gemini-4-hydrogen``
      (Gemini 4's Flash-priced fast tier): ``("fast",)``

    Media/embedding models, records whose ``generation_methods`` explicitly omit
    chat generation, Pro/flagship models, and unrecognized names return ``()``.
    """
    model_id = record["id"]
    if _MEDIA.search(model_id):
        return ()
    methods = record.get("generation_methods")
    if methods is not None and not _CHAT_METHODS.intersection(methods):
        return ()
    bare_id = _SCOPE_PREFIX.sub("", model_id)
    if _FLASH_LITE_TIER.match(bare_id):
        return ("fast", "cheap")
    if _FLASH_TIER.match(bare_id) or _FAST_ELEMENT_TIER.match(bare_id):
        return ("fast",)
    return ()


def _family(model_id: str):
    return _FAMILY.fullmatch(model_id)


def _chat(record: dict[str, Any]) -> bool:
    if _MEDIA.search(record["id"]):
        return False
    methods = record.get("generation_methods")
    if methods is not None:
        return bool(_CHAT_METHODS.intersection(methods))
    # Vertex publisher metadata may omit generation methods. A recognized
    # ordinary chat name is eligible, but does NOT manufacture capabilities.
    return _family(record["id"]) is not None


def _stamp_key(stamp: str) -> tuple[int, ...]:
    parts = tuple(int(part) for part in stamp.lstrip("-").split("-")) if stamp else ()
    if len(parts) == 2 and parts[1] >= 1000:  # MM-YYYY
        return parts[1], parts[0]
    return parts


def _latest(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str], list[tuple[dict, Any]]] = {}
    selected = []
    for record in records:
        match = _family(record["id"])
        if match:
            key = (match["scope"] or "").casefold(), match["tier"].casefold()
            groups.setdefault(key, []).append((record, match))
        elif _CHAT_METHODS.intersection(
            record.get("generation_methods") or ()
        ):
            selected.append(record)

    for group in groups.values():
        def version(pair):
            match = pair[1]
            return int(match["major"]), int(match["minor"] or 0)

        def winner(items):
            newest = max(map(version, items))
            items = [pair for pair in items if version(pair) == newest]
            # Prefer an alias only within the SAME release channel/version.
            aliases = [pair for pair in items if not pair[1]["stamp"]]
            return max(aliases or items, key=lambda pair: (
                _stamp_key(pair[1]["stamp"] or ""), pair[0]["id"],
            ))

        stable = [pair for pair in group if not pair[1]["preview"]]
        preview = [pair for pair in group if pair[1]["preview"]]
        current = winner(stable) if stable else None
        if current:
            selected.append(current[0])
        if preview:
            newer = winner(preview)
            # Same-version previews are not evidence of a newer release.
            if current is None or version(newer) > version(current):
                selected.append(newer[0])
    return selected


def _parse_release_parts(bare_id: str) -> tuple[str, str, str]:
    """Split a bare Gemini model ID into ``(base, preview_suffix, stamp_suffix)``."""
    match = _RELEASE_PARTS.fullmatch(bare_id)
    if not match:
        return bare_id, "", ""
    return match["base"], match["preview"] or "", match["stamp"] or ""


def _matches_model_pattern(candidate: str, pattern: str) -> bool:
    """Match ``candidate`` against glob ``pattern``.

    Strips an optional ``publishers/google/models/`` Vertex AI prefix unless
    ``pattern`` itself includes that prefix, and matches optional trailing
    preview/exp and date/number stamp suffixes cleanly so family tracks such as
    ``gemini-*-pro`` or ``gemini-*-flash`` match dated/preview variants while
    excluding distinct sub-tiers (e.g. ``-flash-lite`` never matches
    ``gemini-*-flash``).
    """
    pat_lower = pattern.lower()
    if _SCOPE_PREFIX.match(pattern):
        scope_match = _SCOPE_PREFIX.match(candidate)
        if not scope_match:
            return False
        scope = scope_match.group(0).lower()
        bare = candidate[scope_match.end():]
    else:
        scope = ""
        bare = _SCOPE_PREFIX.sub("", candidate)
    bare_lower = bare.lower()
    if fnmatchcase(scope + bare_lower, pat_lower):
        return True
    base, preview, stamp = _parse_release_parts(bare_lower)
    if stamp and fnmatchcase(scope + base + preview, pat_lower):
        return True
    if (preview or stamp) and fnmatchcase(scope + base, pat_lower):
        return True
    return False


def _pattern_match_rank(model_id: str) -> tuple[Any, ...]:
    """Deterministic ranking key for Gemini glob pattern matches.

    Priority order:
      1. highest ``(major, minor)`` numeric version (versioned over unversioned)
      2. stable over preview/exp (``-preview``, ``-exp``)
      3. undated alias over dated/numbered stamp
         (``-YYYY-MM-DD``, ``-MM-YYYY``, ``-MM-DD``, ``-NNN``)
      4. highest stamp key, then deterministic tie-breaker
    """
    bare_id = _SCOPE_PREFIX.sub("", model_id)
    version_match = _VERSION_PREFIX.match(bare_id)
    if version_match:
        has_version = True
        version = (int(version_match["major"]), int(version_match["minor"] or 0))
    else:
        has_version = False
        version = (-1, -1)
    _base, _preview, stamp = _parse_release_parts(bare_id)
    is_stable = _PREVIEW_TOKEN.search(bare_id) is None
    is_undated = not stamp
    stamp_key = _stamp_key(stamp)
    return (
        has_version,
        version,
        is_stable,
        is_undated,
        stamp_key,
        -len(bare_id),
        -len(model_id),
        model_id,
    )


def resolve_model_pattern(
    pattern: str, available_models: Sequence[str]
) -> str | None:
    """Select the highest-ranked chat-eligible concrete model ID matching glob ``pattern``."""
    if not isinstance(pattern, str) or not pattern:
        return None
    matches = [
        candidate
        for candidate in available_models
        if isinstance(candidate, str)
        and candidate
        and not is_model_pattern(candidate)
        and not _MEDIA.search(candidate)
        and _matches_model_pattern(candidate, pattern)
    ]
    if not matches:
        return None
    return max(matches, key=_pattern_match_rank)


@dataclass(frozen=True)
class ModelFilters:
    """Immutable policy snapshot, including every recommendation rule."""

    include: tuple[str, ...] = ("*",)
    exclude: tuple[str, ...] = ()
    hide_dated: bool = False
    chat_only: bool = False
    latest_per_tier: bool = False

    @classmethod
    def parse(cls, value: Mapping[str, object]) -> "ModelFilters":
        if not isinstance(value, Mapping):
            raise TypeError("model filters must be a mapping")
        if set(value) - {"include", "exclude", "hide_dated", "chat_only", "latest_per_tier"}:
            raise ValueError("unknown model filter key")

        def patterns(key: str, default: tuple[str, ...]) -> tuple[str, ...]:
            raw = value.get(key, default)
            if not isinstance(raw, (list, tuple)) or any(
                not isinstance(pattern, str) or not pattern.strip() for pattern in raw
            ):
                raise ValueError(f"model filters {key} must be a list of nonblank strings")
            return tuple(raw)

        flags = []
        for key in ("hide_dated", "chat_only", "latest_per_tier"):
            flag = value.get(key, False)
            if not isinstance(flag, bool):
                raise TypeError(f"model filters {key} must be a boolean")
            flags.append(flag)
        return cls(patterns("include", ("*",)), patterns("exclude", ()), *flags)

    def select(self, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        selected = {
            record["id"]: record for record in records
            if any(fnmatchcase(record["id"].casefold(), p.casefold()) for p in self.include)
            and not any(fnmatchcase(record["id"].casefold(), p.casefold()) for p in self.exclude)
            and (not self.chat_only or _chat(record))
        }
        if self.hide_dated:
            aliases = {model_id.casefold() for model_id in selected}
            selected = {
                model_id: record for model_id, record in selected.items()
                if not (
                    (match := re.search(r"-\d{4}-\d{2}-\d{2}$", model_id))
                    and model_id[:match.start()].casefold() in aliases
                )
            }
        records = list(selected.values())
        if self.latest_per_tier:
            records = _latest(records)
        return sorted(records, key=lambda record: record["id"])

    def as_dict(self) -> dict:
        return {
            "include": list(self.include), "exclude": list(self.exclude),
            "hide_dated": self.hide_dated, "chat_only": self.chat_only,
            "latest_per_tier": self.latest_per_tier,
        }


DEFAULT_FILTERS = ModelFilters(hide_dated=True, chat_only=True, latest_per_tier=True)


def selector_schema() -> dict:
    return {
        "type": "object", "additionalProperties": False,
        "properties": {
            "include": {
                "type": "array", "items": {"type": "string", "minLength": 1},
                "default": ["*"],
                "description": "Case-insensitive, OS-independent fnmatch patterns; [] includes none.",
            },
            "exclude": {
                "type": "array", "items": {"type": "string", "minLength": 1},
                "default": [], "description": "Case-insensitive fnmatch; exclusion wins.",
            },
            "hide_dated": {
                "type": "boolean", "default": False,
                "description": "Hide YYYY-MM-DD suffixes only when the selected undated alias exists.",
            },
            "chat_only": {
                "type": "boolean", "default": False,
                "description": "Require chat generation methods, or a recognized ordinary chat name when methods are absent; omit media-only names.",
            },
            "latest_per_tier": {
                "type": "boolean", "default": False,
                "description": "Latest numeric Gemini Pro/Flash/Flash-Lite per resource scope, plus a strictly newer preview; alias before matching snapshot. Other API-discovered models remain when chat generation is advertised.",
            },
        },
    }
