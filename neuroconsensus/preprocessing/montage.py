from __future__ import annotations

import re
from collections import defaultdict

# Common intracranial channel namespaces include plain contacts (A1), zero-padded contacts (A01),
# and referential export names such as ``EEG LG 01-Ref``.  We preserve the original source name
# verbatim and parse only the terminal contact number/reference suffix needed to determine shaft
# adjacency.  Arbitrary names without a terminal contact number are not guessed.
_CONTACT = re.compile(
    r"^(?P<prefix>.*?)(?P<number>\d+)(?P<suffix>\s*(?:[-_]\s*)?REF)?$",
    flags=re.IGNORECASE,
)


def _contact_identity(name: str) -> tuple[str, int, str] | None:
    value = str(name).strip()
    match = _CONTACT.match(value)
    if not match:
        return None
    prefix = match.group("prefix").strip()
    # A numeric-only channel label has no defensible shaft identity, so never pair it automatically.
    if not prefix:
        return None
    suffix = "REF" if match.group("suffix") else ""
    return prefix.casefold(), int(match.group("number")), suffix


def longitudinal_bipolar_pairs(channel_names: list[str]) -> list[tuple[str, str, str]]:
    """Return ``(bipolar_name, anode, cathode)`` without crossing shaft prefixes or gaps.

    Source channel names are retained exactly.  The parser accepts common ``-Ref`` export suffixes
    only to recover adjacency; it never rewrites the raw channel namespace or fabricates contacts.
    """
    shafts: dict[tuple[str, str], list[tuple[int, str]]] = defaultdict(list)
    seen_source_names: set[str] = set()
    for name in channel_names:
        source_name = str(name)
        if source_name in seen_source_names:
            # Duplicate source channel names are ambiguous and must be handled upstream.
            continue
        seen_source_names.add(source_name)
        identity = _contact_identity(source_name)
        if identity is None:
            continue
        prefix, number, suffix = identity
        shafts[(prefix, suffix)].append((number, source_name))
    pairs: list[tuple[str, str, str]] = []
    for _, contacts in sorted(shafts.items(), key=lambda item: item[0]):
        contacts.sort(key=lambda item: (item[0], item[1]))
        for (n1, a), (n2, b) in zip(contacts, contacts[1:], strict=False):
            if n2 == n1 + 1:
                pairs.append((f"{a}-{b}", a, b))
    return pairs
