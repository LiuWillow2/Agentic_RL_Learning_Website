from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class ValidCitation:
    chunk_id: str
    source_id: str
    citation_raw: str
    resolved: bool
    manifest_ok: bool


@dataclass(frozen=True)
class InvalidCitation:
    citation_raw: str
    reason: str


def _safe_int(s: str) -> int | None:
    try:
        return int(s)
    except Exception:
        return None


def _source_id_from_chunk_id(chunk_id: str) -> str | None:
    # Expected: <source_id>_chunk_<NNN>
    m = re.match(r"^([a-z_]+_\d{4})_chunk_\d+$", chunk_id)
    if not m:
        return None
    return m.group(1)


def _normalize_chunk_id(source_id: str, chunk_num: int) -> str:
    return f"{source_id}_chunk_{chunk_num:03d}"


def parse_citations(
    answer_text: str | None,
    *,
    chunk_map: dict[str, dict] | None = None,
    manifest_map: dict[str, dict] | None = None,
) -> dict[str, list]:
    """
    Fault-tolerant citation parsing. Never raises.

    Returns:
      {
        "valid": [ValidCitation, ...],
        "invalid": [InvalidCitation, ...],
      }
    """
    try:
        text = answer_text or ""
        chunk_map = chunk_map or {}
        manifest_map = manifest_map or {}

        seen_chunk_ids: set[str] = set()
        valid: list[ValidCitation] = []
        invalid: list[InvalidCitation] = []

        # 1) Full chunk_id occurrences anywhere.
        for m in re.finditer(r"([a-z_]+_\d{4}_chunk_\d+)", text):
            chunk_id = m.group(1)
            if chunk_id in seen_chunk_ids:
                continue
            seen_chunk_ids.add(chunk_id)
            source_id = _source_id_from_chunk_id(chunk_id) or "unknown"
            resolved = chunk_id in chunk_map if chunk_map else False
            manifest_ok = (source_id in manifest_map) if manifest_map else False

            if resolved or not chunk_map:
                valid.append(
                    ValidCitation(
                        chunk_id=chunk_id,
                        source_id=source_id,
                        citation_raw=chunk_id,
                        resolved=resolved,
                        manifest_ok=manifest_ok,
                    )
                )
            else:
                invalid.append(
                    InvalidCitation(
                        citation_raw=chunk_id,
                        reason="chunk_id_not_found",
                    )
                )

        # 2) Typed patterns: source_id: X, chunk_id: N
        for source_id, chunk_num_str in re.findall(
            r"source_id\s*:\s*([a-z_]+_\d{4})\s*,?\s*chunk_id\s*:\s*(\d+)",
            text,
            flags=re.IGNORECASE,
        ):
            n = _safe_int(chunk_num_str)
            if n is None:
                invalid.append(
                    InvalidCitation(
                        citation_raw=f"source_id:{source_id},chunk_id:{chunk_num_str}",
                        reason="unparseable_chunk_num",
                    )
                )
                continue
            chunk_id = _normalize_chunk_id(source_id, n)
            if chunk_id in seen_chunk_ids:
                continue
            seen_chunk_ids.add(chunk_id)

            resolved = chunk_id in chunk_map if chunk_map else False
            manifest_ok = (source_id in manifest_map) if manifest_map else False
            if resolved or not chunk_map:
                valid.append(
                    ValidCitation(
                        chunk_id=chunk_id,
                        source_id=source_id,
                        citation_raw=f"source_id:{source_id},chunk_id:{n}",
                        resolved=resolved,
                        manifest_ok=manifest_ok,
                    )
                )
            else:
                invalid.append(
                    InvalidCitation(
                        citation_raw=f"({source_id}, chunk_id:{n})",
                        reason="chunk_id_not_found",
                    )
                )

        # 3) Parenthetical short patterns like (sid, chunk 7) or (sid chunk_7)
        for source_id, chunk_num_str in re.findall(
            r"\(\s*([a-z_]+_\d{4})\s*,?\s*(?:chunk|chunk_)\s*(\d+)\s*\)",
            text,
            flags=re.IGNORECASE,
        ):
            n = _safe_int(chunk_num_str)
            if n is None:
                continue
            chunk_id = _normalize_chunk_id(source_id, n)
            if chunk_id in seen_chunk_ids:
                continue
            seen_chunk_ids.add(chunk_id)

            resolved = chunk_id in chunk_map if chunk_map else False
            manifest_ok = (source_id in manifest_map) if manifest_map else False
            if resolved or not chunk_map:
                valid.append(
                    ValidCitation(
                        chunk_id=chunk_id,
                        source_id=source_id,
                        citation_raw=f"({source_id}, chunk {n})",
                        resolved=resolved,
                        manifest_ok=manifest_ok,
                    )
                )
            else:
                invalid.append(
                    InvalidCitation(
                        citation_raw=f"({source_id}, chunk {n})",
                        reason="chunk_id_not_found",
                    )
                )

        # If we do have chunk_map but found no valid citations, it's still OK:
        # the UI can show an empty valid list and rely on judge-based trust.
        return {"valid": valid, "invalid": invalid}
    except Exception as e:
        # Hard guarantee: never throw from citation parsing.
        return {
            "valid": [],
            "invalid": [InvalidCitation(citation_raw="", reason=f"parser_error:{e}")],
        }

