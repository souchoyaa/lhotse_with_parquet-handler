"""
Reverse of :mod:`lhotse.shar.writers.parquet`: converts Parquet files produced by
:class:`~lhotse.shar.writers.parquet.SharParquetConverter` back to Lhotse Shar
JSONL shards (``cuts.*.jsonl.gz``).
"""

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import pyarrow.parquet as pq

from lhotse.parallel import parallel_map
from lhotse.serialization import SequentialJsonlWriter
from semester_project.lhotse.lhotse.shar.writers.parquet_save import _NESTED
from lhotse.utils import Pathlike

# Metadata key written by SharParquetConverter
_LIST_MAX_LENS_KEY = b"lhotse_shar_list_max_lens"


# ---------------------------------------------------------------------------
# Low-level helpers
# ---------------------------------------------------------------------------


def _maybe_decode_json_list(val: Any) -> Any:
    """Decode a JSON-encoded primitive list back to a Python list."""
    if isinstance(val, str):
        try:
            decoded = json.loads(val)
            if isinstance(decoded, list):
                return decoded
        except (json.JSONDecodeError, ValueError):
            pass
    return val


def _place(
    obj: dict,
    rel_path: str,
    val: Any,
    parent_full_path: str,
    list_paths: Set[str],
) -> None:
    """
    Place *val* at *rel_path* (dot-notation, may contain ``[n]`` indices) inside
    *obj*.  *parent_full_path* is the full path from the cut root to *obj*, used
    for looking up *list_paths*.

    Rules
    -----
    * ``key[n]`` in a path segment → explicit list index; create/extend the list.
    * ``key`` where ``<parent_full_path>.key`` is in *list_paths* → implicit
      index 0 (the list existed but max_len was 1, so the index was omitted by
      the writer).
    * Otherwise → treat as a nested dict key.
    """
    parts = re.split(r"\.", rel_path)
    current = obj
    current_full = parent_full_path

    for part in parts[:-1]:
        m_idx = re.fullmatch(r"(\w+)\[(\d+)\]", part)
        if m_idx:
            key, idx = m_idx.group(1), int(m_idx.group(2))
            full_key = f"{current_full}.{key}"
            if key not in current:
                current[key] = []
            lst = current[key]
            while len(lst) <= idx:
                lst.append({})
            current = lst[idx]
            current_full = full_key
        else:
            full_key = f"{current_full}.{part}"
            if full_key in list_paths:
                # Implicit index 0: the list was compressed because max_len == 1
                if part not in current:
                    current[part] = [{}]
                elif not isinstance(current[part], list):
                    current[part] = [current[part]]
                if not current[part]:
                    current[part] = [{}]
                current = current[part][0]
            else:
                if part not in current:
                    current[part] = {}
                current = current[part]
            current_full = full_key

    last = parts[-1]
    m_idx = re.fullmatch(r"(\w+)\[(\d+)\]", last)
    if m_idx:
        key, idx = m_idx.group(1), int(m_idx.group(2))
        if key not in current:
            current[key] = []
        lst = current[key]
        while len(lst) <= idx:
            lst.append(None)
        lst[idx] = _maybe_decode_json_list(val)
    else:
        current[last] = _maybe_decode_json_list(val)


def _reconstruct_nested(
    cols_and_vals: Dict[str, Any],
    top: str,
    list_paths: Set[str],
) -> Any:
    """
    Rebuild the nested structure for one top-level field (*top* ∈ ``_NESTED``)
    from the flat ``{column_name: value}`` dict *cols_and_vals*.

    ``supervisions`` is always a list; the others are dicts.
    Returns ``None`` when all values are ``None`` (field absent on this cut).
    """
    if all(v is None for v in cols_and_vals.values()):
        return None

    if top == "supervisions":
        # ------------------------------------------------------------------ #
        # Build list from either explicit indices (``supervisions[n].x``) or  #
        # an implicit single-item form (``supervisions.x`` when max_len == 1) #
        # ------------------------------------------------------------------ #
        has_index = any(re.match(r"supervisions\[\d+\]", k) for k in cols_and_vals)

        if has_index:
            indexed: Dict[int, dict] = {}
            for col, val in cols_and_vals.items():
                if val is None:
                    continue
                m = re.match(r"supervisions\[(\d+)\](\.(.+))?$", col)
                if m:
                    idx = int(m.group(1))
                    rest = m.group(3) or ""
                    if idx not in indexed:
                        indexed[idx] = {}
                    if rest:
                        _place(indexed[idx], rest, val, f"supervisions[{idx}]", list_paths)
            return [indexed[i] for i in sorted(indexed)] if indexed else None
        else:
            # Single supervision, stored without index
            item: dict = {}
            prefix = f"{top}."
            for col, val in cols_and_vals.items():
                if val is None:
                    continue
                rest = col[len(prefix):]
                _place(item, rest, val, top, list_paths)
            return [item] if item else None

    else:
        # recording / features / custom → dict
        obj: dict = {}
        prefix = f"{top}."
        for col, val in cols_and_vals.items():
            if val is None:
                continue
            rest = col[len(prefix):]
            _place(obj, rest, val, top, list_paths)
        return obj if obj else None


def _row_to_cut(
    row: Dict[str, Any],
    nested_col_names: List[str],
    list_paths: Set[str],
) -> dict:
    """Reconstruct a cut dict from a flat parquet row."""
    cut: dict = {}

    # ---- scalar base fields ----
    for field in ("id", "start", "duration", "type"):
        val = row.get(field)
        if val is not None:
            cut[field] = val

    channel = row.get("channel")
    if channel is not None:
        try:
            cut["channel"] = json.loads(channel)
        except (json.JSONDecodeError, ValueError):
            cut["channel"] = channel

    # ---- nested fields ----
    grouped: Dict[str, Dict[str, Any]] = {top: {} for top in _NESTED}
    for col in nested_col_names:
        top = re.split(r"[\.\[]", col)[0]
        if top in _NESTED:
            grouped[top][col] = row.get(col)

    for top in _NESTED:
        col_vals = grouped[top]
        if not col_vals:
            continue
        result = _reconstruct_nested(col_vals, top, list_paths)
        if result is not None and result != {} and result != []:
            cut[top] = result

    return cut


# ---------------------------------------------------------------------------
# File-level converter
# ---------------------------------------------------------------------------


def _convert_parquet_file(input_path: Path, output_path: Path) -> None:
    """Convert a single ``cuts.*.parquet`` shard to ``cuts.*.jsonl.gz``."""
    table = pq.read_table(input_path)

    # Recover list_paths from embedded metadata (written by SharParquetConverter)
    meta = table.schema.metadata or {}
    raw = meta.get(_LIST_MAX_LENS_KEY, b"{}")
    list_max_lens: Dict[str, int] = json.loads(raw)
    list_paths: Set[str] = set(list_max_lens.keys())

    schema_names = table.schema.names
    nested_col_names = [
        n for n in schema_names if re.split(r"[\.\[]", n)[0] in _NESTED
    ]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with SequentialJsonlWriter(output_path) as writer:
        for batch in table.to_batches():
            batch_dict = batch.to_pydict()
            n_rows = batch.num_rows
            for i in range(n_rows):
                row = {col: batch_dict[col][i] for col in schema_names}
                cut = _row_to_cut(row, nested_col_names, list_paths)
                writer.write(cut)


# ---------------------------------------------------------------------------
# Public converter class
# ---------------------------------------------------------------------------


class ParquetToSharConverter:
    """
    Converts Parquet files produced by
    :class:`~lhotse.shar.writers.parquet.SharParquetConverter` back to Lhotse
    Shar JSONL shards (``cuts.*.jsonl.gz``).

    Each ``cuts.*.parquet`` file is converted to a matching
    ``cuts.*.jsonl.gz`` file, mirroring the subdirectory structure.  Nested
    columns (``supervisions.*``, ``recording.*``, ``features.*``,
    ``custom.*``) are reconstructed into their original nested JSON form.
    List-type fields are recovered correctly when the Parquet was produced by
    :class:`~lhotse.shar.writers.parquet.SharParquetConverter` (which embeds
    ``list_max_lens`` in the schema metadata).  For files written without that
    metadata, list detection falls back to explicit ``[n]`` indices in column
    names.

    Example usage::

        ParquetToSharConverter(
            "path/to/parquet",
            "path/to/shar_output",
        ).convert()

    :param input_dir: Directory containing ``cuts.*.parquet`` files
        (searched recursively).
    :param output_dir: Output directory; subfolder structure is mirrored from
        *input_dir*.
    :param num_jobs: Number of parallel worker processes for shard conversion.
    """

    def __init__(
        self,
        input_dir: Pathlike,
        output_dir: Pathlike,
        num_jobs: int = 1,
    ) -> None:
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.num_jobs = num_jobs

    def convert(self) -> None:
        """Walk *input_dir* and convert every ``cuts.*.parquet`` to JSONL."""
        input_paths = sorted(self.input_dir.rglob("cuts.*.parquet"))
        if not input_paths:
            return

        output_paths: List[Path] = []
        for p in input_paths:
            rel = p.relative_to(self.input_dir)
            # cuts.000000.parquet → cuts.000000.jsonl.gz
            # Use rel.stem (strips only ".parquet") to preserve the shard number
            out = self.output_dir / rel.parent / (rel.stem + ".jsonl.gz")
            output_paths.append(out)

        if self.num_jobs > 1:
            # parallel_map requires consuming the generator
            list(
                parallel_map(
                    _convert_parquet_file,
                    input_paths,
                    output_paths,
                    num_jobs=self.num_jobs,
                )
            )
        else:
            for inp, out in zip(input_paths, output_paths):
                _convert_parquet_file(inp, out)
