"""Character-level, comment-preserving YAML edit helpers for the
config-writing commands: node lookup in a
``yaml.compose()``d tree, offset arithmetic, the right-to-left splice, and
the atomic text write."""

from __future__ import annotations

import os
import shutil
import tempfile

import yaml

#: default level-matching tolerance (MeV) for the update-par-* commands
LEVEL_TOL = 1e-3


class TargetExistsError(FileExistsError):
    """Raised by the config-writing commands (e.g.
    :func:`mrmpy.azure2.import_azure2_project`) when the output exists and
    overwrite/``force`` is not set."""


def write_text_atomic(path, text):
    """Write ``text`` to ``path`` via a same-directory temp file +
    ``os.replace``; an existing ``path`` is first copied to ``<path>.bak``."""
    path = os.fspath(path)
    d = os.path.dirname(os.path.abspath(path))
    if os.path.exists(path):
        shutil.copy2(path, path + ".bak")
    fd, tmp = tempfile.mkstemp(dir=d, prefix=".tmp_", suffix=".yaml")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(text)
        # mkstemp creates 0600: keep the target's mode (or the umask default)
        if os.path.exists(path):
            shutil.copymode(path, tmp)
        else:
            umask = os.umask(0)
            os.umask(umask)
            os.chmod(tmp, 0o666 & ~umask)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def _child(mapping, key):
    """Value node for ``key`` in a compose()d MappingNode, or None."""
    if not isinstance(mapping, yaml.MappingNode):
        return None
    for k, v in mapping.value:
        if k.value == key:
            return v
    return None


def _child_kv(mapping, key):
    """``(key_node, value_node)`` for ``key`` in a MappingNode, or
    ``(None, None)``."""
    if not isinstance(mapping, yaml.MappingNode):
        return None, None
    for k, v in mapping.value:
        if k.value == key:
            return k, v
    return None, None


def _span(node):
    """(start, end) character offsets of a node in the source."""
    return node.start_mark.index, node.end_mark.index


def _line_start(text, index):
    """Character offset of the start of the line containing ``index``."""
    return text.rfind("\n", 0, index) + 1


def _indent_of(text, index):
    """Leading whitespace of the line containing ``index``."""
    start = _line_start(text, index)
    line = text[start:text.index("\n", start) if "\n" in text[start:]
                else len(text)]
    return line[:len(line) - len(line.lstrip(" "))]


def apply_edits(text, edits):
    """Apply ``(start, end, replacement)`` edits right-to-left so earlier
    offsets stay valid.  Overlapping pure deletions (adjacent trailing keys
    of one flow mapping) are merged into their union first."""
    merged = []
    for start, end, repl in sorted(edits, key=lambda e: e[:2]):
        if merged and not repl and not merged[-1][2] and start < merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]), "")
        else:
            merged.append((start, end, repl))
    for start, end, repl in reversed(merged):
        text = text[:start] + repl + text[end:]
    return text
