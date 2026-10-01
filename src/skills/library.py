"""Progressive-disclosure skill documents (``SKILL.md``).

This is a **different concept** from :class:`src.plugins.skills.base.SkillPlugin`.
A ``SkillPlugin`` is an action-oriented Python object (create a calendar
event, send mail) that the LLM invokes directly.  A *skill document* is a
Markdown file under ``skills/<name>/SKILL.md`` holding instructions the
model follows in a second LLM phase.  The two coexist; see
``docs/ARCHITECTURE.md``.

On-disk layout follows the GitHub Copilot / Claude Code convention, but
resolved relative to CoraCortex's own configuration::

    skills/<name>/SKILL.md

The root list is configurable (``skill_docs.roots`` in ``app.yaml``), so
``config/skills`` can be added as a second root if preferred.  Roots are
scanned in order and the first root wins on a duplicate name.

A ``SKILL.md`` file has YAML frontmatter followed by instructions::

    ---
    name: calculator
    description: Calculate arithmetic using the calculate tool.
    ---

    # Calculator

    For every result, call `calculate` before answering.

Progressive disclosure
----------------------
Discovery reads **only** the frontmatter, never the body.  The routing
phase receives a metadata-only catalog; the full instructions are fetched
on demand through the ``load_skill`` tool.  Keeping instructions out of the
catalog is what makes this work — see
:meth:`SkillLibrary.catalog_prompt`.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

# Skill names are used as tool arguments and looked up in a dict.  Restrict
# them to a conservative charset so a caller-supplied name can never be used
# to traverse the filesystem.
_VALID_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")

_FRONTMATTER_FENCE = "---"


@dataclass(frozen=True)
class SkillDoc:
    """One discovered skill document."""

    name: str
    description: str
    instructions: str
    path: Path
    # Opt-in for per-skill memory.  When True this skill gets a companion
    # prose file under data/skill_memory/ that is injected alongside the
    # instructions and refreshed by the reflection pass.  Default False
    # so a stateless skill (calculator, format-response) pays neither the
    # prompt tokens nor the reflection cost.
    memory: bool = False

    def to_dict(self) -> dict[str, str]:
        # The catalog surface: metadata only.  This deliberately drops
        # BOTH ``memory`` (machine-local state that must not travel with a
        # portable SKILL.md) and ``instructions`` (the skill body — leaking
        # it here would defeat progressive disclosure, since the routing
        # phase must choose a skill before paying to load one).
        # tests/test_skills_library.py asserts bodies never appear in the
        # catalog; ``get(name)`` is how you read the instructions.
        return {
            "name": self.name,
            "description": self.description,
        }


# Frontmatter values that mean "yes".  Anything else — including a typo —
# leaves the flag False, so a malformed opt-in never silently enables a
# feature the author did not ask for.
_TRUTHY = frozenset({"true", "yes", "1"})


def _parse_frontmatter(text: str) -> tuple[dict[str, str], str]:
    """Split ``text`` into (frontmatter dict, body).

    Frontmatter is the block between the first two ``---`` fences.  Only
    flat ``key: value`` pairs are supported — skill frontmatter is
    intentionally minimal (name + description).
    """
    lines = text.splitlines()
    if not lines or lines[0].strip() != _FRONTMATTER_FENCE:
        raise ValueError("SKILL.md must start with '---' frontmatter")

    try:
        closing = next(
            i for i, line in enumerate(lines[1:], start=1)
            if line.strip() == _FRONTMATTER_FENCE
        )
    except StopIteration:
        raise ValueError("SKILL.md frontmatter is not closed with '---'") from None

    meta: dict[str, str] = {}
    for line in lines[1:closing]:
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        key, sep, value = line.partition(":")
        if not sep:
            continue
        meta[key.strip()] = value.strip().strip('"').strip("'")

    body = "\n".join(lines[closing + 1:]).strip()
    return meta, body


class SkillLibrary:
    """Discovers and serves ``SKILL.md`` documents from one or more roots.

    Usage::

        library = SkillLibrary.discover([Path("./skills")])
        library.names              # ("calculator", "format-response")
        library.catalog_prompt()   # metadata only — no instructions
        doc = library.get("calculator")

    Pass ``exclude_from_routing`` to withhold names from the routing catalog
    while keeping them loadable::

        library = SkillLibrary.discover(
            [Path("./skills")], exclude_from_routing=["calculator"]
        )
        library.routable_names     # catalog menu, minus "calculator"
        library.get("calculator")  # still works
    """

    def __init__(
        self,
        docs: dict[str, SkillDoc],
        exclude_from_routing: Iterable[str] = (),
    ):
        self._docs = dict(docs)
        # Skills withheld from the ROUTING catalog.  They remain fully
        # discoverable and loadable through ``load_skill`` — exclusion only
        # removes them from the menu the routing model chooses from, so the
        # probe cannot spend a call selecting one whose instructions merely
        # restate its tool description.  A typo in this list is warned about
        # at startup rather than silently ignored, because a silently
        # ineffective exclusion looks exactly like a working one.
        self._excluded = frozenset(exclude_from_routing or ())

    # -- discovery ---------------------------------------------------------

    @classmethod
    def discover(
        cls,
        roots: list[Path] | tuple[Path, ...],
        exclude_from_routing: Iterable[str] = (),
    ) -> "SkillLibrary":
        """Scan each root for ``*/SKILL.md``.

        Roots are scanned in order and the **first** root wins on a
        duplicate name, so an earlier root overrides a later one.

        A file with malformed frontmatter or a name that disagrees with its
        directory is skipped with a warning rather than aborting discovery —
        one bad file must not disable every other skill.

        ``exclude_from_routing`` withholds those names from the routing
        catalog only; see :meth:`__init__`.
        """
        docs: dict[str, SkillDoc] = {}
        for root in roots:
            root = Path(root)
            if not root.is_dir():
                logger.debug("[skilldocs] Root does not exist: %s", root)
                continue
            for skill_dir in sorted(p for p in root.iterdir() if p.is_dir()):
                manifest = skill_dir / "SKILL.md"
                if not manifest.is_file():
                    continue
                try:
                    doc = _load_skill_doc(skill_dir, manifest)
                except (ValueError, OSError) as exc:
                    logger.warning(
                        "[skilldocs] Skipping %s: %s", manifest, exc
                    )
                    continue
                if doc.name in docs:
                    logger.debug(
                        "[skilldocs] %r already defined in an earlier root; "
                        "keeping the earlier one (%s)",
                        doc.name, docs[doc.name].path,
                    )
                    continue
                docs[doc.name] = doc
                logger.debug("[skilldocs] Loaded %r from %s", doc.name, manifest)
        library = cls(docs, exclude_from_routing)
        library._warn_on_unknown_exclusions()
        return library

    def _warn_on_unknown_exclusions(self) -> None:
        """Flag exclusion names that match no discovered skill.

        An unmatched entry means a typo or a stale config.  It is harmless
        but almost certainly wrong, and a silently ignored exclusion list
        reads exactly like a working one — the same failure shape as a
        misspelled tool in a route deny-list.
        """
        unknown = sorted(
            n for n in self._excluded if n not in self._docs
        )
        if unknown:
            logger.warning(
                "[skilldocs] exclude_from_routing names no known skill: %s "
                "(known: %s)",
                ", ".join(repr(n) for n in unknown),
                ", ".join(self.names) or "(none)",
            )

    # -- accessors ---------------------------------------------------------

    @property
    def names(self) -> tuple[str, ...]:
        """Discovered skill names, sorted."""
        return tuple(sorted(self._docs))

    @property
    def routable_names(self) -> tuple[str, ...]:
        """Names offered to the routing phase, sorted."""
        return tuple(n for n in self.names if n not in self._excluded)

    @property
    def excluded_names(self) -> tuple[str, ...]:
        """Names withheld from routing, sorted."""
        return tuple(sorted(self._excluded))

    def get(self, name: str) -> SkillDoc:
        """Return a skill document by name.

        Raises ``KeyError`` for an unknown name.  The name is validated
        against a strict charset *and* looked up in the discovered map — the
        filesystem is never touched with a caller-supplied name, so path
        traversal such as ``"../calculator"`` cannot escape.
        """
        if not isinstance(name, str) or not _VALID_NAME.match(name):
            raise KeyError(f"Invalid skill name: {name!r}")
        try:
            return self._docs[name]
        except KeyError:
            raise KeyError(
                f"Unknown skill: {name!r}. Available: {', '.join(self.names) or '(none)'}"
            ) from None

    def catalog_prompt(self) -> str:
        """Render the **metadata-only** catalog for the routing phase.

        Includes names and descriptions but deliberately **excludes**
        instruction bodies — that is the progressive-disclosure property.
        Full instructions are retrieved on demand via ``load_skill``.

        Names in ``exclude_from_routing`` are omitted here and only here:
        they stay loadable, they just never appear on the menu.
        """
        routable = self.routable_names
        if not routable:
            return "(no skills available)"
        lines = ["Available skills:"]
        for name in routable:
            lines.append(f"- {name}: {self._docs[name].description}")
        return "\n".join(lines)

    def __len__(self) -> int:
        return len(self._docs)

    def __contains__(self, name: object) -> bool:
        return isinstance(name, str) and name in self._docs

    def __repr__(self) -> str:
        return f"SkillLibrary({list(self.names)!r})"


def _load_skill_doc(skill_dir: Path, manifest: Path) -> SkillDoc:
    """Parse one ``SKILL.md``.  Raises ``ValueError`` on malformed input."""
    text = manifest.read_text(encoding="utf-8")
    meta, body = _parse_frontmatter(text)

    name = meta.get("name", "")
    description = meta.get("description", "")

    if not name:
        raise ValueError("frontmatter is missing 'name'")
    if not description:
        raise ValueError("frontmatter is missing 'description'")
    if not _VALID_NAME.match(name):
        raise ValueError(f"invalid skill name {name!r}")
    if name != skill_dir.name:
        # A mismatch makes routing ambiguous — the model sees the
        # description but calls a name the loader will not find.
        raise ValueError(
            f"frontmatter name {name!r} does not match directory {skill_dir.name!r}"
        )
    if not body:
        raise ValueError("SKILL.md has no instruction body")

    return SkillDoc(
        name=name,
        description=description,
        instructions=body,
        path=manifest,
        memory=meta.get("memory", "").strip().lower() in _TRUTHY,
    )
