"""Offline tests for the SkillDoc library (SKILL.md discovery/lookup)."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from src.skills.library import SkillLibrary


REAL_SKILLS = Path("skills")


def _write(root: Path, dir_name: str, front_name: str, body: str = "Do the thing.") -> Path:
    d = root / dir_name
    d.mkdir(parents=True, exist_ok=True)
    (d / "SKILL.md").write_text(
        f"---\nname: {front_name}\ndescription: A test skill.\n---\n\n{body}",
        encoding="utf-8",
    )
    return d


class TestDiscovery:
    def test_discovers_real_sample_skills(self):
        library = SkillLibrary.discover([REAL_SKILLS])
        assert library.names == (
            "calculator", "currency", "format-response", "weather",
        )
        assert len(library) == 4

    def test_catalog_contains_metadata_but_not_instructions(self):
        """Progressive disclosure: the catalog must NOT leak instructions."""
        library = SkillLibrary.discover([REAL_SKILLS])
        catalog = library.catalog_prompt()
        assert "calculator:" in catalog
        assert "format-response:" in catalog
        # Sentinels that appear only in the skill BODIES, never in the
        # frontmatter description — so finding them would mean the catalog
        # is leaking instructions.
        assert "do not do the arithmetic in your head" not in catalog
        assert "No Markdown fence" not in catalog
        # The description itself SHOULD be present.
        assert "exact arithmetic result" in catalog

    def test_catalog_reports_empty_library(self):
        assert SkillLibrary({}).catalog_prompt() == "(no skills available)"

    def test_missing_root_is_ignored(self):
        library = SkillLibrary.discover([Path("./does-not-exist-xyz")])
        assert library.names == ()

    def test_dir_without_manifest_is_ignored(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "empty-dir").mkdir()
            library = SkillLibrary.discover([Path(tmp)])
            assert library.names == ()

    def test_earlier_root_wins_on_duplicate(self):
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            _write(Path(a), "dup", "dup", body="FROM ROOT A")
            _write(Path(b), "dup", "dup", body="FROM ROOT B")
            library = SkillLibrary.discover([Path(a), Path(b)])
            assert library.names == ("dup",)
            assert library.get("dup").instructions == "FROM ROOT A"


class TestLookup:
    def test_get_returns_full_instructions(self):
        library = SkillLibrary.discover([REAL_SKILLS])
        doc = library.get("calculator")
        assert doc.name == "calculator"
        assert "`calculate`" in doc.instructions
        assert doc.path.name == "SKILL.md"

    def test_unknown_name_raises_keyerror(self):
        library = SkillLibrary.discover([REAL_SKILLS])
        with pytest.raises(KeyError):
            library.get("no-such-skill")

    @pytest.mark.parametrize(
        "bad", ["../calculator", "..", "a/b", "calc/../x", "", "x" * 5 + "/"]
    )
    def test_rejects_traversal_and_malformed_names(self, bad):
        library = SkillLibrary.discover([REAL_SKILLS])
        with pytest.raises(KeyError):
            library.get(bad)

    def test_rejects_non_string_name(self):
        library = SkillLibrary.discover([REAL_SKILLS])
        with pytest.raises(KeyError):
            library.get(None)

    def test_contains_protocol(self):
        library = SkillLibrary.discover([REAL_SKILLS])
        assert "calculator" in library
        assert "nope" not in library
        assert 42 not in library


class TestValidation:
    def test_name_mismatch_with_directory_is_rejected(self):
        """The loader rejects a mismatch; discovery then skips the file.

        Discovery deliberately warns-and-skips rather than raising so one
        bad skill cannot disable every other skill.
        """
        from src.skills.library import _load_skill_doc

        with tempfile.TemporaryDirectory() as tmp:
            d = _write(Path(tmp), "wrong-name", "another-name")
            with pytest.raises(ValueError, match="does not match directory"):
                _load_skill_doc(d, d / "SKILL.md")

            # Through discover(), it is simply absent.
            assert SkillLibrary.discover([Path(tmp)]).names == ()

    def test_one_malformed_skill_does_not_abort_discovery(self):
        """A bad file is skipped, not fatal to the whole scan."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(root, "good-one", "good-one")
            _write(root, "bad-one", "MISMATCHED-NAME")
            library = SkillLibrary.discover([root])
            assert library.names == ("good-one",)

    @pytest.mark.parametrize(
        "content",
        [
            "no frontmatter at all",
            "---\nname: x\ndescription: y\n",  # unterminated
            "---\ndescription: y\n---\n\nbody",  # missing name
            "---\nname: x\n---\n\nbody",  # missing description
            "---\nname: x\ndescription: y\n---\n",  # empty body
        ],
    )
    def test_malformed_manifests_are_skipped(self, content):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            d = root / "some-skill"
            d.mkdir()
            (d / "SKILL.md").write_text(content, encoding="utf-8")
            library = SkillLibrary.discover([root])
            assert library.names == ()

    def test_quoted_frontmatter_values_are_stripped(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "quoted"
            d.mkdir()
            (d / "SKILL.md").write_text(
                '---\nname: "quoted"\ndescription: \'Quoted description.\'\n---\n\nBody.',
                encoding="utf-8",
            )
            library = SkillLibrary.discover([Path(tmp)])
            assert library.names == ("quoted",)
            assert library.get("quoted").description == "Quoted description."


class TestExcludeFromRouting:
    """`exclude_from_routing` withholds a skill from the ROUTING menu only.

    The distinction that matters: an excluded skill is still discovered and
    still loadable via `load_skill`.  Exclusion removes it from the choice
    the routing model is offered so the probe does not spend a call
    selecting a body that merely restates its own tool description.
    """

    def test_no_exclusion_means_everything_is_routable(self):
        """Default behaviour — nothing is withheld unless configured."""
        library = SkillLibrary.discover([REAL_SKILLS])
        assert library.routable_names == library.names
        assert library.excluded_names == ()

    def test_excluded_name_is_absent_from_catalog_but_still_loadable(self):
        library = SkillLibrary.discover(
            [REAL_SKILLS],
            exclude_from_routing=["calculator", "currency", "weather"],
        )
        assert library.routable_names == ("format-response",)
        catalog = library.catalog_prompt()
        assert "format-response:" in catalog
        assert "calculator:" not in catalog
        assert "currency:" not in catalog
        assert "weather:" not in catalog
        # Still fully available to load_skill.
        assert library.get("calculator").name == "calculator"
        assert "`calculate`" in library.get("calculator").instructions

    def test_excluded_skill_stays_in_names(self):
        """Discovery is unchanged — exclusion is a routing concern only."""
        library = SkillLibrary.discover(
            [REAL_SKILLS], exclude_from_routing=["calculator"]
        )
        assert len(library) == 4
        assert "calculator" in library
        assert library.names == (
            "calculator", "currency", "format-response", "weather",
        )

    def test_excluding_everything_yields_empty_menu(self):
        library = SkillLibrary.discover(
            [REAL_SKILLS],
            exclude_from_routing=[
                "calculator", "currency", "weather", "format-response",
            ],
        )
        assert library.routable_names == ()
        assert library.catalog_prompt() == "(no skills available)"
        # Still loadable by name.
        assert library.get("weather").name == "weather"

    def test_catalog_still_hides_instructions_when_filtering(self):
        """Exclusion must not become a channel for leaking skill bodies."""
        library = SkillLibrary.discover(
            [REAL_SKILLS], exclude_from_routing=["currency", "weather"]
        )
        catalog = library.catalog_prompt()
        assert "exact arithmetic result" in catalog
        assert "do not do the arithmetic in your head" not in catalog
        assert "reference rates, not real-time" not in catalog

    def test_unknown_exclusion_is_warned_not_silently_ignored(self,
                                                              caplog):
        """A typo must be visible.

        Same failure shape as a misspelled tool in a route deny-list: the
        list looks like it is working while doing nothing.
        """
        with caplog.at_level("WARNING"):
            library = SkillLibrary.discover(
                [REAL_SKILLS], exclude_from_routing=["calc"]
            )
        assert "no known skill" in caplog.text
        assert "'calc'" in caplog.text
        # The typo matched nothing, so nothing was withheld.
        assert library.routable_names == library.names

    def test_empty_and_none_exclusions_are_tolerated(self):
        for value in ((), [], None, ""):
            library = SkillLibrary.discover(
                [REAL_SKILLS], exclude_from_routing=value
            )
            assert library.routable_names == library.names

    def test_direct_construction_accepts_exclusions(self):
        """`SkillLibrary({...}, ...)` is used directly by tests."""
        with tempfile.TemporaryDirectory() as tmp:
            _write(Path(tmp), "alpha", "alpha")
            _write(Path(tmp), "beta", "beta")
            root = Path(tmp)
            docs = {
                n: SkillLibrary.discover([root]).get(n) for n in ("alpha", "beta")
            }
            library = SkillLibrary(docs, ["alpha"])
            assert library.routable_names == ("beta",)
            assert library.get("alpha").name == "alpha"
