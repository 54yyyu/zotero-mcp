"""The context-cost numbers the docs quote stay true as both sides change.

The README and docs/cli.md say the skill puts far less in context than the
MCP tool surface before it is used, and still clearly less once its body
loads (with the full reference read, the two cost about the same). Both sides
drift: tools get added, the skill gets longer. These cap each side a little
above its measured size and assert the relationship with enough margin to
catch real growth.

Run `python scripts/measure_context_cost.py` for the current numbers.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("tiktoken")

REPO = Path(__file__).resolve().parent.parent
GENERATOR = REPO / "scripts" / "measure_context_cost.py"


@pytest.fixture(scope="module")
def report():
    """Measure in a subprocess.

    Comparing toolset profiles requires re-importing the package under
    different environment variables, which means evicting it from sys.modules.
    Doing that inside the test process leaves every other test module holding
    a stale reference -- their monkeypatches then land on modules nothing
    uses. A subprocess makes that structurally impossible rather than
    something to remember.
    """
    result = subprocess.run(
        [sys.executable, str(GENERATOR), "--json"],
        capture_output=True, text=True, cwd=REPO, timeout=300,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


@pytest.fixture(scope="module")
def default_profile(report):
    return next(r for r in report["mcp"] if r["profile"].startswith("(unset"))


class TestMeasurementIsReal:
    def test_profiles_differ(self, report):
        """If every profile reports the same surface, the measurement is
        reading the *registered* tools rather than the *enabled* ones, and the
        whole comparison is meaningless. This caught exactly that."""
        totals = {r["profile"]: r["tokens"] for r in report["mcp"]}
        assert len(set(totals.values())) == len(totals), (
            f"toolset profiles should differ in cost, got {totals}"
        )

    def test_profiles_are_ordered_as_their_names_imply(self, report):
        by_profile = {r["profile"]: r for r in report["mcp"]}
        core_only = by_profile["none"]["tokens"]
        default = next(v for k, v in by_profile.items() if k.startswith("(unset"))["tokens"]
        everything = by_profile["all"]["tokens"]
        assert core_only < default < everything

    def test_tool_counts_are_plausible(self, default_profile):
        assert 20 < default_profile["tools"] < 80

    def test_cost_includes_parameter_schemas(self, default_profile):
        """Descriptions alone would understate the surface by a wide margin --
        the JSON schemas are most of what goes over the wire."""
        heaviest = max(default_profile["per_tool"].values())
        assert heaviest > 200, "per-tool cost looks like descriptions only"


class TestTheClaim:
    def test_skill_frontmatter_is_a_rounding_error_next_to_the_tool_surface(
        self, report, default_profile
    ):
        """This is the headline: until the skill fires, the CLI route puts
        almost nothing in context."""
        frontmatter = report["skill"]["frontmatter"]
        assert frontmatter * 50 < default_profile["tokens"], (
            f"skill frontmatter ({frontmatter}) should be under 1/50th of "
            f"the MCP default surface ({default_profile['tokens']})"
        )

    def test_the_whole_skill_costs_under_half_the_tool_surface(
        self, report, default_profile
    ):
        """The docs say the loaded skill is still clearly smaller than the
        surface (about 2.6x). Under half keeps that true with a real margin."""
        skill_total = report["skill"]["skill_total"]
        assert skill_total * 2 < default_profile["tokens"], (
            f"skill with body ({skill_total}) should be under half the MCP "
            f"default surface ({default_profile['tokens']})"
        )

    # Not asserted: skill + full command reference against the default
    # surface. With the reference read the two cost about the same (8,312
    # against 7,891 when this was written) and the docs say so. The reference
    # is read only when the skill body sends the agent there, and making the
    # tool surface smaller must not fail the build.


class TestReportShape:
    def test_json_report_carries_what_the_docs_quote(self, report):
        c = report["comparison"]
        for key in ("mcp_default_always_loaded", "cli_always_loaded",
                    "cli_after_skill_fires", "cli_worst_case_with_reference"):
            assert isinstance(c[key], int) and c[key] > 0

    def test_encoding_is_recorded(self, report):
        """A token count without its tokenizer is not a measurement."""
        assert report["encoding"]


#: Ceilings on the tool surface each profile sends on every request
#: (name + description + input schema + output schema, cl100k_base), measured
#: with the ``[semantic]`` extra installed; a base install lists fewer tools
#: and lands lower. Set a little above the measured value so wording tweaks
#: pass but growth fails. If a change legitimately needs more, raise the
#: number here and say why in the PR: that is a choice, not an accident.
#: Headroom when last raised (#919): default 7,891 measured (9 tokens left),
#: none 6,648 (102), all 11,147 (3). A new default tool will not fit.
SURFACE_CEILINGS = {
    "(unset - default)": 7_900,
    "none": 6_750,
    "all": 11_150,
}

#: Ceilings on the skill, same rule as above. Measured 98 (frontmatter, in
#: context always) and 2,991 (frontmatter + body, once the skill fires). The
#: full reference is not capped: it is generated from the CLI's argument parser.
SKILL_CEILINGS = {
    "frontmatter": 110,
    "skill_total": 3_100,
}


class TestSurfaceCeiling:
    @pytest.mark.parametrize("profile", sorted(SURFACE_CEILINGS))
    def test_profile_stays_under_its_ceiling(self, report, profile):
        row = next(r for r in report["mcp"] if r["profile"] == profile)
        ceiling = SURFACE_CEILINGS[profile]
        top = ", ".join(f"{n} {t}" for n, t in list(row["per_tool"].items())[:5])
        assert row["tokens"] <= ceiling, (
            f"{profile}: tool surface is {row['tokens']} tokens, over its "
            f"{ceiling} ceiling. Heaviest tools: {top}. Trim before raising it."
        )


class TestSkillCeiling:
    @pytest.mark.parametrize("part", sorted(SKILL_CEILINGS))
    def test_skill_stays_under_its_ceiling(self, report, part):
        tokens = report["skill"][part]
        ceiling = SKILL_CEILINGS[part]
        assert tokens <= ceiling, (
            f"skill {part} is {tokens} tokens, over its {ceiling} ceiling. "
            f"Trim before raising it."
        )
