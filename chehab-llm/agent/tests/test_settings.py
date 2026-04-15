from pathlib import Path

from chehab_agent.settings import DEFAULT_MODEL, Settings


def test_defaults_are_sensible():
    s = Settings()
    assert s.model == DEFAULT_MODEL or s.model.startswith("anthropic:")
    assert s.workspace_root.exists(), f"Expected discoverable workspace, got {s.workspace_root}"
    assert (s.workspace_root / "mcp").is_dir()
    assert (s.workspace_root / "benchmarks").is_dir()


def test_absolute_path_helpers():
    s = Settings(workspace_root=Path("/tmp/chehab_fake"), build_dir=Path("build"), egraphs_dir=Path("egraphs"))
    assert s.absolute_build_dir() == Path("/tmp/chehab_fake/build")
    assert s.absolute_egraphs_dir() == Path("/tmp/chehab_fake/egraphs")


def test_absolute_build_dir_respects_absolute_input():
    s = Settings(workspace_root=Path("/tmp/chehab_fake"), build_dir=Path("/opt/build"))
    assert s.absolute_build_dir() == Path("/opt/build")
