from semver import sort_versions


def test_numeric_and_prerelease() -> None:
    assert sort_versions(["1.10.0", "1.2.0", "1.2.0-alpha.1"]) == [
        "1.2.0-alpha.1",
        "1.2.0",
        "1.10.0",
    ]
