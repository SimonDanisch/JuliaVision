"""Select test jobs from the changed paths and the monorepo's Julia projects."""

import json
import os
from pathlib import Path
import subprocess
import tomllib


def tracked_packages():
    with Path("Project.toml").open("rb") as project:
        sources = tomllib.load(project)["sources"]
    packages = {}
    for name, source in sources.items():
        if "path" in source:
            directory = Path(source["path"])
            with (directory / "Project.toml").open("rb") as project:
                packages[name] = (directory, tomllib.load(project))
    return packages


def affected(packages, paths):
    """Walk reverse dependencies, including Julia extensions and test extras."""
    selected = set()
    for path in map(Path, paths):
        owners = {name for name, (directory, _) in packages.items() if path.is_relative_to(directory)}
        if owners:
            selected.update(owners)
        elif path.parts[0] != "docs" and path.name not in {"README.md", "LICENSE", ".gitignore"}:
            # Workflow, project, and shared tooling changes can affect every suite.
            return set(packages)

    while True:
        dependents = {
            name
            for name, (_, project) in packages.items()
            if selected.intersection(
                project.get("deps", {}).keys()
                | project.get("weakdeps", {}).keys()
                | set(project.get("targets", {}).get("test", []))
            )
        }
        if dependents <= selected:
            return selected
        selected.update(dependents)


def changed_paths(event_name, event):
    if event_name == "pull_request":
        pr = event["pull_request"]
        base, head = pr["base"]["sha"], pr["head"]["sha"]
        revisions = [f"{base}...{head}"]
    elif event_name == "push":
        base, head = event["before"], event["after"]
        revisions = [base, head]
    else:
        return None

    # Keep both paths of renames so the old package also receives coverage.
    diff = subprocess.run(
        ["git", "diff", "--name-only", "--no-renames", "-z", *revisions, "--"],
        capture_output=True,
        check=False,
    )
    if diff.returncode:
        print("Could not compare commits. Running every suite.")
        return None
    return [os.fsdecode(path) for path in diff.stdout.split(b"\0") if path]


def main():
    packages = tracked_packages()
    testable = {name for name, (path, _) in packages.items() if (path / "test/runtests.jl").is_file()}
    event_name = os.environ["GITHUB_EVENT_NAME"]
    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
    requested = (event.get("inputs") or {}).get("package", "").strip()
    if event_name == "workflow_dispatch" and requested:
        if requested not in testable:
            raise SystemExit(f"No test suite for {requested!r}")
        selected = {requested}
    else:
        paths = changed_paths(event_name, event)
        selected = testable if paths is None else affected(packages, paths) & testable

    print("Selected test suites:", ", ".join(sorted(selected)) or "none")
    with open(os.environ["GITHUB_OUTPUT"], "a") as output:
        print("packages=" + json.dumps(sorted(selected)), file=output)


if __name__ == "__main__":
    main()
