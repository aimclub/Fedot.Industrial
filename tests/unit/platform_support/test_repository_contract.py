"""Prevent metadata, dependency resolution, build and CI entrypoints drifting apart."""

import ast
import json
from pathlib import Path
import shlex

from packaging.markers import Marker
from packaging.requirements import Requirement
import yaml

from tools.distribution_check import expected_resources, tomllib
from tools.platform_support import parse_project, render_requirements, verify_project
from tools.platform_support.loading import load_compatibility


ROOT = Path(__file__).resolve().parents[3]
NEURAL = "packages/industrial-neural"
FORECASTING = "packages/industrial-forecasting"


def project_metadata():
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def workflow(name):
    # BaseLoader preserves the YAML key "on" instead of YAML 1.1's boolean coercion.
    return yaml.load((ROOT / ".github/workflows" / name).read_text(encoding="utf-8"), Loader=yaml.BaseLoader)


def workflow_commands(steps):
    return "\n".join(step.get("run", "") for step in steps)


def cache_dependency_paths(steps):
    setup = next(step for step in steps if step.get("uses") == "actions/setup-python@v5")
    return set(setup["with"]["cache-dependency-path"].splitlines())


def test_repository_metadata_export_and_policy_are_coherent():
    parsed = parse_project(project_metadata())
    policy = load_compatibility()
    assert parsed.ok and policy.ok
    texts = {
        profile.name: (ROOT / profile.requirements_file).read_text(encoding="utf-8")
        for profile in policy.value.profiles
    }
    assert all(texts[profile.name] == render_requirements(parsed.value, profile)
               for profile in policy.value.profiles)
    assert verify_project(parsed.value, policy.value, texts) == ()


def test_build_metadata_has_no_second_source():
    raw = project_metadata()
    assert "poetry" not in raw.get("tool", {})
    assert raw["build-system"]["build-backend"] == "setuptools.build_meta"
    tree = ast.parse((ROOT / "setup.py").read_text(encoding="utf-8"))
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)]
    assert len(calls) == 1 and calls[0].func.id == "setup"
    assert calls[0].args == [] and calls[0].keywords == []
    version_assignment = next(
        node for node in ast.parse((ROOT / "fedot_ind/__init__.py").read_text()).body
        if
        isinstance(node, ast.Assign) and
        any(isinstance(target, ast.Name) and target.id == "__version__" for target in node.targets))
    assert ast.literal_eval(version_assignment.value) == raw["project"]["version"]


def test_only_runtime_packages_and_declared_resources_are_distributed():
    setuptools = project_metadata()["tool"]["setuptools"]
    assert setuptools["packages"]["find"]["include"] == ["fedot_ind", "fedot_ind.*"]
    assert setuptools["include-package-data"] is False
    paths = expected_resources(ROOT, project_metadata())
    assert len(paths) >= 5
    assert "fedot_ind/integration/fedot/extensions/catalog.json" in paths
    assert "fedot_ind/core/operation/transformation/representation/statistical/batch_defaults.json" in paths
    assert all(path.startswith("fedot_ind/") for path in paths)
    assert not any("examples/" in path or "artifacts/" in path for path in paths)


def test_neural_is_a_workspace_distribution_with_an_independent_runtime():
    root = project_metadata()
    neural = tomllib.loads((ROOT / NEURAL / "pyproject.toml").read_text(encoding="utf-8"))
    project = neural["project"]
    assert project["name"] == "industrial-neural"
    assert project["requires-python"] == root["project"]["requires-python"]
    requirements = {Requirement(value).name: Requirement(value) for value in root["project"]["dependencies"]}
    assert str(requirements["industrial-neural"].specifier) == f"=={project['version']}"
    assert {Requirement(value).name for value in project["dependencies"]} == {"numpy", "torch"}
    assert all(Requirement(value) == requirements[Requirement(value).name] for value in project["dependencies"])
    assert set(root["tool"]["uv"]["workspace"]["members"]) == {NEURAL, FORECASTING}
    assert root["tool"]["uv"]["sources"]["industrial-neural"] == {"workspace": True}
    assert not (ROOT / "fedot_ind/neural").exists()
    assert not (ROOT / NEURAL / "src/fedot_ind/__init__.py").exists()


def test_forecasting_base_only_requires_numpy_and_neural_is_an_extra():
    root = project_metadata()
    project = tomllib.loads((ROOT / FORECASTING / "pyproject.toml").read_text("utf-8"))["project"]
    assert project["requires-python"] == root["project"]["requires-python"]
    main = {Requirement(value).name: Requirement(value) for value in root["project"]["dependencies"]}
    assert set(map(Requirement, project["dependencies"])) == {main["numpy"]}
    assert set(map(Requirement, project["optional-dependencies"]["neural"])) == {main["industrial-neural"]}
    assert main["industrial-forecasting"].extras == {"neural"}
    assert str(main["industrial-forecasting"].specifier) == f"=={project['version']}"
    assert root["tool"]["uv"]["sources"]["industrial-forecasting"] == {"workspace": True}


def test_dev_notebook_and_incompatible_research_dependencies_do_not_leak_into_runtime():
    project = project_metadata()["project"]
    runtime_names = {Requirement(value).name.lower() for value in project["dependencies"]}
    assert runtime_names.isdisjoint({"pytest-cov", "build", "uv", "jupyter", "nbconvert", "ipykernel",
                                     "pycaputo", "pymittagleffler", "ripserplusplus"})
    assert {Requirement(value).name.lower()
            for value in project["optional-dependencies"]["dev"]} >= {"pytest", "pytest-cov", "uv"}
    assert {Requirement(value).name.lower()
            for value in project["optional-dependencies"]["notebooks"]} == {"jupyter", "nbconvert", "ipykernel"}


def test_dependency_lock_is_an_ignored_local_artifact():
    ignored = {
        line.strip()
        for line in (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }
    assert "uv.lock" in ignored


def test_install_matrix_and_python312_audit_are_distinct():
    jobs = workflow("platform_checks.yml")["jobs"]
    matrix = jobs["install"]["strategy"]["matrix"]
    assert matrix["python"] == ["3.10", "3.11"]
    assert set(matrix["os"]) == {"ubuntu-latest", "windows-latest"}
    assert "python312-audit" in jobs
    assert jobs["python312-audit"]["needs"] == "build"
    install_steps = jobs["install"]["steps"]
    install_commands = workflow_commands(install_steps)
    assert cache_dependency_paths(install_steps) == {"pyproject.toml", "requirements.txt"}
    assert install_commands.index("uv lock --python") < install_commands.index("uv export --frozen --extra dev")
    assert "--frozen" in install_commands and "pip check" in install_commands
    assert "uv export --frozen --extra dev" in install_commands
    assert "--no-emit-workspace" in install_commands
    assert "dist/neural/*.whl dist/forecasting/*.whl dist/*.whl" in install_commands
    assert "python -I tools/runtime_smoke.py --json" in install_commands
    assert "poetry" not in install_commands
    integration = jobs["fedot-integration"]
    assert integration["strategy"]["matrix"]["python"] == ["3.10", "3.11"]
    integration_steps = integration["steps"]
    integration_commands = workflow_commands(integration_steps)
    assert cache_dependency_paths(integration_steps) == {"pyproject.toml", "requirements.txt"}
    assert integration_commands.index("uv lock --python") < integration_commands.index(
        "uv export --frozen --extra dev")
    assert "uv export --frozen --extra dev" in integration_commands
    assert "--no-emit-workspace" in integration_commands
    assert "dist/neural/*.whl dist/forecasting/*.whl dist/*.whl" in integration_commands
    assert "environment --json" in integration_commands
    assert "tests/unit/integration/fedot" in integration_commands


def test_unit_and_integration_install_same_ephemeral_resolution():
    for name in ("poetry_unit_test.yml", "integration_tests.yml"):
        steps = workflow(name)["jobs"]["test"]["steps"]
        commands = workflow_commands(steps)
        assert cache_dependency_paths(steps) == {"pyproject.toml", "requirements.txt"}
        assert commands.index("uv lock --python") < commands.index("uv export --frozen --extra dev")
        assert "uv export --frozen --extra dev" in commands
        assert "--no-emit-workspace" in commands
        assert f"pip install --no-deps -e . -e {NEURAL} -e {FORECASTING}" in commands
        assert "poetry " not in commands and "pip check" in commands


def test_native_training_jobs_prepare_audited_compatibility_before_pytest():
    for name, job in (("poetry_unit_test.yml", "test"), ("integration_tests.yml", "test"),
                      ("platform_checks.yml", "fedot-integration")):
        steps = workflow(name)["jobs"][job]["steps"]
        compatibility = [i for i, step in enumerate(steps) if step.get("uses") == "./.github/actions/fedot-compat"]
        assert len(compatibility) == 1
        first_test = next(i for i, step in enumerate(steps) if "pytest" in step.get("run", ""))
        assert compatibility[0] < first_test
    # The installed-package smoke remains independent of the compatibility source profile.
    install = workflow("platform_checks.yml")["jobs"]["install"]["steps"]
    assert not any(step.get("uses") == "./.github/actions/fedot-compat" for step in install)
    assert "python -I tools/runtime_smoke.py" in workflow_commands(install)


def test_compatibility_action_is_explicit_pinned_and_does_not_reinstall_fedot():
    path = ROOT / ".github/actions/fedot-compat/action.yml"
    action = yaml.load(path.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)
    assert action["runs"]["using"] == "composite"
    commands = workflow_commands(action["runs"]["steps"])
    assert "load_bundle().base_revision" in commands
    assert "distribution('fedot').read_text('direct_url.json')" in commands
    assert "if actual != expected:" in commands
    assert 'test ! -e "$FEDOT_COMPAT_ROOT"' in commands
    assert 'fetch --depth=1 origin "$base"' in commands
    assert "--execute" in commands and "--audit" in commands
    assert "PYTHONPATH=" in commands and "$GITHUB_ENV" in commands
    assert "pip install" not in commands and "site-packages" not in commands
    bundle = json.loads((ROOT / "fedot_ind/integration/fedot/compat/manifest.json").read_text(encoding="utf-8"))
    current = next(profile for profile in load_compatibility().value.profiles if profile.name == "current")
    assert bundle["base_revision"] == current.sha


def test_preinstalled_cpu_versions_satisfy_the_project_requirements():
    project = {Requirement(item).name: Requirement(item) for item in project_metadata()["project"]["dependencies"]}
    checked = 0
    for name in ("poetry_unit_test.yml", "integration_tests.yml", "platform_checks.yml"):
        for job_name, job in workflow(name)["jobs"].items():
            for line in workflow_commands(job.get("steps", [])).splitlines():
                if "https://download.pytorch.org/whl/cpu" not in line:
                    continue
                pins = [Requirement(token) for token in shlex.split(line)
                        if token.startswith(("torch==", "torchvision=="))]
                expected = {"torch"} if job_name == "neural-standalone" else {"torch", "torchvision"}
                assert {pin.name for pin in pins} == expected
                for pin in pins:
                    spec, = pin.specifier
                    assert spec.operator == "==" and spec.version in project[pin.name].specifier
                checked += 1
    assert checked == 6


def test_neural_standalone_job_only_installs_its_wheel_in_a_fresh_venv():
    job = workflow("platform_checks.yml")["jobs"]["neural-standalone"]
    assert job["needs"] == "build"
    assert job["strategy"]["matrix"]["python"] == ["3.10", "3.11"]
    commands = workflow_commands(job["steps"])
    assert "python -m venv" in commands
    assert "pip install --upgrade pip" in commands
    assert "pip install --no-deps --index-url" in commands
    assert "pip install dist/neural/*.whl" in commands
    assert "pip check" in commands
    assert "python -I " in commands and "--standalone" in commands
    assert "pip install dist/*.whl" not in commands and "uv export" not in commands


def test_forecasting_standalone_checks_base_and_extra_separately():
    jobs = workflow("platform_checks.yml")["jobs"]
    base = jobs["forecasting-standalone"]
    commands = workflow_commands(base["steps"])
    assert base["strategy"]["matrix"]["python"] == ["3.10", "3.11"]
    assert "python -m venv" in commands and "pip install dist/forecasting/*.whl" in commands
    assert "pip check" in commands and "--standalone" in commands
    assert "[neural]" not in commands and "dist/neural/" not in commands
    extra_commands = workflow_commands(jobs["neural-standalone"]["steps"])
    assert '[neural]' in extra_commands and '--standalone --neural' in extra_commands
    assert extra_commands.index("cpu_resume.py") < extra_commands.index("[neural]")


def test_candidate_build_is_isolated_and_not_optional(tmp_path):
    from tools.platform_support.stage_candidate import stage_candidate

    source = tmp_path / "candidate"
    before = (ROOT / "pyproject.toml").read_bytes()
    stage_candidate(source)
    assert (ROOT / "pyproject.toml").read_bytes() == before
    staged = (source / "pyproject.toml").read_text(encoding="utf-8")
    policy = load_compatibility().value
    assert policy.profile("candidate").requirement_url in staged
    assert policy.current.requirement_url not in staged
    job = workflow("platform_checks.yml")["jobs"]["fedot-candidate"]
    assert not job.get("continue-on-error")
    assert set(job["strategy"]["matrix"]["os"]) == {"ubuntu-latest", "windows-latest"}
    assert set(job["strategy"]["matrix"]["python"]) == {"3.10", "3.11"}
    assert not any("fedot-compat" in step.get("uses", "") for step in job["steps"])


def test_contract_matrix_resolves_only_supported_python_versions():
    contracts = workflow("platform_checks.yml")["jobs"]["contracts"]
    commands = workflow_commands(contracts["steps"])
    resolution_step = next(step for step in contracts["steps"] if "uv lock --python" in step.get("run", ""))
    assert contracts["strategy"]["matrix"]["python"] == ["3.10", "3.11", "3.12"]
    assert resolution_step["if"] == "matrix.python != '3.12'"
    assert "uv lock --check" not in commands


def test_dependency_resolution_requires_wheels_for_the_install_matrix():
    markers = [Marker(value) for value in project_metadata()["tool"]["uv"]["required-environments"]]
    install_matrix = workflow("platform_checks.yml")["jobs"]["install"]["strategy"]["matrix"]
    targets = {"ubuntu-latest": ("linux", "x86_64"), "windows-latest": ("win32", "AMD64")}
    for os_name in install_matrix["os"]:
        platform, machine = targets[os_name]
        for version in install_matrix["python"]:
            environment = {"sys_platform": platform, "platform_machine": machine, "python_version": version}
            assert any(marker.evaluate(environment) for marker in markers), environment


def test_publication_uses_same_builder_and_pypi_guard():
    for name in ("pypi_release.yml", "python-publish.yml"):
        jobs = workflow(name)["jobs"]
        assert jobs["build"]["uses"] == "./.github/workflows/package_build.yml"
        assert jobs["build"]["with"]["for-pypi"] == "true"
        assert jobs["publish"]["needs"] == "build"
    steps = workflow("package_build.yml")["jobs"]["build"]["steps"]
    assert any(step.get("run") == "python -m build" for step in steps)
    assert any(step.get("run") == f"python -m build {NEURAL} --outdir dist/neural" for step in steps)
    assert any(step.get("run") == f"python -m build {FORECASTING} --outdir dist/forecasting" for step in steps)
    assert any("--pypi" in step.get("run", "") and step.get("if") == "inputs.for-pypi" for step in steps)
