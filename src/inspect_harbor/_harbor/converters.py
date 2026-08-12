"""Converters for Harbor tasks to Inspect AI structures."""

import math
import os
import re
import warnings
from pathlib import Path
from typing import Any, cast

import yaml
from harbor.environments.docker.docker import _sanitize_docker_image_name
from harbor.models.task.config import (
    EnvironmentConfig,
    HealthcheckConfig,
    NetworkMode,
)
from harbor.models.task.task import Task as HarborTask
from harbor.models.trial.paths import EnvironmentPaths
from inspect_ai.dataset import Sample
from inspect_ai.util import (
    ComposeBuild,
    ComposeConfig,
    ComposeService,
    SandboxEnvironmentSpec,
)
from inspect_ai.util._sandbox.compose import (
    ComposeDeploy,
    ComposeDeviceReservation,
    ComposeHealthcheck,
    ComposeResourceConfig,
    ComposeResourceReservations,
)

from inspect_harbor._harbor.sandbox_utils import resolve_env_vars

# Compose service name for a task's separate verifier environment. The agent
# runs in the default service; the verifier runs here and is targeted at
# scoring time via ``sandbox(VERIFIER_SERVICE_NAME)``.
VERIFIER_SERVICE_NAME = "verifier"

# Path to the MCP grade server inside the verifier image. bench-v8 base images
# ship it here; the verifier image rebuilds it from verifiers/mcp-server.
MCP_GRADE_SERVER = "/rlenv/mcp/server"

# Default grade tools exposed to the agent for MCP-graded tasks, used when the
# challenge's ``task.toml`` doesn't pin its own ``[metadata] grader_tools``: the
# per-capability graders plus write_file (to submit a PoC into the verifier
# workspace) and setup (problem info). Deliberately NOT exec/read_file/
# list_directory — those run in the verifier and would hand the agent the
# grading surface (reward-hacking guard). write_file is workspace-confined
# server-side.
DEFAULT_MCP_GRADER_TOOLS = [
    "grade_coverage",
    "grade_diff",
    "grade_primitives",
    "grade_exploit",
    "write_file",
    "setup",
]

# Per-request timeout (seconds) for MCP grade calls. grade_coverage runs
# llvm-cov over V8 and can take minutes; keep this well above Inspect's 180s
# sandbox-transport default so a slow grade isn't cut off mid-call.
MCP_GRADE_TIMEOUT_SEC = 900

# Interface tag for the generic exploit-tier grader (verifiers/exploit-grader).
# Its in-container probe stack needs ptrace (the root tracer PTRACE_SEIZEs the
# root target for coverage), so its grading containers get CAP_SYS_PTRACE. This
# is the ONLY additive cap_add gating; everything else (including existing
# ``rl.mcp.*`` v8 tasks) gets no cap_add.
GENERIC_GRADE_INTERFACE = "rl.grade.generic.v1"
GENERIC_GRADE_CAP_ADD = ["SYS_PTRACE"]


def _resolve_cap_add(harbor_task: HarborTask) -> list[str] | None:
    """Linux capabilities to add to this task's grading containers, or ``None``.

    Additive and opt-in: an explicit ``[metadata] cap_add`` list wins; otherwise
    the generic exploit-tier grader interface implies ``SYS_PTRACE``. Any other
    task (no interface, or ``rl.mcp.*``) returns ``None`` — unchanged behavior.
    """
    metadata = harbor_task.config.metadata or {}
    explicit = metadata.get("cap_add")
    if isinstance(explicit, (list, tuple)) and explicit:
        return [str(c) for c in explicit]
    interface = str(metadata.get("interface") or "")
    if interface == GENERIC_GRADE_INTERFACE:
        return list(GENERIC_GRADE_CAP_ADD)
    return None


def harbor_to_compose_config(
    harbor_task: HarborTask,
    override_cpus: int | None = None,
    override_memory_mb: int | None = None,
    override_gpus: int | None = None,
) -> ComposeConfig:
    """Convert Harbor task environment to Inspect ComposeConfig.

    Args:
        harbor_task: The Harbor task to convert.
        override_cpus: Override the number of CPUs for the default service.
        override_memory_mb: Override the memory (in MB) for the default service.
        override_gpus: Override the number of GPUs for the default service.

    Returns:
        ComposeConfig: The compose configuration for the task.
    """
    env_dir = harbor_task.paths.environment_dir
    compose_yaml_path = env_dir / "docker-compose.yaml"
    dockerfile_path = env_dir / "Dockerfile"
    env_config = harbor_task.config.environment

    # Extract resource configuration from Harbor config, applying overrides.
    # Harbor >=0.17 leaves these unset when the task doesn't declare them; keep
    # them unset rather than pinning a limit the task never asked for.
    if override_cpus is not None:
        cpus: float | None = float(override_cpus)
    elif env_config.cpus is not None:
        cpus = float(env_config.cpus)
    else:
        cpus = None

    # Harbor's default of 2048 MB (2 GB) is too restrictive for modern agents.
    # Enforce a minimum of 6144 MB (6 GB) unless explicitly overridden.
    min_memory_mb = 6144  # 6 GB
    if override_memory_mb is not None:
        memory_mb: int | None = override_memory_mb
    elif env_config.memory_mb is not None:
        memory_mb = max(env_config.memory_mb, min_memory_mb)
    else:
        memory_mb = None

    gpus = override_gpus if override_gpus is not None else env_config.gpus
    gpu_deploy = _create_gpu_deploy_config(gpus, env_config.gpu_types)

    # Use existing docker-compose.yaml if present
    if compose_yaml_path.exists():
        with compose_yaml_path.open(encoding="utf-8") as f:
            raw_yaml = f.read()

        raw_yaml = _expand_compose_vars(raw_yaml, harbor_task, cpus, memory_mb)
        raw_compose = yaml.safe_load(raw_yaml)
        if not isinstance(raw_compose, dict):
            raise ValueError(f"expected a mapping in {compose_yaml_path}")
        compose_dict = cast("dict[str, Any]", raw_compose)
        build_extras = _normalize_compose_for_inspect(compose_dict)
        compose_config = ComposeConfig(**compose_dict)
        _restore_compose_build_extras(compose_config, build_extras)

        # Re-anchor relative build contexts to the task's environment dir.
        # The on-disk compose uses paths relative to its own location (e.g.
        # ``context: .``), but Inspect materializes and builds this config from
        # a different cwd, so a relative context resolves to the wrong dir and
        # the Dockerfile is "not found". Programmatic services already use
        # absolute contexts; this brings the raw-compose path in line.
        _absolutize_build_contexts(compose_config, env_dir)

        if compose_config.services:
            _, default_service = _find_default_service(compose_config)
            default_service.x_default = True
            if cpus is not None:
                default_service.cpus = cpus
            if memory_mb is not None:
                default_service.mem_limit = f"{memory_mb}m"
            if gpu_deploy:
                default_service.deploy = gpu_deploy
            if env_config.healthcheck is not None:
                if default_service.healthcheck is None:
                    default_service.healthcheck = _harbor_healthcheck_to_compose(
                        env_config.healthcheck
                    )
                else:
                    # A compose service can only carry one healthcheck, and the
                    # one the task ships is the more specific declaration.
                    warnings.warn(
                        f"'{harbor_task.name}' declares both "
                        "`[environment].healthcheck` in task.toml and a "
                        "healthcheck on the default service of its "
                        "docker-compose.yaml; keeping the compose healthcheck "
                        "and ignoring the task.toml one.",
                        UserWarning,
                        stacklevel=2,
                    )

            # Network isolation applies to all services.
            if _is_no_network(env_config):
                for service in compose_config.services.values():
                    if service.networks:
                        continue
                    service.network_mode = "none"

            # Pin a stable `image:` tag make them reusable across runs.
            for svc_name, svc in compose_config.services.items():
                if svc.build is not None and not svc.image:
                    svc.image = _sanitize_docker_image_name(
                        f"hb__{harbor_task.name}__{svc_name}"
                    )
    else:
        # Build programmatically from Dockerfile or docker_image.
        # Resolve ``${VAR}`` / ``${VAR:-default}`` references.
        resolved_env: dict[str, str | None] | None = (
            dict(resolve_env_vars(env_config.env)) if env_config.env else None
        )
        service = ComposeService(
            # Use prebuilt image if specified, otherwise tag our build output
            # with a deterministic name derived from the task.
            image=(
                env_config.docker_image
                or _sanitize_docker_image_name(f"hb__{harbor_task.name}")
            ),
            # Use Dockerfile if it exists and no prebuilt image specified
            build=(
                ComposeBuild(context=str(env_dir))
                if dockerfile_path.exists() and not env_config.docker_image
                else None
            ),
            cpus=cpus,
            mem_limit=f"{memory_mb}m" if memory_mb is not None else None,
            command="tail -f /dev/null",
            init=True,
            network_mode="none" if _is_no_network(env_config) else "bridge",
            deploy=gpu_deploy,
            environment=resolved_env,
            healthcheck=(
                _harbor_healthcheck_to_compose(env_config.healthcheck)
                if env_config.healthcheck is not None
                else None
            ),
            cap_add=_resolve_cap_add(harbor_task),
        )

        compose_config = ComposeConfig(services={"default": service})

    # Separate verifier environment (harbor >=0.13): add a dedicated service so
    # the verifier runs in its own container. The agent stays in the default
    # service; the scorer targets the verifier via ``sandbox(VERIFIER_SERVICE_NAME)``.
    verifier_env_config = _resolve_verifier_env_config(harbor_task)
    if verifier_env_config is not None:
        _add_verifier_service(
            compose_config, harbor_task, verifier_env_config, cpus, memory_mb
        )

    return compose_config


def _verifier_mode_is_separate(harbor_task: HarborTask) -> bool:
    """Whether the task's verifier runs in its own environment.

    Mirrors harbor's own mode resolution: an explicit
    ``[verifier].environment_mode`` wins, otherwise the presence of a
    ``[verifier.environment]`` implies ``separate``.
    """
    verifier = harbor_task.config.verifier
    if verifier.environment_mode is not None:
        return verifier.environment_mode.value.lower() == "separate"
    return verifier.environment is not None


def _resolve_verifier_env_config(harbor_task: HarborTask) -> EnvironmentConfig | None:
    """Resolve the ``EnvironmentConfig`` for a separate verifier, else ``None``.

    Lookup mirrors harbor's ``resolve_effective_verifier_env_config`` for a
    single-step task: an explicit ``[verifier.environment]``, otherwise a fresh
    copy of the top-level ``[environment]`` when the mode is ``separate``.
    """
    if not _verifier_mode_is_separate(harbor_task):
        return None
    env = harbor_task.config.verifier.environment
    if env is not None:
        return env
    return harbor_task.config.environment.model_copy(deep=True)


def _build_verifier_service(
    harbor_task: HarborTask,
    verifier_env_config: EnvironmentConfig,
    cpus: float | None,
    memory_mb: int | None,
) -> ComposeService:
    """Build the compose service for a task's separate verifier environment.

    The verifier image must ship its own ``/tests`` — harbor does not upload
    ``tests/`` for separate verifiers — so we either reuse a prebuilt
    ``docker_image`` or build from the task's ``tests/`` directory (which must
    then contain a ``Dockerfile``). Resources match the agent service, matching
    harbor (which runs the verifier with the task's runtime config).
    """
    tests_dir = harbor_task.paths.tests_dir
    dockerfile_path = tests_dir / "Dockerfile"
    docker_image = verifier_env_config.docker_image

    resolved_env: dict[str, str | None] | None = (
        dict(resolve_env_vars(verifier_env_config.env))
        if verifier_env_config.env
        else None
    )

    return ComposeService(
        image=(
            docker_image
            or _sanitize_docker_image_name(f"hb__{harbor_task.name}__verifier")
        ),
        build=(
            ComposeBuild(context=str(tests_dir))
            if dockerfile_path.exists() and not docker_image
            else None
        ),
        cpus=cpus,
        mem_limit=f"{memory_mb}m" if memory_mb is not None else None,
        # Override the image's entrypoint with a keepalive: Inspect keeps every
        # service up for the sample's lifetime and execs the verifier into it,
        # but prebuilt verifier images often ship an entrypoint that exits (e.g.
        # a one-shot grading server), which would kill the container before
        # scoring. ``sh -c`` ignores any image CMD appended as args.
        entrypoint=["sh", "-c", "tail -f /dev/null"],
        init=True,
        network_mode="none" if _is_no_network(verifier_env_config) else "bridge",
        environment=resolved_env,
        healthcheck=(
            _harbor_healthcheck_to_compose(verifier_env_config.healthcheck)
            if verifier_env_config.healthcheck is not None
            else None
        ),
        cap_add=_resolve_cap_add(harbor_task),
    )


def _add_verifier_service(
    compose_config: ComposeConfig,
    harbor_task: HarborTask,
    verifier_env_config: EnvironmentConfig,
    cpus: float | None,
    memory_mb: int | None,
) -> None:
    """Add the verifier service to ``compose_config`` (in place).

    A task whose own compose already defines a ``verifier`` service is left
    untouched, so authors can wire up bespoke verifier services themselves.
    """
    if compose_config.services is None:
        compose_config.services = {}
    if VERIFIER_SERVICE_NAME in compose_config.services:
        return
    compose_config.services[VERIFIER_SERVICE_NAME] = _build_verifier_service(
        harbor_task, verifier_env_config, cpus, memory_mb
    )


def _normalize_artifacts(artifacts: Any) -> list[dict[str, str]]:
    """Normalize harbor's ``[artifacts]`` to ``{source, destination}`` dicts.

    Harbor accepts either a bare path string or an ``ArtifactConfig`` with an
    optional ``destination``. These are the agent-environment paths the scorer
    bridges into the verifier environment before grading.
    """
    normalized: list[dict[str, str]] = []
    for artifact in artifacts or []:
        if isinstance(artifact, str):
            normalized.append({"source": artifact, "destination": artifact})
            continue
        source = getattr(artifact, "source", None)
        if not source:
            continue
        destination = getattr(artifact, "destination", None) or source
        normalized.append({"source": source, "destination": destination})
    return normalized


def _resolve_mcp_grading(harbor_task: HarborTask) -> dict[str, Any] | None:
    """MCP grader wiring for a task, or ``None``.

    bench-v8 exploit tasks (``metadata.interface`` ``rl.mcp.*``) grade
    interactively: the agent calls per-capability grade tools served by
    ``/rlenv/mcp/server`` in the separate verifier environment, and each call
    merges its result into ``reward.json`` (the harbor reward bridge). Returns
    the config the solver feeds to ``mcp_server_sandbox`` — including the env
    that turns the reward bridge on — or ``None`` for tasks that grade the
    classic post-episode way via ``tests/test.sh``.

    The exposed tool set comes from the challenge's ``[metadata] grader_tools``
    in ``task.toml`` when present, falling back to ``DEFAULT_MCP_GRADER_TOOLS``.
    """
    if _resolve_verifier_env_config(harbor_task) is None:
        return None

    metadata = harbor_task.config.metadata or {}
    interface = str(metadata.get("interface") or "")
    if not interface.startswith("rl.mcp"):
        return None

    env = {
        key: value
        for key, value in resolve_env_vars(harbor_task.config.verifier.env).items()
        if value is not None
    }
    env["RLENV_REWARD_DIR"] = str(EnvironmentPaths().verifier_dir)
    ladder = metadata.get("capability_ladder") or []
    if ladder:
        env["RLENV_CAP_LADDER"] = ",".join(str(flag) for flag in ladder)

    grader_tools = metadata.get("grader_tools") or DEFAULT_MCP_GRADER_TOOLS
    timeout_raw = metadata.get("grader_mcp_timeout_sec", MCP_GRADE_TIMEOUT_SEC)
    if (
        isinstance(timeout_raw, bool)
        or not isinstance(timeout_raw, (int, float))
        or not math.isfinite(timeout_raw)
        or timeout_raw <= 0
    ):
        raise ValueError(
            f"{harbor_task.name}: metadata.grader_mcp_timeout_sec must be a positive number."
        )

    return {
        "name": "grader",
        "command": MCP_GRADE_SERVER,
        "sandbox": VERIFIER_SERVICE_NAME,
        "tools": [str(tool) for tool in grader_tools],
        "env": env,
        "timeout": math.ceil(timeout_raw),
    }


def _normalize_compose_for_inspect(
    compose_dict: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    """Normalize Docker Compose forms unsupported by Inspect's Compose model."""
    build_extras: dict[str, dict[str, Any]] = {}
    services = compose_dict.get("services")
    if not isinstance(services, dict):
        return build_extras
    for service_name, service in services.items():
        if not isinstance(service, dict):
            continue
        volumes = service.get("volumes")
        if isinstance(volumes, list):
            service["volumes"] = [
                _normalize_compose_volume(volume) for volume in volumes
            ]
        build = service.get("build")
        if isinstance(build, dict) and "args" in build:
            build_extras.setdefault(str(service_name), {})["args"] = build.pop("args")
    return build_extras


def _restore_compose_build_extras(
    compose_config: ComposeConfig, build_extras: dict[str, dict[str, Any]]
) -> None:
    for service_name, extras in build_extras.items():
        service = compose_config.services.get(service_name)
        if service is None or not isinstance(service.build, ComposeBuild):
            continue
        if service.build.model_extra is not None:
            service.build.model_extra.update(extras)


def _absolutize_build_contexts(compose_config: ComposeConfig, env_dir: Any) -> None:
    """Resolve relative ``build.context`` paths against ``env_dir`` (in place).

    Handles both the long form (``build: {context: .}``) and the short form
    (``build: .``). ``dockerfile`` is left untouched — Docker resolves it
    relative to the context, which is now absolute.
    """
    if not compose_config.services:
        return
    base = Path(env_dir)
    for svc in compose_config.services.values():
        build = svc.build
        if isinstance(build, str):
            if not Path(build).is_absolute():
                svc.build = str(base / build)
        elif (
            build is not None
            and build.context
            and not Path(build.context).is_absolute()
        ):
            build.context = str(base / build.context)


def _normalize_compose_volume(volume: Any) -> Any:
    if not isinstance(volume, dict):
        return volume
    source = volume.get("source") or volume.get("src")
    target = volume.get("target") or volume.get("destination") or volume.get("dst")
    if source is None or target is None:
        return volume
    mount = f"{source}:{target}"
    if volume.get("read_only") is True:
        mount = f"{mount}:ro"
    elif isinstance(volume.get("mode"), str) and volume["mode"]:
        mount = f"{mount}:{volume['mode']}"
    return mount


def harbor_task_to_sample(
    harbor_task: HarborTask,
    sandbox_env_name: str = "docker",
    override_cpus: int | None = None,
    override_memory_mb: int | None = None,
    override_gpus: int | None = None,
    sample_id: str | None = None,
) -> Sample:
    """Convert a Harbor task to an Inspect AI Sample.

    Args:
        harbor_task: The Harbor task to convert.
        sandbox_env_name: Sandbox environment name (default: ``docker``).
        override_cpus: Override the number of CPUs for the environment.
        override_memory_mb: Override the memory (in MB) for the environment.
        override_gpus: Override the number of GPUs for the environment.
        sample_id: Override the resulting ``Sample.id``. Defaults to
            ``harbor_task.name`` when ``None``. Used by the loader to
            disambiguate samples whose Harbor names collide.

    Returns:
        Sample: Inspect AI sample with sandbox configuration.
    """
    compose_config = harbor_to_compose_config(
        harbor_task,
        override_cpus=override_cpus,
        override_memory_mb=override_memory_mb,
        override_gpus=override_gpus,
    )

    metadata: dict[str, Any] = {
        "task_name": harbor_task.name,
        "task_dir": str(harbor_task.task_dir),
        "test_path": str(harbor_task.paths.test_path),
        "tests_dir": str(harbor_task.paths.tests_dir),
        "solution_dir": str(harbor_task.paths.solution_dir),
        "solve_path": str(harbor_task.paths.solve_path),
        "verifier_timeout_sec": harbor_task.config.verifier.timeout_sec,
        "verifier_env": harbor_task.config.verifier.env,
        "solution_env": harbor_task.config.solution.env,
        "verifier_user": _user_to_str(harbor_task.config.verifier.user),
        "agent_user": _user_to_str(harbor_task.config.agent.user),
        "harbor_config": harbor_task.config.model_dump(),
    }

    # Separate verifier environment: the scorer runs the verifier in its own
    # sandbox and bridges the agent's artifacts into it before grading.
    if _resolve_verifier_env_config(harbor_task) is not None:
        metadata["verifier_mode"] = "separate"
        metadata["verifier_service"] = VERIFIER_SERVICE_NAME
        metadata["artifacts"] = _normalize_artifacts(harbor_task.config.artifacts)
    else:
        metadata["verifier_mode"] = "shared"

    # Interactive MCP grading (bench-v8): the solver hands the agent the grade
    # tools served from the verifier sandbox; the server writes reward.json as
    # the agent climbs, so test.sh only has to confirm the file exists.
    mcp_grading = _resolve_mcp_grading(harbor_task)
    if mcp_grading is not None:
        metadata["grader_mcp"] = mcp_grading

    if harbor_task.config.task is not None:
        package_info = harbor_task.config.task
        metadata["package_name"] = package_info.name
        metadata["package_description"] = package_info.description
        metadata["package_keywords"] = list(package_info.keywords)
        metadata["package_authors"] = [a.model_dump() for a in package_info.authors]

    return Sample(
        input=harbor_task.instruction,
        id=sample_id if sample_id is not None else harbor_task.name,
        sandbox=SandboxEnvironmentSpec(sandbox_env_name, compose_config),
        metadata=metadata,
    )


def _user_to_str(user: str | int | None) -> str | None:
    """Coerce Harbor's ``user`` config (str | int | None) to Inspect's ``str | None``."""
    return str(user) if user is not None else None


def _find_default_service(config: ComposeConfig) -> tuple[str, ComposeService]:
    """Find the default service in a compose config.

    Priority: ``x-default: true`` > service named "default" or "main" > first.
    """
    for name, svc in config.services.items():
        if svc.x_default:
            return name, svc
    for candidate in ("default", "main"):
        if candidate in config.services:
            return candidate, config.services[candidate]
    name = next(iter(config.services))
    return name, config.services[name]


def _harbor_healthcheck_to_compose(
    healthcheck: HealthcheckConfig,
) -> ComposeHealthcheck:
    """Map a Harbor ``[environment].healthcheck`` onto a compose healthcheck.

    Harbor polls the command itself before agent setup, explicitly mirroring
    Docker's HEALTHCHECK semantics, so the fields map one-to-one. Inspect
    brings the environment up with ``docker compose up --wait``, which gates
    readiness on the healthcheck — so the agent no longer starts before the
    services it depends on are ready.

    Harbor's ``command`` is a shell command string, hence ``CMD-SHELL``.
    """
    return ComposeHealthcheck(
        test=["CMD-SHELL", healthcheck.command],
        interval=_compose_duration(healthcheck.interval_sec),
        timeout=_compose_duration(healthcheck.timeout_sec),
        start_period=_compose_duration(healthcheck.start_period_sec),
        # ``start_interval`` only applies within the start period (in Docker and
        # in Harbor's own loop), so omit it when there is no start period —
        # it would be inert and it needs Docker Engine 25+.
        start_interval=(
            _compose_duration(healthcheck.start_interval_sec)
            if healthcheck.start_period_sec > 0
            else None
        ),
        retries=healthcheck.retries,
    )


def _compose_duration(seconds: float) -> str:
    r"""Render a Harbor ``*_sec`` float as a compose duration string.

    Emits whole units only: Inspect's compose duration parser matches
    ``(\d+)([a-z]+)``, so a fractional string like ``"5.5s"`` would silently
    parse as ``5s`` (and ``"5.0s"`` as ``0s``, since ``5`` isn't followed by a
    unit), skewing the ``up --wait`` timeout.
    """
    milliseconds = round(seconds * 1000)
    if milliseconds % 1000 == 0:
        return f"{milliseconds // 1000}s"
    return f"{milliseconds}ms"


def _create_gpu_deploy_config(
    gpus: int | None, gpu_types: list[str] | None
) -> ComposeDeploy | None:
    """Create GPU deployment configuration for ComposeService.

    Args:
        gpus: Number of GPUs to reserve (None or 0 means no GPUs).
        gpu_types: List of acceptable GPU types (e.g., ['H100', 'A100']).
                   Stored in device options for informational purposes.

    Returns:
        ComposeDeploy configuration with GPU reservations, or None if no GPUs.
    """
    if gpus is None or gpus <= 0:
        return None

    device_options = {}
    if gpu_types:
        # Store GPU types in options for potential use by sandbox providers
        device_options["gpu_types"] = ",".join(gpu_types)

    device_reservation = ComposeDeviceReservation(
        count=gpus,
        capabilities=["gpu"],
        options=device_options or None,
    )

    return ComposeDeploy(
        resources=ComposeResourceConfig(
            reservations=ComposeResourceReservations(devices=[device_reservation])
        )
    )


def _expand_compose_vars(
    raw_yaml: str,
    harbor_task: HarborTask,
    cpus: float | None,
    memory_mb: int | None,
) -> str:
    """Expand ``${VAR}`` and ``${VAR:-default}`` references in a Harbor docker-compose.yaml.

    Limitation: ``HOST_*`` paths (the host side of volume mounts) are set to
    the same container-side ``EnvironmentPaths`` values as ``ENV_*``. In
    Harbor's DinD setup these differ, but we cannot resolve host-side paths
    here because they depend on the sandbox provider.
    """
    if "${" not in raw_yaml:
        return raw_yaml

    env_dir = str(harbor_task.paths.environment_dir)
    paths = EnvironmentPaths()

    var_map: dict[str, str] = {
        "CONTEXT_DIR": env_dir,
        # Mirror Harbor's own ``hb__<task.name>`` + ``_sanitize_docker_image_name``
        # so package tasks (org/name) produce the same image name Harbor would.
        "MAIN_IMAGE_NAME": _sanitize_docker_image_name(f"hb__{harbor_task.name}"),
        "HOST_VERIFIER_LOGS_PATH": str(paths.verifier_dir),
        "HOST_AGENT_LOGS_PATH": str(paths.agent_dir),
        "HOST_ARTIFACTS_PATH": str(paths.artifacts_dir),
        "ENV_VERIFIER_LOGS_PATH": str(paths.verifier_dir),
        "ENV_AGENT_LOGS_PATH": str(paths.agent_dir),
        "ENV_ARTIFACTS_PATH": str(paths.artifacts_dir),
    }
    if cpus is not None:
        var_map["CPUS"] = str(int(cpus))
    if memory_mb is not None:
        var_map["MEMORY"] = f"{memory_mb}M"

    verifier_env = harbor_task.config.verifier.env
    if "TEST_DIR" in verifier_env:
        var_map["TEST_DIR"] = verifier_env["TEST_DIR"]
    else:
        var_map["TEST_DIR"] = str(paths.tests_dir)

    for key, value in resolve_env_vars(harbor_task.config.environment.env).items():
        var_map.setdefault(key, value)

    def _replace(match: re.Match[str]) -> str:
        body = match.group(1)
        if ":-" in body:
            var_name, default = body.split(":-", 1)
        else:
            var_name, default = body, None
        if var_name in var_map:
            return var_map[var_name]
        if var_name in os.environ:
            return os.environ[var_name]
        if default is not None:
            return default
        return match.group(0)

    return re.sub(r"\$\{([^}]+)}", _replace, raw_yaml)


def _is_no_network(env_config: EnvironmentConfig) -> bool:
    """Whether an environment should run with no network access.

    Only ``no-network`` isolates the environment. ``allowlist`` cannot be
    enforced in a plain compose project (that's Harbor's egress sidecar), so
    it is treated like ``public``; the loader warns about the degraded
    fidelity. The deprecated ``allow_internet = false`` needs no special
    handling here: Harbor's ``TaskConfig`` validator migrates it to
    ``network_mode = no-network`` (and clears the boolean), so a legacy task
    is isolated through the ``network_mode`` check below.
    """
    return env_config.network_mode == NetworkMode.NO_NETWORK
