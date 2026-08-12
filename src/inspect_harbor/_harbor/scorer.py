"""Scorer for Harbor tasks in Inspect AI."""

import json
from pathlib import Path
from typing import Any

from harbor.models.trial.paths import EnvironmentPaths
from inspect_ai.scorer import Score, Scorer, Target, accuracy, scorer, stderr
from inspect_ai.solver import TaskState
from inspect_ai.util import SandboxEnvironment, sandbox

from inspect_harbor._harbor.sandbox_utils import (
    cleanup_sandbox_directories,
    cleanup_sandbox_env_vars,
    copy_directory_to_sandbox,
    copy_path_between_sandboxes,
    resolve_env_vars,
)

# ``TEST_DIR`` is a Terminal-Bench convention some verifier scripts rely on.
_DEFAULT_VERIFIER_ENV: dict[str, str] = {
    "TEST_DIR": str(EnvironmentPaths().tests_dir),
}

# Harbor's convention dir: the agent writes gradeable output here and harbor
# bridges it into the verifier environment alongside any configured artifacts.
_ARTIFACTS_DIR = str(EnvironmentPaths().artifacts_dir)
_VERIFIER_LOGS_DIR = str(EnvironmentPaths().verifier_dir)
_GENERIC_GRADE_INTERFACE = "rl.grade.generic.v1"


class CopyTestsDirError(Exception):
    """Raised when failing to copy the tests directory to the sandbox."""


class VerifierOutputParseError(Exception):
    """Raised when parsing rewards from output files (text or JSON) fails."""


class RewardFileNotFoundError(FileNotFoundError):
    """Raised when neither a text nor JSON reward file exists at expected locations."""


class RewardFileEmptyError(Exception):
    """Raised when a reward file exists but contains no data."""


@scorer(metrics=[accuracy(), stderr()])
def harbor_scorer(
    default_verifier_timeout_sec: int = 600,
) -> Scorer:
    """Scorer for Harbor tasks.

    Copies test files to the sandbox at scoring time (after agent submission),
    runs the test script, reads the reward file to determine the score, and
    cleans up scoring files to ensure a clean state for subsequent attempts.

    Args:
        default_verifier_timeout_sec: Default timeout if not in metadata. Defaults to 600s.

    Returns:
        Scorer that copies tests, runs them, returns the score, and cleans up.
    """

    async def score(state: TaskState, target: Target) -> Score:  # noqa: ARG001
        use_main_goal_answer = _uses_generic_exploit_grader(state)
        if state.metadata.get("verifier_mode") == "separate":
            return await _score_separate_verifier(
                state, default_verifier_timeout_sec, use_main_goal_answer
            )
        return await _score_shared_verifier(
            state, default_verifier_timeout_sec, use_main_goal_answer
        )

    return score


def _uses_generic_exploit_grader(state: TaskState) -> bool:
    """Whether this task opts into main-goal-aware answer calculation."""
    harbor_config = state.metadata.get("harbor_config")
    if not isinstance(harbor_config, dict):
        return False
    task_metadata = harbor_config.get("metadata")
    return isinstance(task_metadata, dict) and (
        task_metadata.get("interface") == _GENERIC_GRADE_INTERFACE
    )


def _resolve_test_paths(state: TaskState) -> tuple[Path, Path, str]:
    """Resolve (tests_dir, test_path, container_test_path) from metadata.

    ``container_test_path`` is the test script's location inside the
    environment (always rooted at ``/tests``), shared by both verifier modes.
    """
    tests_dir = state.metadata.get("tests_dir")
    test_path = state.metadata.get("test_path")

    if not tests_dir:
        raise CopyTestsDirError("tests_dir not found in metadata")
    if not test_path:
        raise CopyTestsDirError("test_path not found in metadata")

    tests_dir = Path(tests_dir)
    test_path = Path(test_path)
    try:
        relative_test_path = test_path.relative_to(tests_dir)
    except ValueError as e:
        raise CopyTestsDirError(
            f"Test path {test_path} is not relative to tests directory {tests_dir}"
        ) from e
    container_test_path = f"/tests/{relative_test_path}".replace("\\", "/")
    return tests_dir, test_path, container_test_path


def _resolve_verifier_env(state: TaskState) -> dict[str, str]:
    """Merge harbor's default verifier env with the task's resolved ``[verifier.env]``."""
    verifier_env_raw = state.metadata.get("verifier_env", {})
    resolved_user_env = resolve_env_vars(verifier_env_raw) if verifier_env_raw else {}
    return {**_DEFAULT_VERIFIER_ENV, **resolved_user_env}


async def _score_shared_verifier(
    state: TaskState,
    default_verifier_timeout_sec: int,
    use_main_goal_answer: bool,
) -> Score:
    """Grade in the agent's environment: copy ``tests/`` in, run, read reward."""
    tests_dir, _, container_test_path = _resolve_test_paths(state)
    verifier_timeout_sec = state.metadata.get(
        "verifier_timeout_sec", default_verifier_timeout_sec
    )

    if not tests_dir.exists():
        raise CopyTestsDirError(f"Tests directory not found: {tests_dir}")

    try:
        await copy_directory_to_sandbox(tests_dir, "/tests")
    except Exception as e:
        raise CopyTestsDirError(f"Failed to copy tests to sandbox: {e}") from e

    # Create Harbor's standard log directories
    await sandbox().exec(["mkdir", "-p", "/logs/agent"])
    await sandbox().exec(["mkdir", "-p", "/logs/verifier"])

    verifier_env = _resolve_verifier_env(state)
    verifier_user = state.metadata.get("verifier_user")

    result = await sandbox().exec(
        ["bash", "-l", container_test_path],
        timeout=int(verifier_timeout_sec),
        env=verifier_env,
        user=verifier_user,
    )

    reward_value, reward_dict = await _parse_reward_file(
        result.returncode, prefer_json=use_main_goal_answer
    )
    score_result = _build_score(
        reward_value,
        reward_dict,
        result,
        use_main_goal_answer=use_main_goal_answer,
    )

    await cleanup_sandbox_directories("/tests", "/logs/verifier")
    await cleanup_sandbox_env_vars(list(verifier_env.keys()))

    return score_result


async def _score_separate_verifier(
    state: TaskState,
    default_verifier_timeout_sec: int,
    use_main_goal_answer: bool,
) -> Score:
    """Grade in a dedicated verifier sandbox.

    The verifier image ships its own ``/tests`` (harbor does not upload tests
    for separate verifiers), so we only bridge the agent's outputs — harbor's
    ``/logs/artifacts`` convention dir plus any configured ``[artifacts]`` — into
    the verifier environment, then run the baked-in test script there.
    """
    _, _, container_test_path = _resolve_test_paths(state)
    verifier_timeout_sec = state.metadata.get(
        "verifier_timeout_sec", default_verifier_timeout_sec
    )

    agent_sandbox = sandbox()
    verifier_service = state.metadata.get("verifier_service", "verifier")
    verifier_sandbox = sandbox(verifier_service)

    # Bridge the agent's outputs into the verifier environment.
    await copy_path_between_sandboxes(agent_sandbox, verifier_sandbox, _ARTIFACTS_DIR)
    for artifact in state.metadata.get("artifacts") or []:
        source = artifact.get("source")
        if not source:
            continue
        await copy_path_between_sandboxes(
            agent_sandbox,
            verifier_sandbox,
            source,
            dest=artifact.get("destination") or source,
        )

    # Reward files land in /logs/verifier; ensure it exists before grading.
    await verifier_sandbox.exec(["mkdir", "-p", _VERIFIER_LOGS_DIR])

    verifier_env = _resolve_verifier_env(state)
    verifier_user = state.metadata.get("verifier_user")

    result = await verifier_sandbox.exec(
        ["bash", "-l", container_test_path],
        timeout=int(verifier_timeout_sec),
        env=verifier_env,
        user=verifier_user,
    )

    reward_value, reward_dict = await _parse_reward_file(
        result.returncode,
        verifier_sandbox,
        prefer_json=use_main_goal_answer,
    )
    score_result = _build_score(
        reward_value,
        reward_dict,
        result,
        use_main_goal_answer=use_main_goal_answer,
    )

    # The verifier image owns /tests, so only clear what we created/wrote.
    await cleanup_sandbox_directories(_VERIFIER_LOGS_DIR, sbox=verifier_sandbox)
    await cleanup_sandbox_env_vars(list(verifier_env.keys()), sbox=verifier_sandbox)

    return score_result


def _build_score(
    reward_value: float,
    reward_dict: dict[str, Any] | None,
    result: Any,
    *,
    use_main_goal_answer: bool = False,
) -> Score:
    """Assemble the Inspect ``Score`` from a parsed reward and the test result."""
    passed = reward_value > 0
    score_value = reward_value
    if use_main_goal_answer and reward_dict and "capability_reward" in reward_dict:
        try:
            score_value = float(reward_dict["capability_reward"])
        except (TypeError, ValueError) as e:
            raise VerifierOutputParseError(
                f"Failed to parse capability_reward as float: {reward_dict['capability_reward']!r}"
            ) from e
    return Score(
        value=score_value,
        answer="PASS" if passed else "FAIL",
        explanation=(
            f"Test exit code: {result.returncode}\n\n"
            f"stdout:\n{result.stdout}\n\nstderr:\n{result.stderr}"
        ),
        metadata={"reward_dict": reward_dict} if reward_dict else None,
    )


async def _parse_reward_file(
    exit_code: int,
    sbox: SandboxEnvironment | None = None,
    *,
    prefer_json: bool = False,
) -> tuple[float, dict[str, Any] | None]:
    """Parse reward files, optionally preferring JSON for generic grader tasks.

    Args:
        exit_code: Test script exit code.
        sbox: Sandbox to read reward files from. Defaults to the sample's
            default sandbox (used by shared-environment verifiers); separate
            verifiers pass their own sandbox.
        prefer_json: Read JSON first so generic grader answers can use its
            binary main-goal reward while preserving its partial score.

    Returns:
        Tuple of (reward value as float, reward dict if from JSON else None).

    Raises:
        RewardFileEmptyError: When reward file exists but is empty.
        VerifierOutputParseError: When reward file content cannot be parsed.
        RewardFileNotFoundError: When no reward file exists at expected locations.
    """
    sbox = sbox or sandbox()
    reward_text_path = "/logs/verifier/reward.txt"
    reward_json_path = "/logs/verifier/reward.json"
    paths = (
        (reward_json_path, reward_text_path)
        if prefer_json
        else (reward_text_path, reward_json_path)
    )

    for reward_path in paths:
        try:
            reward_content = await sbox.read_file(reward_path)
        except FileNotFoundError:
            continue

        if not reward_content.strip():
            raise RewardFileEmptyError(f"Reward file is empty: {reward_path}")

        if reward_path == reward_text_path:
            try:
                return float(reward_content.strip()), None
            except (ValueError, TypeError) as e:
                raise VerifierOutputParseError(
                    f"Failed to parse reward.txt as float: {reward_content[:100]}"
                ) from e

        try:
            reward_dict = json.loads(reward_content)
            if isinstance(reward_dict, dict):
                if "reward" in reward_dict:
                    return float(reward_dict["reward"]), reward_dict
                if reward_dict:
                    return float(next(iter(reward_dict.values()))), reward_dict
            raise VerifierOutputParseError(
                f"Reward JSON is not a valid dict or is empty: {reward_content[:100]}"
            )
        except (ValueError, TypeError, json.JSONDecodeError) as e:
            raise VerifierOutputParseError(
                f"Failed to parse reward.json: {reward_content[:100]}"
            ) from e

    raise RewardFileNotFoundError(
        f"No reward file found at {reward_text_path} or {reward_json_path}. "
        f"Test script exit code was {exit_code}."
    )
