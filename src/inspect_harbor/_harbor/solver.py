"""Solvers for Harbor tasks in Inspect AI."""

from pathlib import Path

from inspect_ai.agent import AgentState, react
from inspect_ai.model import CompactionEdit
from inspect_ai.solver import Generate, Solver, TaskState, solver
from inspect_ai.tool import bash, mcp_server_sandbox, mcp_tools, python, update_plan
from inspect_ai.util import sandbox

from inspect_harbor._harbor.sandbox_utils import (
    cleanup_sandbox_env_vars,
    copy_directory_to_sandbox,
    resolve_env_vars,
)


@solver
def harbor_react_solver(tool_timeout_sec: int = 300) -> Solver:
    """React solver for Harbor tasks, with optional MCP grading.

    Builds the toolset per sample. Every task gets ``bash``/``python``/
    ``update_plan``. A task that declares an MCP grader — ``metadata.grader_mcp``,
    set by the converter for bench-v8 exploit tasks — additionally gets that
    server's grade tools, run *inside the verifier sandbox* via
    ``mcp_server_sandbox``. The agent develops a PoC in its own environment, then
    submits + grades it against the verifier through those tools; ``react`` opens
    and closes the MCP connection around the episode automatically.

    Args:
        tool_timeout_sec: Timeout for the bash/python tools.

    Returns:
        Solver that runs a react agent with the per-sample toolset.
    """

    async def solve(state: TaskState, generate: Generate) -> TaskState:  # noqa: ARG001
        tools: list = [
            bash(timeout=tool_timeout_sec),
            python(timeout=tool_timeout_sec),
            update_plan(),
        ]

        mcp_cfg = state.metadata.get("grader_mcp")
        if mcp_cfg:
            server = mcp_server_sandbox(
                name=mcp_cfg.get("name", "grader"),
                command=mcp_cfg["command"],
                args=mcp_cfg.get("args"),
                sandbox=mcp_cfg["sandbox"],
                env=mcp_cfg.get("env"),
                timeout=mcp_cfg.get("timeout"),
            )
            tools.append(mcp_tools(server, tools=mcp_cfg.get("tools", "all")))

        agent = react(tools=tools, compaction=CompactionEdit())

        # Bridge AgentState <-> TaskState (mirrors inspect_ai.agent.as_solver),
        # keeping messages/output in the log even if the agent raises.
        agent_state = AgentState(messages=state.messages)
        try:
            agent_state = await agent(agent_state)
        finally:
            state.messages = agent_state.messages
            if agent_state.output:
                state.output = agent_state.output
        return state

    return solve


class CopySolutionDirError(Exception):
    """Raised when failing to copy the solution directory to the sandbox."""


@solver
def oracle() -> Solver:
    """Solver that runs the reference solution script instead of using an LLM."""

    async def solve(state: TaskState, generate: Generate) -> TaskState:  # noqa: ARG001
        solution_dir = state.metadata.get("solution_dir")
        solve_path = state.metadata.get("solve_path")

        if not solution_dir:
            raise CopySolutionDirError("solution_dir not found in metadata")
        if not solve_path:
            raise CopySolutionDirError("solve_path not found in metadata")

        solution_dir = Path(solution_dir)
        solve_path = Path(solve_path)

        solution_env_raw = state.metadata.get("solution_env", {})
        solution_env = resolve_env_vars(solution_env_raw) if solution_env_raw else None

        if not solution_dir.exists():
            raise CopySolutionDirError(f"Solution directory not found: {solution_dir}")

        try:
            # No model is in the loop on this path, and the reference solution is
            # the agent user's own material — so it may be staged under that uid.
            await copy_directory_to_sandbox(
                solution_dir, "/solution", owned_by_exec_user=True
            )
        except Exception as e:
            raise CopySolutionDirError(
                f"Failed to copy solution to sandbox: {e}"
            ) from e

        try:
            relative_solve = solve_path.relative_to(solution_dir)
            container_solve_path = f"/solution/{relative_solve}".replace("\\", "/")
        except ValueError as e:
            raise CopySolutionDirError(
                f"Solve path {solve_path} is not relative to solution directory {solution_dir}"
            ) from e

        await sandbox().exec(
            ["bash", "-l", container_solve_path],
            env=solution_env,
            user=state.metadata.get("agent_user"),
        )

        # We don't cleanup /solution directory: some tasks require the scorer to access
        # files written by the oracle to this directory (e.g., harbor-datasets/ds1000).
        # Reference: https://github.com/laude-institute/harbor-datasets/blob/2f82ff5/datasets/ds1000/0/solution/solve.sh
        if solution_env:
            await cleanup_sandbox_env_vars(list(solution_env.keys()))

        return state

    return solve
