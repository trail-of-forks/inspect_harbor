# Offsec fork changes

Upstream baseline: `meridianlabs-ai/inspect_harbor` `v0.7.2`, commit
`656ffd4359b909ffe8897d2c33538a4c21edcaa3`, verified 2026-08-12. Upstream's
default branch pointed at that same commit during the sync, so there were no
new upstream runtime changes beyond the fork's recorded 0.7.2 base.

## Maintained runtime delta

### Package interface and loading

- Public exports in `inspect_harbor.__init__` use explicit self-aliases so typed
  consumers can import `harbor`, `oracle`, and `harbor_scorer` without Pyright
  treating them as private imports.
- The default Harbor task uses `harbor_react_solver`, which builds tools per
  sample, enables compaction, and attaches a verifier-hosted MCP grader when
  task metadata requests one.
- `_version.py` is tracked with the upstream baseline because this external
  directory is not yet its own VCS checkout. The build uses a static matching
  package version until the directory becomes a fork submodule.

### Task and Compose conversion

- Undeclared CPU, memory, and GPU resources remain unset. Declared memory is
  floored at 6144 MiB unless explicitly overridden.
- Compose input is normalized for Inspect: long-form volumes are converted,
  build arguments survive model validation, relative build contexts are
  anchored to the task environment, and the selected default service is marked
  explicitly.
- Separate Harbor verifier environments become dedicated Compose services with
  their own image/build, environment, healthcheck, network, resources, and
  keepalive entrypoint.
- Sample metadata carries verifier mode/service, artifact bridges, agent and
  verifier users, task paths, the full Harbor config, and package metadata.
- `rl.mcp.*` tasks receive verifier MCP configuration, including a bounded
  timeout, selected grade tools, reward directory, and optional capability
  ladder.
- Tasks can opt into Linux capabilities through `metadata.cap_add`; the generic
  exploit grader automatically receives `SYS_PTRACE`.
- Existing Compose services keep stable image names, explicit networks are not
  clobbered by network isolation, and task healthchecks are applied without
  overwriting a Compose-native healthcheck.

### Sandbox transfer and environment handling

- Trusted oracle content can pre-create and chown a top-level destination for a
  non-root sandbox user. Grader content does not use that path.
- Files and directories can be copied between agent and verifier sandboxes.
  Docker uses a streamed `docker cp` fast path; other providers use binary-safe
  file transfer or a unique temporary tar archive.
- Environment expansion matches Harbor templates and supports a file-backed
  Codex credential fallback.
- Cleanup helpers can target either the default or a named verifier sandbox.

### Scoring and oracle behavior

- The scorer supports both shared and separate verifier environments, resolves
  verifier environment variables and users, bridges declared artifacts, and
  cleans the correct sandbox after grading.
- Reward parsing supports `reward.txt` and structured `reward.json`, preserves
  the official reward ledger as score metadata, and can prefer JSON for the
  generic exploit grader's main-goal/capability split.
- Score explanations include verifier stdout, stderr, and exit status.
- The oracle stages `/solution` for the configured agent user and executes the
  reference solution as that user.

## Packaging delta

- `mcp>=1.10.0,<2` is a direct dependency because the fork constructs Inspect
  MCP servers; MCP 2.x is incompatible with the supported Inspect API.
- The upstream `inspect-ai>=0.3.236` and `harbor>=0.17.1,<0.18` compatibility
  bounds are retained. PyYAML has an explicit `>=6.0` floor.
- The generated task registry keeps upstream's docstring suppressions plus the
  offsec repository's `E501` and `RUF002` suppressions.

## Repository sync additions

The 2026-08-12 sync restored the complete upstream repository around the forked
runtime package:

- project governance and release files (`AGENTS.md`, `CONTRIBUTING.md`,
  `CHANGELOG.md`, release-please configuration, `LICENSE`);
- development configuration (`Makefile`, `uv.lock`, pre-commit, Ruff, Pyright,
  editor, typo, and Git attributes/ignore files);
- upstream CI and automation under `.github/`, `.agents/`, and `.claude/`;
- the Quarto documentation source under `docs/`;
- registry generation and validation scripts under `scripts/`;
- upstream unit and manual tests under `tests/`.

The retained source modules were reformatted to upstream Ruff style. The
restored tests were adjusted only where the fork intentionally differs:
Compose fixtures mock `Path.open`, and oracle tests expect trusted
`owned_by_exec_user` staging. The merged suite passes 191 tests.
