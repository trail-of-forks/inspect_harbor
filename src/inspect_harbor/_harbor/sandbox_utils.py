"""Shared utilities for sandbox operations."""

import logging
import os
import posixpath
import re
import secrets
import tempfile
from pathlib import Path

from inspect_ai.util import SandboxEnvironment, sandbox, subprocess

logger = logging.getLogger(__name__)

# Mirror harbor's ``resolve_env_vars`` template syntax (harbor/utils/env.py):
# ``${VAR}`` or ``${VAR:-default}``. The body up to ``:-`` is the var name.
_ENV_TEMPLATE_PATTERN = re.compile(r"\$\{([^}:]+)(?::-(.*))?\}")

_FILE_BACKED_ENV_VARS = {
    "CODEX_AUTH_JSON": ("OFFSEC_BENCH_CODEX_AUTH_PATH", "~/.codex/auth.json"),
}


async def _claim_container_dir(container_path: str) -> None:
    """Create ``container_path`` and hand it to the sandbox's default exec user.

    ``write_file`` does its own ``mkdir -p``, but as the image's default ``USER``
    — which cannot create a top-level directory in a container that drops root
    (``mkdir: cannot create directory '/solution': Permission denied``). Create
    it as root, then chown it to the identity the writes will run under.

    Best-effort: if the provider rejects ``user=`` or root is unavailable, leave
    the directory alone so ``write_file`` reports the original error.
    """
    env = sandbox()
    if (await env.exec(["test", "-w", container_path])).success:
        return

    try:
        if not (await env.exec(["mkdir", "-p", container_path], user="root")).success:
            return
        uid = await env.exec(["id", "-u"])
        gid = await env.exec(["id", "-g"])
        if uid.success and gid.success:
            await env.exec(
                ["chown", f"{uid.stdout.strip()}:{gid.stdout.strip()}", container_path],
                user="root",
            )
    except Exception as e:
        logger.debug("Could not pre-create %s as root: %s", container_path, e)


async def copy_directory_to_sandbox(
    local_dir: str | Path,
    container_path: str,
    *,
    owned_by_exec_user: bool = False,
) -> None:
    """Recursively copy a local directory to the sandbox.

    All files are read as bytes to preserve binary content integrity.
    The sandbox write_file method handles both text and binary content.

    Args:
        local_dir: Local directory path to copy from (string or Path).
        container_path: Container path to copy to (e.g., "/tests", "/solution").
        owned_by_exec_user: Pre-create ``container_path`` as root and chown it to
            the default exec user, so the copy works in an image that drops root.
            **Only for content that user is already trusted with.** Grading
            material must not use it: ``_score_shared_verifier`` copies ``tests/``
            into the *agent's own* container and runs it as ``[verifier] user``,
            so an agent-owned ``/tests`` would put a root-executed script in a
            directory the agent's uid can rewrite. Left off, a non-root image
            fails the copy loudly instead — which is the safe direction.
    """
    local_dir_path = Path(local_dir)

    if owned_by_exec_user:
        await _claim_container_dir(container_path)

    for file_path in local_dir_path.rglob("*"):
        if file_path.is_file():
            rel_path = file_path.relative_to(local_dir_path)
            target_path = f"{container_path}/{rel_path}".replace("\\", "/")

            # Always read as bytes to handle both text and binary files correctly
            content = file_path.read_bytes()

            await sandbox().write_file(target_path, content)


async def copy_path_between_sandboxes(
    src: SandboxEnvironment,
    dst: SandboxEnvironment,
    path: str,
    *,
    dest: str | None = None,
) -> bool:
    """Copy a file or directory from one sandbox to another.

    Reproduces harbor's artifact bridge for separate verifier environments:
    the file/dir at ``path`` in the agent sandbox is recreated at ``dest``
    (defaulting to the same path) in the verifier sandbox. A missing source is
    skipped, matching harbor's best-effort artifact upload.

    Args:
        src: Sandbox to read from (the agent environment).
        dst: Sandbox to write to (the verifier environment).
        path: Absolute source path in ``src``.
        dest: Target path in ``dst``. Defaults to ``path``.

    Returns:
        ``True`` if the path existed and was copied, ``False`` if it was absent.
    """
    dest = dest or path

    if (await src.exec(["test", "-e", path])).returncode != 0:
        return False

    is_dir = (await src.exec(["test", "-d", path])).returncode == 0

    # Fast path: when both endpoints are docker containers, let the daemon move
    # the bytes with ``docker cp`` (binary-safe, streamed, no base64 round-trip
    # and no in-process buffering — unlike read_file/write_file). Falls back to
    # the portable tar-through-host route below for any non-docker provider.
    src_container = await _docker_container(src)
    dst_container = await _docker_container(dst)
    if (
        src_container
        and dst_container
        and await _docker_cp_between(
            dst, src_container, dst_container, path, dest, is_dir=is_dir
        )
    ):
        return True

    if not is_dir:
        contents = await src.read_file(path, text=False)
        await dst.write_file(dest, contents)
        return True

    # Directory: archive its contents in the source, ship the tarball as bytes,
    # then unpack it at the destination. read_file/write_file alone cannot move
    # a whole tree, and exec stdout is text (unsafe for binary archives).
    transfer_archive = posixpath.join(
        posixpath.sep,
        "tmp",
        f".inspect_harbor_transfer-{secrets.token_hex(16)}.tar.gz",
    )
    pack = await src.exec(["tar", "-czf", transfer_archive, "-C", path, "."])
    if pack.returncode != 0:
        raise RuntimeError(f"Failed to archive {path} in source sandbox: {pack.stderr}")
    try:
        archive = await src.read_file(transfer_archive, text=False)
    finally:
        await src.exec(["rm", "-f", transfer_archive])

    await dst.write_file(transfer_archive, archive)
    try:
        await dst.exec(["mkdir", "-p", dest])
        unpack = await dst.exec(["tar", "-xzf", transfer_archive, "-C", dest])
    finally:
        await dst.exec(["rm", "-f", transfer_archive])
    if unpack.returncode != 0:
        raise RuntimeError(f"Failed to unpack archive into {dest}: {unpack.stderr}")
    return True


async def _docker_container(sbox: SandboxEnvironment) -> str | None:
    """Resolve a sandbox's docker container name, or ``None`` if not docker.

    Mirrors ``offsec_bench.artifacts._container_name``: a ``NotImplementedError``
    (local/k8s providers) or ``ConnectionError`` (container exited mid-teardown)
    means the ``docker cp`` fast path doesn't apply and the caller should use the
    portable route.
    """
    try:
        conn = await sbox.connection()
    except (NotImplementedError, ConnectionError):
        return None
    return conn.container if conn.type == "docker" else None


async def _docker_cp_between(
    dst: SandboxEnvironment,
    src_container: str,
    dst_container: str,
    path: str,
    dest: str,
    *,
    is_dir: bool,
) -> bool:
    """Copy ``path`` from one container to ``dest`` in another via ``docker cp``.

    The bytes stream through the docker daemon (and a host temp file), never
    through this process — so no base64 inflation, no read-file size cap, and no
    full-archive buffering in Python. Returns ``False`` on any ``docker cp``
    failure so the caller falls back to the portable tar-through-host route.

    Directory semantics match the fallback: the *contents* of ``path`` land in
    ``dest`` (via ``docker cp``'s ``SRC/.`` form), not a nested ``dest/basename``.
    """
    with tempfile.TemporaryDirectory() as td:
        if is_dir:
            staged = Path(td) / "tree"
            staged.mkdir()
            # Trailing "/." copies directory *contents*, mirroring `tar -C path .`.
            pull_src = f"{src_container}:{posixpath.join(path, '.')}"
            push_src = f"{staged}/."
            await dst.exec(["mkdir", "-p", dest])
        else:
            staged = Path(td) / "payload"
            pull_src = f"{src_container}:{path}"
            push_src = str(staged)
            parent = posixpath.dirname(dest)
            if parent:
                await dst.exec(["mkdir", "-p", parent])

        pull = await subprocess(
            ["docker", "cp", pull_src, str(staged)], capture_output=True
        )
        if not pull.success:
            logger.warning(
                "copy_path_between_sandboxes: docker cp pull failed (%s); "
                "falling back to tar-through-host.",
                pull.stderr.strip(),
            )
            return False

        push = await subprocess(
            ["docker", "cp", push_src, f"{dst_container}:{dest}"],
            capture_output=True,
        )
        if not push.success:
            logger.warning(
                "copy_path_between_sandboxes: docker cp push failed (%s); "
                "falling back to tar-through-host.",
                push.stderr.strip(),
            )
            return False
    return True


def resolve_env_vars(env_dict: dict[str, str]) -> dict[str, str]:
    """
    Resolve environment variable templates in a dictionary.

    Matches harbor's own ``resolve_env_vars`` (harbor/utils/env.py), with
    file-backed fallbacks for verifier secrets used by this repository.

    Args:
        env_dict: Dictionary with potentially templated values

    Returns:
        Dictionary with resolved values

    Raises:
        ValueError: If a required environment variable is not found and no
            default is provided.
    """
    resolved = {}

    for key, value in env_dict.items():
        match = _ENV_TEMPLATE_PATTERN.fullmatch(value)
        if match:
            var_name = match.group(1)
            default = match.group(2)
            if var_name in os.environ:
                resolved[key] = os.environ[var_name]
            elif (file_value := _resolve_file_backed_env_var(var_name)) is not None:
                resolved[key] = file_value
            elif default is not None:
                resolved[key] = default
            else:
                raise ValueError(
                    f"Environment variable '{var_name}' not found in host environment"
                )
        else:
            resolved[key] = value

    return resolved


def _resolve_file_backed_env_var(var_name: str) -> str | None:
    config = _FILE_BACKED_ENV_VARS.get(var_name)
    if config is None:
        return None

    path_env, default_path = config
    path = Path(os.environ.get(path_env) or default_path).expanduser()
    if not path.is_file():
        return None
    return path.read_text()


async def cleanup_sandbox_directories(
    *paths: str, sbox: SandboxEnvironment | None = None
) -> None:
    """Removes the specified directories from the sandbox.

    Errors are logged but not raised to ensure cleanup continues even if some operations fail.

    Args:
        *paths: Variable number of container paths to remove (e.g., "/tests", "/solution").
        sbox: Sandbox to clean up. Defaults to the sample's default sandbox.
    """
    target = sbox or sandbox()
    for path in paths:
        try:
            await target.exec(["rm", "-rf", path])
        except (RuntimeError, OSError, TimeoutError) as e:
            logger.warning("Failed to cleanup sandbox directory %s: %s", path, e)


async def cleanup_sandbox_env_vars(
    env_var_keys: list[str], sbox: SandboxEnvironment | None = None
) -> None:
    """Unsets the specified environment variables from the sandbox.

    Errors are logged but not raised to ensure cleanup continues even if some operations fail.

    Args:
        env_var_keys: List of environment variable names to unset (e.g., ["API_KEY", "SECRET"]).
        sbox: Sandbox to clean up. Defaults to the sample's default sandbox.
    """
    target = sbox or sandbox()
    for var_key in env_var_keys:
        try:
            await target.exec(["unset", var_key])
        except (RuntimeError, OSError, TimeoutError) as e:
            logger.warning(
                "Failed to cleanup sandbox environment variable %s: %s", var_key, e
            )
