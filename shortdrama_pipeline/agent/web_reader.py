from __future__ import annotations

import ipaddress
import json
import os
import re
import socket
import subprocess
import tempfile
import urllib.error
import urllib.request
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Callable
from urllib.parse import quote, urljoin, urlparse


_USER_AGENT = "ShortDrama-Agent/1.0 (public-source reader)"
_TEXT_SUFFIXES = {
    ".c", ".cc", ".cfg", ".cpp", ".css", ".csv", ".go", ".h", ".hpp",
    ".html", ".ini", ".java", ".js", ".json", ".jsx", ".md", ".mjs",
    ".py", ".rst", ".sh", ".sql", ".svg", ".toml", ".ts", ".tsx",
    ".txt", ".xml", ".yaml", ".yml",
}
_TEXT_CONTENT_TYPES = (
    "text/",
    "application/json",
    "application/javascript",
    "application/xml",
    "application/x-yaml",
)
_GITHUB_NAME_RE = re.compile(r"^[A-Za-z0-9_.-]+$")


def _validated_public_url(url: str) -> str:
    value = str(url or "").strip()
    parsed = urlparse(value)
    if parsed.scheme not in {"http", "https"}:
        raise ValueError("only public http(s) URLs are supported")
    if not parsed.hostname or parsed.username or parsed.password:
        raise ValueError("URL must contain a public hostname and no credentials")
    if parsed.port not in {None, 80, 443}:
        raise ValueError("only standard HTTP/HTTPS ports are supported")
    try:
        addresses = {
            item[4][0]
            for item in socket.getaddrinfo(
                parsed.hostname, parsed.port or (443 if parsed.scheme == "https" else 80)
            )
        }
    except socket.gaierror as error:
        raise ValueError(f"cannot resolve public hostname: {parsed.hostname}") from error
    if not addresses:
        raise ValueError(f"cannot resolve public hostname: {parsed.hostname}")
    for address in addresses:
        ip = ipaddress.ip_address(address)
        if not ip.is_global:
            raise ValueError("private, loopback, link-local, and reserved hosts are not allowed")
    return value


class _PublicRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[no-untyped-def]
        target = _validated_public_url(urljoin(req.full_url, newurl))
        return super().redirect_request(req, fp, code, msg, headers, target)


def _request_public_bytes(
    url: str,
    *,
    max_bytes: int,
    timeout_seconds: float = 30.0,
    headers: dict[str, str] | None = None,
) -> tuple[bytes, str, str, bool]:
    safe_url = _validated_public_url(url)
    request_headers = {
        "User-Agent": _USER_AGENT,
        "Accept": "text/html,text/plain,application/json,application/xml;q=0.9,*/*;q=0.2",
    }
    request_headers.update(headers or {})
    request = urllib.request.Request(safe_url, headers=request_headers)
    opener = urllib.request.build_opener(_PublicRedirectHandler())
    try:
        with opener.open(request, timeout=max(1.0, float(timeout_seconds))) as response:
            final_url = _validated_public_url(response.geturl())
            content_type = str(response.headers.get_content_type() or "").lower()
            payload = response.read(max_bytes + 1)
    except urllib.error.HTTPError as error:
        detail = error.read(800).decode("utf-8", errors="replace")
        raise RuntimeError(f"public URL returned HTTP {error.code}: {detail}") from error
    except urllib.error.URLError as error:
        raise RuntimeError(f"could not read public URL: {error.reason}") from error
    truncated = len(payload) > max_bytes
    return payload[:max_bytes], final_url, content_type, truncated


class _VisibleHTMLParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._ignored_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"script", "style", "noscript", "svg"}:
            self._ignored_depth += 1
        elif not self._ignored_depth and tag in {
            "article", "br", "div", "footer", "h1", "h2", "h3", "h4", "header",
            "li", "main", "p", "section", "table", "td", "th", "tr",
        }:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style", "noscript", "svg"} and self._ignored_depth:
            self._ignored_depth -= 1
        elif not self._ignored_depth and tag in {"li", "p", "section", "tr"}:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._ignored_depth:
            self.parts.append(data)

    def text(self) -> str:
        joined = "".join(self.parts)
        lines = [re.sub(r"\s+", " ", line).strip() for line in joined.splitlines()]
        return "\n".join(line for line in lines if line)


def read_public_url(url: str, *, max_chars: int = 30000) -> dict[str, Any]:
    max_chars = max(1000, min(int(max_chars), 100000))
    payload, final_url, content_type, byte_truncated = _request_public_bytes(
        url, max_bytes=max_chars * 4
    )
    if content_type and not any(
        content_type.startswith(allowed) for allowed in _TEXT_CONTENT_TYPES
    ):
        raise ValueError(f"URL is not a readable text document ({content_type})")
    text = payload.decode("utf-8", errors="replace")
    if content_type == "text/html" or "<html" in text[:1000].lower():
        parser = _VisibleHTMLParser()
        parser.feed(text)
        text = parser.text()
    text = text.strip()
    truncated = byte_truncated or len(text) > max_chars
    return {
        "url": final_url,
        "content_type": content_type or "text/plain",
        "content": text[:max_chars],
        "truncated": truncated,
    }


def _github_repository_coordinates(repository: str) -> tuple[str, str]:
    value = str(repository or "").strip()
    if "://" in value:
        parsed = urlparse(value)
        if parsed.scheme != "https" or parsed.hostname not in {"github.com", "www.github.com"}:
            raise ValueError("repository must be a public github.com URL or owner/repo")
        parts = [part for part in parsed.path.split("/") if part]
    else:
        parts = [part for part in value.split("/") if part]
        if parts and parts[0].lower() in {"github.com", "www.github.com"}:
            parts = parts[1:]
    if len(parts) < 2:
        raise ValueError("repository must identify owner/repo")
    owner, repo = parts[0], re.sub(r"\.git$", "", parts[1], flags=re.IGNORECASE)
    if not _GITHUB_NAME_RE.fullmatch(owner) or not _GITHUB_NAME_RE.fullmatch(repo):
        raise ValueError("invalid GitHub owner or repository name")
    return owner, repo


def _github_headers() -> dict[str, str]:
    headers = {"Accept": "application/vnd.github+json"}
    token = str(
        os.environ.get("SHORTDRAMA_GITHUB_TOKEN")
        or os.environ.get("GITHUB_TOKEN")
        or ""
    ).strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _github_json(url: str) -> Any:
    payload, _final_url, _content_type, truncated = _request_public_bytes(
        url, max_bytes=2_000_000, headers=_github_headers()
    )
    if truncated:
        raise RuntimeError("GitHub API response exceeded the safe size limit")
    return json.loads(payload.decode("utf-8"))


def _is_probably_text_path(path: str) -> bool:
    name = path.rsplit("/", 1)[-1].lower()
    if name.startswith("readme") or name in {"license", "makefile", "dockerfile"}:
        return True
    dot = name.rfind(".")
    return dot >= 0 and name[dot:] in _TEXT_SUFFIXES


def _repository_path_rank(path: str) -> tuple[int, int, str]:
    lowered = path.lower()
    name = lowered.rsplit("/", 1)[-1]
    depth = lowered.count("/")
    if name.startswith("readme"):
        priority = 0
    elif lowered == "index.html":
        priority = 1
    elif name in {"license", "license.md", "pyproject.toml", "package.json"}:
        priority = 2
    elif lowered.startswith("docs/"):
        priority = 3
    else:
        priority = 4
    return priority, depth, lowered


def _select_repository_paths(
    blobs: dict[str, dict[str, Any]],
    paths: list[str] | None,
    max_files: int,
) -> list[str]:
    requested_paths = [str(path or "").strip().lstrip("/") for path in (paths or [])]
    requested_paths = [path for path in requested_paths if path]
    if requested_paths:
        missing = [path for path in requested_paths if path not in blobs]
        if missing:
            raise ValueError("repository paths not found: " + ", ".join(missing[:8]))
        return requested_paths[:max_files]
    candidates = [
        path
        for path, item in blobs.items()
        if _is_probably_text_path(path) and int(item.get("size") or 0) <= 300_000
    ]
    return sorted(candidates, key=_repository_path_rank)[:max_files]


def _assemble_repository_result(
    *,
    owner: str,
    repo: str,
    branch: str,
    description: str,
    blobs: dict[str, dict[str, Any]],
    selected: list[str],
    max_chars: int,
    load_file: Callable[[str, int], tuple[bytes, str, str, bool]],
    tree_truncated: bool = False,
) -> dict[str, Any]:

    chunks: list[str] = []
    files: list[dict[str, Any]] = []
    remaining = max_chars
    for path in selected:
        if remaining <= 0:
            break
        item = blobs[path]
        per_file_limit = min(300_000, max(4000, remaining * 4))
        payload, final_url, content_type, byte_truncated = load_file(
            path, per_file_limit
        )
        text = payload.decode("utf-8", errors="replace").strip()
        header = f"\n===== {path} =====\n"
        allowance = max(0, remaining - len(header))
        excerpt = text[:allowance]
        chunks.append(header + excerpt)
        remaining -= len(header) + len(excerpt)
        files.append(
            {
                "path": path,
                "url": final_url,
                "size": int(item.get("size") or len(payload)),
                "content_type": content_type or "text/plain",
                "truncated": byte_truncated or len(text) > len(excerpt),
            }
        )

    tree_paths = sorted(blobs)[:300]
    content = (
        f"Repository: {owner}/{repo}\n"
        f"Default branch: {branch}\n"
        f"Description: {description.strip()}\n"
        f"File tree ({len(blobs)} files; showing {len(tree_paths)}; "
        f"complete: {'no' if tree_truncated else 'yes'}):\n"
        + "\n".join(tree_paths)
        + "\n"
        + "".join(chunks)
    )
    return {
        "repository": f"{owner}/{repo}",
        "repository_url": f"https://github.com/{owner}/{repo}",
        "default_branch": branch,
        "files": files,
        "content": content[:max_chars],
        "truncated": (
            tree_truncated or len(content) > max_chars or len(selected) > len(files)
        ),
    }


def _run_git(arguments: list[str], *, timeout_seconds: float = 45.0) -> bytes:
    environment = {
        **os.environ,
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_LFS_SKIP_SMUDGE": "1",
    }
    try:
        completed = subprocess.run(
            ["git", "-c", "protocol.file.allow=never", *arguments],
            check=True,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout_seconds,
            env=environment,
        )
    except subprocess.TimeoutExpired as error:
        raise RuntimeError("bounded public GitHub clone timed out") from error
    except subprocess.CalledProcessError as error:
        detail = error.stderr.decode("utf-8", errors="replace")[-800:]
        raise RuntimeError(f"could not read public GitHub repository: {detail}") from error
    return completed.stdout


def _read_github_repository_with_git(
    owner: str,
    repo: str,
    *,
    paths: list[str] | None,
    max_files: int,
    max_chars: int,
) -> dict[str, Any]:
    repository_url = f"https://github.com/{owner}/{repo}.git"
    with tempfile.TemporaryDirectory(prefix="shortdrama-github-") as temporary:
        git_dir = Path(temporary) / "repository.git"
        _run_git(
            [
                "clone",
                "--bare",
                "--depth=1",
                "--filter=blob:none",
                "--quiet",
                repository_url,
                str(git_dir),
            ]
        )
        branch = _run_git(
            ["--git-dir", str(git_dir), "symbolic-ref", "--short", "HEAD"]
        ).decode("utf-8", errors="replace").strip()
        if branch.startswith("refs/heads/"):
            branch = branch.removeprefix("refs/heads/")
        tree_output = _run_git(
            ["--git-dir", str(git_dir), "ls-tree", "-r", "-l", "HEAD"]
        ).decode("utf-8", errors="replace")
        blobs: dict[str, dict[str, Any]] = {}
        for line in tree_output.splitlines():
            metadata, separator, path = line.partition("\t")
            if not separator or not path:
                continue
            fields = metadata.split()
            if len(fields) < 4 or fields[1] != "blob":
                continue
            try:
                size = int(fields[3])
            except ValueError:
                continue
            blobs[path] = {"path": path, "type": "blob", "size": size}
        selected = _select_repository_paths(blobs, paths, max_files)

        def load_file(path: str, max_bytes: int) -> tuple[bytes, str, str, bool]:
            size = int(blobs[path].get("size") or 0)
            if size > 300_000:
                raise ValueError(f"repository text file is too large: {path}")
            payload = _run_git(
                ["--git-dir", str(git_dir), "show", f"HEAD:{path}"]
            )
            raw_url = (
                f"https://raw.githubusercontent.com/{quote(owner)}/{quote(repo)}/"
                f"{quote(branch, safe='')}/{quote(path, safe='/')}"
            )
            return payload[:max_bytes], raw_url, "text/plain", len(payload) > max_bytes

        return _assemble_repository_result(
            owner=owner,
            repo=repo,
            branch=branch or "HEAD",
            description="",
            blobs=blobs,
            selected=selected,
            max_chars=max_chars,
            load_file=load_file,
        )


def read_github_repository(
    repository: str,
    *,
    paths: list[str] | None = None,
    max_files: int = 12,
    max_chars: int = 60000,
) -> dict[str, Any]:
    owner, repo = _github_repository_coordinates(repository)
    max_files = max(1, min(int(max_files), 20))
    max_chars = max(2000, min(int(max_chars), 120000))
    api_root = f"https://api.github.com/repos/{quote(owner)}/{quote(repo)}"
    try:
        metadata = _github_json(api_root)
        if not isinstance(metadata, dict) or metadata.get("private"):
            raise ValueError("repository is not a readable public GitHub repository")
        branch = str(metadata.get("default_branch") or "main")
        tree = _github_json(
            f"{api_root}/git/trees/{quote(branch, safe='')}?recursive=1"
        )
    except RuntimeError as error:
        if "HTTP 403" not in str(error) and "HTTP 429" not in str(error):
            raise
        return _read_github_repository_with_git(
            owner,
            repo,
            paths=paths,
            max_files=max_files,
            max_chars=max_chars,
        )
    entries = tree.get("tree") if isinstance(tree, dict) else None
    if not isinstance(entries, list):
        raise RuntimeError("GitHub did not return a repository file tree")
    blobs = {
        str(item.get("path") or ""): item
        for item in entries
        if isinstance(item, dict) and item.get("type") == "blob" and item.get("path")
    }
    selected = _select_repository_paths(blobs, paths, max_files)

    def load_file(path: str, max_bytes: int) -> tuple[bytes, str, str, bool]:
        raw_url = (
            f"https://raw.githubusercontent.com/{quote(owner)}/{quote(repo)}/"
            f"{quote(branch, safe='')}/{quote(path, safe='/')}"
        )
        return _request_public_bytes(
            raw_url,
            max_bytes=max_bytes,
            headers={"Accept": "text/plain,*/*;q=0.1"},
        )

    return _assemble_repository_result(
        owner=owner,
        repo=repo,
        branch=branch,
        description=str(metadata.get("description") or ""),
        blobs=blobs,
        selected=selected,
        max_chars=max_chars,
        load_file=load_file,
        tree_truncated=bool(tree.get("truncated")) if isinstance(tree, dict) else False,
    )
