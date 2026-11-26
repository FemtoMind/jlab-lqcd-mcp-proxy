# github_tools.py
# GitHub REST API utilities for JLab LQCD MCP Proxy
# Allows Slurm compute nodes / Codex to interact with GitHub without direct internet access.

import base64
import os
import tarfile
import io
from typing import Any, Optional
import httpx


GITHUB_API_BASE = "https://api.github.com"


def _get_headers(token: Optional[str] = None) -> dict[str, str]:
    """Build GitHub API headers, falling back to GITHUB_TOKEN environment variable."""
    tok = token or os.getenv("GITHUB_TOKEN") or os.getenv("GITHUB_PERSONAL_ACCESS_TOKEN")
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "JLab-LQCD-MCP-Proxy/1.0",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    if tok:
        headers["Authorization"] = f"Bearer {tok.strip()}"
    return headers


def github_get_file_content(
    repo: str,
    path: str,
    ref: Optional[str] = None,
    token: Optional[str] = None,
) -> dict[str, Any]:
    """
    Get file contents or directory listing from a GitHub repository.
    repo: 'owner/repo' (e.g. 'FemtoMind/jlab-lqcd-mcp-proxy')
    path: path to file or directory
    ref: branch, tag, or commit SHA (default: default branch)
    """
    url = f"{GITHUB_API_BASE}/repos/{repo.strip()}/contents/{path.lstrip('/')}"
    params = {}
    if ref:
        params["ref"] = ref

    headers = _get_headers(token)

    try:
        with httpx.Client(timeout=15.0) as client:
            resp = client.get(url, headers=headers, params=params)
            if resp.status_code == 404:
                return {"error": f"File or path '{path}' not found in repository '{repo}'."}
            if resp.status_code == 401:
                return {"error": "GitHub Authentication failed (401 Unauthorized). Please check your PAT token."}
            if resp.status_code == 403:
                return {"error": f"GitHub API rate limit or permission error (403 Forbidden): {resp.text}"}

            resp.raise_for_status()
            data = resp.json()

            # If it's a directory
            if isinstance(data, list):
                items = [
                    {"name": item.get("name"), "type": item.get("type"), "size": item.get("size"), "path": item.get("path")}
                    for item in data
                ]
                return {"type": "directory", "path": path, "items": items}

            # If it's a single file
            if data.get("encoding") == "base64" and "content" in data:
                try:
                    decoded = base64.b64decode(data["content"]).decode("utf-8", errors="replace")
                    return {
                        "type": "file",
                        "path": data.get("path"),
                        "size": data.get("size"),
                        "sha": data.get("sha"),
                        "content": decoded,
                    }
                except Exception as e:
                    return {"type": "file", "path": data.get("path"), "error": f"Binary or undecodable file: {e}"}

            return data
    except Exception as e:
        return {"error": f"Failed to get file content: {e}"}


def github_create_pull_request(
    repo: str,
    title: str,
    head: str,
    base: str = "main",
    body: str = "",
    token: Optional[str] = None,
) -> dict[str, Any]:
    """
    Create a Pull Request on a GitHub repository.
    repo: 'owner/repo'
    title: Title of the PR
    head: Name of the branch containing changes
    base: Branch to merge into (e.g. 'main' or 'master')
    body: Description of the PR
    """
    url = f"{GITHUB_API_BASE}/repos/{repo.strip()}/pulls"
    headers = _get_headers(token)
    payload = {
        "title": title,
        "head": head,
        "base": base,
        "body": body,
    }

    try:
        with httpx.Client(timeout=15.0) as client:
            resp = client.post(url, headers=headers, json=payload)
            if resp.status_code in (401, 403, 404, 422):
                return {"error": f"GitHub API error ({resp.status_code}): {resp.text}"}
            resp.raise_for_status()
            data = resp.json()
            return {
                "success": True,
                "pr_number": data.get("number"),
                "html_url": data.get("html_url"),
                "state": data.get("state"),
                "title": data.get("title"),
            }
    except Exception as e:
        return {"error": f"Failed to create pull request: {e}"}


def github_merge_pull_request(
    repo: str,
    pull_number: int,
    commit_title: Optional[str] = None,
    merge_method: str = "merge",
    token: Optional[str] = None,
) -> dict[str, Any]:
    """
    Merge a Pull Request on a GitHub repository.
    repo: 'owner/repo'
    pull_number: The PR number (e.g. 42)
    commit_title: Optional title for the merge commit
    merge_method: 'merge', 'squash', or 'rebase' (default: 'merge')
    """
    url = f"{GITHUB_API_BASE}/repos/{repo.strip()}/pulls/{pull_number}/merge"
    headers = _get_headers(token)
    payload: dict[str, Any] = {"merge_method": merge_method}
    if commit_title:
        payload["commit_title"] = commit_title

    try:
        with httpx.Client(timeout=15.0) as client:
            resp = client.put(url, headers=headers, json=payload)
            if resp.status_code in (401, 403, 404, 405, 409):
                return {"error": f"GitHub API error ({resp.status_code}): {resp.text}"}
            resp.raise_for_status()
            data = resp.json()
            return {
                "success": data.get("merged", False),
                "sha": data.get("sha"),
                "message": data.get("message"),
            }
    except Exception as e:
        return {"error": f"Failed to merge pull request: {e}"}


def github_search_code(
    query: str,
    repo: Optional[str] = None,
    max_results: int = 5,
    token: Optional[str] = None,
) -> list[dict[str, Any]]:
    """
    Search code across GitHub or within a specific repository.
    query: search keywords or code symbols
    repo: optional 'owner/repo' filter
    """
    q = query
    if repo:
        q = f"{q} repo:{repo.strip()}"

    url = f"{GITHUB_API_BASE}/search/code"
    headers = _get_headers(token)
    params = {"q": q, "per_page": min(max_results, 30)}

    try:
        with httpx.Client(timeout=15.0) as client:
            resp = client.get(url, headers=headers, params=params)
            if resp.status_code != 200:
                return [{"error": f"GitHub Search API returned status {resp.status_code}: {resp.text}"}]
            data = resp.json()
            items = data.get("items", [])
            results = []
            for item in items[:max_results]:
                results.append({
                    "name": item.get("name"),
                    "path": item.get("path"),
                    "repository": item.get("repository", {}).get("full_name"),
                    "html_url": item.get("html_url"),
                })
            return results
    except Exception as e:
        return [{"error": f"Failed to search code: {e}"}]


def github_create_or_update_file(
    repo: str,
    path: str,
    content: str,
    commit_message: str,
    branch: str = "main",
    sha: Optional[str] = None,
    token: Optional[str] = None,
) -> dict[str, Any]:
    """
    Create or update a single file directly in a GitHub repository via REST API.
    If updating an existing file, sha of the existing file can be provided (or auto-discovered).
    """
    url = f"{GITHUB_API_BASE}/repos/{repo.strip()}/contents/{path.lstrip('/')}"
    headers = _get_headers(token)

    # If sha is not provided, try to discover it if file exists
    if not sha:
        try:
            with httpx.Client(timeout=10.0) as client:
                get_resp = client.get(url, headers=headers, params={"ref": branch})
                if get_resp.status_code == 200:
                    sha = get_resp.json().get("sha")
        except Exception:
            pass

    encoded_content = base64.b64encode(content.encode("utf-8")).decode("utf-8")
    payload = {
        "message": commit_message,
        "content": encoded_content,
        "branch": branch,
    }
    if sha:
        payload["sha"] = sha

    try:
        with httpx.Client(timeout=15.0) as client:
            resp = client.put(url, headers=headers, json=payload)
            if resp.status_code in (401, 403, 404, 422):
                return {"error": f"GitHub API error ({resp.status_code}): {resp.text}"}
            resp.raise_for_status()
            data = resp.json()
            return {
                "success": True,
                "commit_sha": data.get("commit", {}).get("sha"),
                "content_path": data.get("content", {}).get("path"),
            }
    except Exception as e:
        return {"error": f"Failed to commit file: {e}"}


def github_create_branch(
    repo: str,
    new_branch: str,
    from_branch: str = "main",
    token: Optional[str] = None,
) -> dict[str, Any]:
    """
    Create a new branch from an existing base branch.
    repo: 'owner/repo'
    new_branch: Name of the new branch to create
    from_branch: Existing branch to branch off from (default: 'main')
    """
    headers = _get_headers(token)
    repo_clean = repo.strip()
    new_branch_clean = new_branch.strip().lstrip("refs/heads/")
    from_branch_clean = from_branch.strip().lstrip("refs/heads/")

    try:
        with httpx.Client(timeout=15.0) as client:
            # 1. Get SHA of from_branch
            ref_url = f"{GITHUB_API_BASE}/repos/{repo_clean}/git/ref/heads/{from_branch_clean}"
            resp = client.get(ref_url, headers=headers)
            if resp.status_code != 200:
                # Try fallback ref lookup
                ref_url = f"{GITHUB_API_BASE}/repos/{repo_clean}/git/refs/heads/{from_branch_clean}"
                resp = client.get(ref_url, headers=headers)
                if resp.status_code != 200:
                    return {"error": f"Failed to find source branch '{from_branch_clean}': {resp.text}"}

            data = resp.json()
            if isinstance(data, list):
                data = data[0]
            sha = data.get("object", {}).get("sha")
            if not sha:
                return {"error": f"Could not determine commit SHA for branch '{from_branch_clean}'"}

            # 2. Create the new ref
            create_url = f"{GITHUB_API_BASE}/repos/{repo_clean}/git/refs"
            payload = {
                "ref": f"refs/heads/{new_branch_clean}",
                "sha": sha,
            }
            create_resp = client.post(create_url, headers=headers, json=payload)
            if create_resp.status_code == 422:
                # Branch might already exist
                return {"success": True, "branch": new_branch_clean, "sha": sha, "already_exists": True}
            create_resp.raise_for_status()
            create_data = create_resp.json()
            return {
                "success": True,
                "branch": new_branch_clean,
                "sha": create_data.get("object", {}).get("sha", sha),
                "ref": create_data.get("ref"),
            }
    except Exception as e:
        return {"error": f"Failed to create branch: {e}"}


def github_delete_branch(
    repo: str,
    branch: str,
    token: Optional[str] = None,
) -> dict[str, Any]:
    """
    Delete a branch from a GitHub repository.
    repo: 'owner/repo'
    branch: Name of the branch to delete
    """
    headers = _get_headers(token)
    repo_clean = repo.strip()
    branch_clean = branch.strip().lstrip("refs/heads/")
    url = f"{GITHUB_API_BASE}/repos/{repo_clean}/git/refs/heads/{branch_clean}"

    try:
        with httpx.Client(timeout=15.0) as client:
            resp = client.delete(url, headers=headers)
            if resp.status_code == 204:
                return {"success": True, "branch": branch_clean, "message": "Branch deleted successfully"}
            if resp.status_code == 404:
                return {"success": True, "branch": branch_clean, "message": "Branch did not exist"}
            return {"error": f"Failed to delete branch ({resp.status_code}): {resp.text}"}
    except Exception as e:
        return {"error": f"Failed to delete branch: {e}"}


