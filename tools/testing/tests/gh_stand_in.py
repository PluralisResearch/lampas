"""A stand-in for GitHub's API at the `gh api` calls `tools/land` makes, over the state in LAND_GH_STATE: the four
GraphQL operations, the workflow runs on queue branches and the base branch's rules. `test_land.py` describes the
state's fields and what each answer means for a landing, and writes this file as `gh` on PATH.
"""

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any


def rollup(listed: list[list[Any]]) -> dict[str, Any]:
    """The status check rollup of `listed`, each a check's name, status and conclusion, numbered from 1."""
    nodes = [
        {
            "__typename": "CheckRun",
            "databaseId": i,
            "name": n,
            "status": s,
            "conclusion": c,
            "detailsUrl": "https://ci/" + n,
        }
        for i, (n, s, c) in enumerate(listed, 1)
    ]
    return {"contexts": {"totalCount": len(nodes), "nodes": nodes}}


def git(state: dict[str, Any], *a: str) -> str:
    """Run git in the origin and return its output, stripped."""
    command = ["git", "-C", state["origin"], *a]
    return subprocess.run(command, capture_output=True, text=True, check=False).stdout.strip()


def squash(state: dict[str, Any]) -> None:
    """Squash the head onto origin's main and delete the branch, as the merge queue does."""
    tree = git(state, "merge-tree", "--write-tree", "main", state["head"]).splitlines()[0]
    state["merged"] = git(state, "commit-tree", tree, "-p", "main", "-m", "squash (#7)")
    git(state, "update-ref", "refs/heads/main", state["merged"])
    git(state, "update-ref", "-d", "refs/heads/" + state["branch"])


def runs(state: dict[str, Any], field: dict[str, str]) -> dict[str, Any]:
    """The workflow runs on queue branches, newest first, filtered by `branch` when given."""
    built_on = git(state, "rev-parse", "main")
    listed = [{"head_branch": "gh-readonly-queue/main/pr-70-" + built_on, "head_sha": "7" * 40}]
    listed += [{"head_branch": "gh-readonly-queue/main/pr-7-" + built_on, "head_sha": state["last_group"]}]
    asked = [r for r in listed if r["head_sha"] and field.get("branch", r["head_branch"]) == r["head_branch"]]
    return {"workflow_runs": asked}


def group_checks(state: dict[str, Any], field: dict[str, str]) -> dict[str, Any]:
    """The checks of the merge group `oid` names, red where `group_red` says and cancelled after `cancelled_after`."""
    red = state["group_red"]
    listed = [[n, "COMPLETED", "FAILURE" if n in red else "SUCCESS"] for n, _, _ in state["checks"]]
    listed += [[n, "COMPLETED", "FAILURE"] for n in red if n not in [c[0] for c in state["checks"]]]
    running = state["cancelled_after"]
    if running is not None:
        stopped = ["IN_PROGRESS", None] if running > 0 else ["COMPLETED", "CANCELLED"]
        listed = [[n, s, c] if c == "FAILURE" else [n, *stopped] for n, s, c in listed]
        state["cancelled_after"] = running - 1
    found = {"statusCheckRollup": rollup(listed)} if field["oid"] == state["last_group"] else None
    return {"data": {"repository": {"object": found}}}


def pull_request(state: dict[str, Any]) -> dict[str, Any]:
    """Pull request 7 as a look reads it, after moving the queue on by one look."""
    queue, lagging = state["queue"], state["lagging"]
    if lagging:
        state["lagging"] = lagging - 1
        if lagging == 1:
            squash(state)
    elif queue and (queue["shown"] or queue["outcome"] == "fast"):
        if queue["outcome"] == "merge":
            squash(state)
        state["lagging"] = state["lag_reads"] if queue["outcome"] == "lag" else 0
        state["queue"] = None
    elif queue:
        queue["shown"] = True
    listed = state["checks"]
    if state["pending"] > 0:
        state["pending"] -= 1
        listed = [[n, "IN_PROGRESS", None] for n, _, _ in listed]
    merged, queue = state["merged"], state["queue"]
    pull = {
        "id": "PR_7",
        "url": "https://pr/7",
        "state": "MERGED" if merged else "OPEN",
        "isDraft": False,
        "baseRefName": "main",
        "headRefName": state["branch"],
        "headRefOid": state["head"],
        "body": state["body"],
        "mergeCommit": {"oid": merged} if merged else None,
        "mergeQueueEntry": {"headCommit": {"oid": queue["oid"]}} if queue else None,
        "timelineItems": {"nodes": [{"reason": state["removed"]}] if state["removed"] else []},
        "commits": {"nodes": [{"commit": {"oid": state["head"], "statusCheckRollup": rollup(listed)}}]},
    }
    return {"data": {"repository": {"pullRequest": pull}}}


def enqueue(state: dict[str, Any], field: dict[str, str]) -> dict[str, Any] | str:
    """Put the head `oid` names in the queue, its group the next of `groups`; or the error when the head moved."""
    if field["oid"] != state["head"]:
        return "gh: the head moved"
    state["queue"] = {"oid": f"{len(state['calls']):040d}", "outcome": state["groups"].pop(0), "shown": False}
    state["last_group"] = state["queue"]["oid"]
    return {"data": {"enqueuePullRequest": {"mergeQueueEntry": {"id": "MQE"}}}}


def answer(state: dict[str, Any], args: list[str]) -> dict[str, Any] | list[Any] | str:
    """The reply to one `gh api` call, its arguments after `api`, or the error the call exits with."""
    field = {a.split("=", 1)[0]: a.split("=", 1)[1] for a in args if "=" in a}
    query = field.get("query", "")
    if args[0].endswith("/actions/runs"):
        return runs(state, field)
    if args[0].startswith("repos/"):
        checks = [{"context": n} for n in state["required"]]
        return [{"type": "required_status_checks", "parameters": {"required_status_checks": checks}}]
    if "LandEnqueue" in query:
        return enqueue(state, field)
    if "LandBody" in query:
        state["body"] = field["body"]
        return {"data": {}}
    if "LandCommit" in query:
        return group_checks(state, field)
    return pull_request(state)


def main(argv: list[str]) -> int | str:
    """Answer one `gh api` call from the state file and write the state back, as GitHub keeps it between calls."""
    path = Path(os.environ["LAND_GH_STATE"])
    state = json.loads(path.read_text(encoding="utf-8"))
    args = argv[1:]
    state["calls"].append(args)
    reply = answer(state, args)
    if isinstance(reply, str):
        return reply
    path.write_text(json.dumps(state), encoding="utf-8")
    print(json.dumps(reply))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
