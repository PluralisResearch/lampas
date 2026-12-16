"""GitHub's side of `tools/land` (`pluralis.testing.land`): a pull request's state, the checks on a commit, the checks
the base branch's rules require, the merge queue and the pull request's body. Each is one `gh api` call from the
repository's top folder, so gh's own login and its `{owner}` and `{repo}` placeholders hold, bounded by GH_BOUND_S.

A call gh fails, or one past its bound, comes back as `Failed` with gh's last words, never as an exception, so the
command says which step it stopped at in one line. The queue is entered only by `enqueuePullRequest` with
`expectedHeadOid`, so GitHub lands no head but the one whose checks were read; nothing here merges or bypasses a rule.
"""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from pluralis.testing.land_repo import run

# units: seconds. A gh call past GH_BOUND_S has hung
GH_BOUND_S: Final = 120.0
# why: the conclusions a finished check passes with; GitHub reports a job its workflow left out as skipped
PASSING: Final = frozenset({"SUCCESS", "SKIPPED", "NEUTRAL"})
# why: the most checks one commit's rollup holds that a page of 100 reads whole; more is refused, never cut short
MAX_CHECKS: Final = 100
# why: the repository's newest merge-group runs read for a failed group's commit, one page at the API's largest size;
# the queue holds at most 5 groups of a few workflows each, and the landing reads them once its group leaves
GROUP_RUNS: Final = 100

ROLLUP: Final = """statusCheckRollup { contexts(first: 100) { totalCount nodes { __typename
  ... on CheckRun { databaseId name status conclusion detailsUrl }
  ... on StatusContext { context state targetUrl } } } }"""
PULL_QUERY: Final = f"""query LandPull($owner: String!, $name: String!, $number: Int!) {{
  repository(owner: $owner, name: $name) {{ pullRequest(number: $number) {{
    id url state isDraft baseRefName headRefName headRefOid body
    mergeCommit {{ oid }}
    mergeQueueEntry {{ headCommit {{ oid }} }}
    timelineItems(last: 1, itemTypes: [REMOVED_FROM_MERGE_QUEUE_EVENT]) {{
      nodes {{ ... on RemovedFromMergeQueueEvent {{ reason }} }} }}
    commits(last: 1) {{ nodes {{ commit {{ oid {ROLLUP} }} }} }} }} }} }}"""
COMMIT_QUERY: Final = f"""query LandCommit($owner: String!, $name: String!, $oid: GitObjectID!) {{
  repository(owner: $owner, name: $name) {{ object(oid: $oid) {{ ... on Commit {{ {ROLLUP} }} }} }} }}"""
ENQUEUE_MUTATION: Final = """mutation LandEnqueue($id: ID!, $oid: GitObjectID!) {
  enqueuePullRequest(input: {pullRequestId: $id, expectedHeadOid: $oid}) { mergeQueueEntry { id } } }"""
BODY_MUTATION: Final = """mutation LandBody($id: ID!, $body: String!) {
  updatePullRequest(input: {pullRequestId: $id, body: $body}) { pullRequest { id } } }"""


@dataclass(frozen=True, slots=True, kw_only=True)
class Failed:
    """A gh call that failed: what was asked and gh's last words."""

    reason: str


@dataclass(frozen=True, slots=True, kw_only=True)
class Check:
    """One check on a commit: a workflow's job or a commit status, whether it finished and how, and its page."""

    name: str
    done: bool
    conclusion: str
    url: str

    @property
    def passed(self) -> bool:
        """Whether it finished with a passing conclusion."""
        return self.done and self.conclusion in PASSING


@dataclass(frozen=True, slots=True, kw_only=True)
class Pull:
    """A pull request as the landing reads it. `group_head` is the merge group's commit while the pull request is in
    the queue, and `removed` GitHub's reason for its last removal from the queue."""

    node_id: str
    url: str
    state: str
    draft: bool
    base: str
    branch: str
    head: str
    body: str
    merged_as: str | None
    queued: bool
    group_head: str | None
    removed: str | None
    checks: tuple[Check, ...]


def _gh(repo: Path, *fields: str) -> Any:
    """One `gh api` call with `fields` as its arguments: its JSON reply, or `Failed` with why it failed."""
    ran = run(["gh", "api", *fields], cwd=repo, bound_s=GH_BOUND_S)
    if not ran.ok:
        return Failed(reason=f"gh api failed: {ran.words()}")
    return json.loads(ran.out)


def _graphql(repo: Path, query: str, **variables: str | int) -> Any:
    """One GraphQL call on this repository, `owner` and `name` filled in by gh from the repository's remote."""
    fields = ["graphql", "-F", "owner={owner}", "-F", "name={repo}", "-f", f"query={query}"]
    for key, value in variables.items():
        fields += ["-F", f"{key}={value}"] if isinstance(value, int) else ["-f", f"{key}={value}"]
    return _gh(repo, *fields)


def _check(node: Mapping[str, Any]) -> tuple[int | None, Check]:
    """One context of a commit's status rollup as a check, beside its check run's id, which GitHub numbers in the order
    it creates the runs; a commit status has none, since GitHub keeps only the newest of each context."""
    if node["__typename"] == "CheckRun":
        done = node["status"] == "COMPLETED"
        conclusion = node["conclusion"] or node["status"]
        url = node["detailsUrl"] or ""
        return node["databaseId"], Check(name=node["name"], done=done, conclusion=conclusion, url=url)
    state = node["state"]
    done = state not in {"PENDING", "EXPECTED"}
    return None, Check(name=node["context"], done=done, conclusion=state, url=node["targetUrl"] or "")


def _checks(rollup: Mapping[str, Any] | None) -> tuple[Check, ...] | Failed:
    """The checks of a commit's status rollup, none when it has no rollup yet, each check run by the newest run of its
    name. The rollup keeps every run, and a newer one supersedes an older one (a run its concurrency group cancelled,
    or a draft's), as the base branch's rules count it."""
    if rollup is None:
        return ()
    contexts = rollup["contexts"]
    if contexts["totalCount"] > MAX_CHECKS:
        return Failed(reason=f"the commit has {contexts['totalCount']} checks, more than the {MAX_CHECKS} read")
    read = [_check(node) for node in contexts["nodes"]]
    newest: dict[str, int] = {}
    for run_id, check in read:
        if run_id is not None:
            newest[check.name] = max(run_id, newest.get(check.name, run_id))
    return tuple(check for run_id, check in read if run_id is None or run_id == newest[check.name])


def pull(repo: Path, number: int) -> Pull | Failed:
    """Pull request `number` with the checks on its head."""
    reply = _graphql(repo, PULL_QUERY, number=number)
    if isinstance(reply, Failed):
        return reply
    found = reply["data"]["repository"]["pullRequest"]
    if found is None:
        return Failed(reason=f"#{number} names no pull request of this repository")
    commits = found["commits"]["nodes"]
    checks = _checks(commits[0]["commit"]["statusCheckRollup"] if commits else None)
    if isinstance(checks, Failed):
        return checks
    entry, removals, merge = found["mergeQueueEntry"], found["timelineItems"]["nodes"], found["mergeCommit"]
    group = entry["headCommit"] if entry else None
    return Pull(
        node_id=found["id"],
        url=found["url"],
        state=found["state"],
        draft=found["isDraft"],
        base=found["baseRefName"],
        branch=found["headRefName"],
        head=found["headRefOid"],
        body=found["body"] or "",
        merged_as=merge["oid"] if merge else None,
        queued=entry is not None,
        group_head=group["oid"] if group else None,
        removed=removals[-1]["reason"] if removals else None,
        checks=checks,
    )


def commit_checks(repo: Path, oid: str) -> tuple[Check, ...] | Failed:
    """The checks on commit `oid`, a merge group's among them."""
    reply = _graphql(repo, COMMIT_QUERY, oid=oid)
    if isinstance(reply, Failed):
        return reply
    commit = reply["data"]["repository"]["object"]
    return _checks(commit["statusCheckRollup"] if commit else None)


def required_checks(repo: Path, branch: str) -> frozenset[str] | Failed:
    """The check names the rules of `branch` require, read from GitHub, never copied here."""
    reply = _gh(repo, f"repos/{{owner}}/{{repo}}/rules/branches/{branch}")
    if isinstance(reply, Failed):
        return reply
    return frozenset(
        check["context"]
        for rule in reply
        if rule["type"] == "required_status_checks"
        for check in rule["parameters"]["required_status_checks"]
    )


def enqueue(repo: Path, node_id: str, head: str) -> Failed | None:
    """Put the pull request in the merge queue at exactly `head`; GitHub refuses it when the head moved."""
    reply = _graphql(repo, ENQUEUE_MUTATION, id=node_id, oid=head)
    return reply if isinstance(reply, Failed) else None


def group_commit(repo: Path, base: str, number: int) -> str | Failed | None:
    """The commit of the last merge group GitHub built for pull request `number`, from the newest of the repository's
    last GROUP_RUNS merge-group workflow runs on a queue branch of that pull request, which outlive the branch; None if
    none ran. GitHub names the branch `gh-readonly-queue/<base>/pr-<number>-<sha>` by the commit the group was built
    on, never by the pull request's head, so only its prefix is known here."""
    prefix = f"gh-readonly-queue/{base}/pr-{number}-"
    fields = ["-f", "event=merge_group", "-f", f"per_page={GROUP_RUNS}"]
    reply = _gh(repo, "repos/{owner}/{repo}/actions/runs", "-X", "GET", *fields)
    if isinstance(reply, Failed):
        return reply
    named = (ran["head_sha"] for ran in reply["workflow_runs"] if ran["head_branch"].startswith(prefix))
    return next(named, None)


def set_body(repo: Path, node_id: str, body: str) -> Failed | None:
    """Replace the pull request's body."""
    reply = _graphql(repo, BODY_MUTATION, id=node_id, body=body)
    return reply if isinstance(reply, Failed) else None
