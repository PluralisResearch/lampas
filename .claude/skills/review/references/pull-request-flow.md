# One complete pull request, branch to landing

Every git action below is subject to the standing rule: commit or push only when the maintainer has authorised it; on
the default branch, branch first. Checks decide merges (the maintainer, 2026-11-13); a model review runs only for a
diff in the review class (SKILL.md, "The review class and the finding classes").

1. **Branch as authorised.** `git switch -c <type>/<short-description>` from the default branch; record the base
   (`git rev-parse origin/main`) in the plan's phase. Work on a mechanism touching security or a box's lifecycle starts
   with a one-page design, which gets one review before code.
2. **State the scope**: one pull request per piece of work, one behaviour as a reviewer would name it. A pure move or
   rename the work needs goes first, in its own structure pull request, so a behaviour change and a structure change
   never share one; a structure change ships with its characterisation goldens unchanged and says so. A stack exists
   only when a later pull request depends on an earlier one landing, never to split for size. Landing isn't
   activation: a feature whose evidence of use is still outstanding can land switched off, with its activation a
   separate change.
3. **Name the requirements**: the decisions and the plan phase the change implements, quoted by name in the body; the
   weekly batch's spec run reads the merged change against them.
4. **Attach fresh proof** (the finish gate): the proving commands and their output from this checkout, in the body:
   `tools/check unit`, `tools/check contracts`, `tools/check lint`, `tools/check rust`, and for a hot-path change the
   bench result. A change the gpu lane covers carries the lane's run on a rented box, with KERNEL-1, MARGIN-1, REPEAT
   and DRAFTS-1 for a kernel.
5. **List the paths of the review class.** From any folder of the checkout, this reads the bar from the merge base's
   commit and from the head's, and stops at the first step that fails:

   ```bash
   if top=$(git rev-parse --show-toplevel) && dir=$(mktemp -d) &&
     head=$(git -C "$top" rev-parse HEAD) && base=$(git -C "$top" merge-base origin/main "$head") &&
     git -C "$top" show "${base}:tools/review-bar.toml" > "$dir/base.toml" &&
     git -C "$top" show "${head}:tools/review-bar.toml" > "$dir/head.toml" &&
     git -C "$top" diff --name-only --no-renames -z "$base" "$head" > "$dir/changed" &&
     python3 "$top/.claude/skills/review/scripts/review_bar.py" "$dir/base.toml" "$dir/head.toml" \
       < "$dir/changed" > "$dir/class"
   then cat "$dir/class"; [ -s "$dir/class" ] || echo "no path of the review class"
   else echo "the listing failed, so a review is owed"
   fi
   ```

   It prints each path of the class with its group, or "no path of the review class". A review is owed when it prints
   a path, or when the listing failed (a bar that won't read, a missing commit, a `python3` without `tomllib`). Put the
   list, or "no path of the review class", in the pull request's body. A diff that adds code of the class outside the
   bar adds its path to a group in the same pull request, and so owes the review.
6. **Run the review, when one is owed**: one run each of the standards and spec axes, read-only:
   the runner's `--axis standards --base origin/main --out <folder>` and
   `--axis spec --base origin/main --plan <path> --out <folder>`, each by an independent reviewer in a fresh context
   (SKILL.md, the runner). Each run writes a validated JSON result; an incomplete result (a finding without its class
   among the reasons) is reported as incomplete and the axis is rerun.
7. **Answer every finding** in the pull request, one line each: fixed at commit `<sha>`; disputed, with the evidence and
   the decision; or put on the batch list. A MUST whose class is neither `none` nor `security` and whose trigger is
   `normal` or `interrupt` blocks the merge, and is fixed before it or disputed to the maintainer, who also settles a
   contested class. Every other finding, a `security` MUST for the single-party release, a MUST with an edge trigger
   and a blocking-class finding under 80 confidence with what would establish it among them, goes on the pull
   request's batch list.
8. **One fix-only run**: the runner's `--axis <axis> --since <head> --out <folder>`, where `<head>` is the
   head the review of that axis recorded; it covers every commit after it, and after a merge of main it reads from
   that head merged with main, so main's code stays out (SKILL.md). A second `--base` run takes `--restart
   "<reason>"`. When it still finds a blocker, the coordinator fixes it with a test that fails on the old code first,
   logs the call and runs one more fix-only run over the fix (SKILL.md, "The fix-only run from the reviewed head").
9. **Land on green.** The landing script lands the pull request once every check is green and no blocker remains: it
   enqueues it on the merge queue with `expectedHeadOid` set to the head it checked, waits for the merge, proves the
   squash holds the head and removes the worktree and branch. On any red check, an agent debugs that check under the
   debugging skill, starting from its output alone. No agent issues an approve or request-changes line;
   adjudication is the maintainer's.
10. **Batch.** The pull request's batch list goes to the next weekly batch review (SKILL.md, "The batch review"), whose
    findings each get an owner and a deadline.
11. **A contract change** is one pull request with the schema change, its fixtures, the generated code and the node
    side, versioned so the old form still decodes; the server side follows in its own repository.
