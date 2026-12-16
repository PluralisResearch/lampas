# Contributing

From time to time we open [issues](https://github.com/PluralisResearch/lampas/issues) we'd be happy for you to take
on. To send a change:

1. Set up as [`docs/development.md`](docs/development.md) describes. The commit hook needs gitleaks 8.30.1 and
   actionlint 1.7.12 on `PATH`.
2. Sign off every commit with `git commit -s`, under the
   [Developer Certificate of Origin](https://developercertificate.org).
3. Keep a pull request to one change, with a [Conventional Commits](https://www.conventionalcommits.org) title such as
   `fix(transport): ...`. We squash-merge, so the title becomes the commit on `main`.
4. CI runs the test lanes on the pull request, and they must pass before it merges.

The commit hook and CI refuse any credit to an AI model, such as a `Co-Authored-By` trailer or a "Generated with" line.
