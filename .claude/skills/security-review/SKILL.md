---
name: security-review
description: Load before writing or reviewing code that signs or verifies, holds keys or secrets, parses external input, or edits a CI workflow.
---

# security-review

Two facts frame every check. Enforcement at launch is deliberately light (no compute verification of every frame), so
the protocol's safety rests on identity, freshness and the contracts, not on catching cheats. And the protocol must be
safe with the server's source assumed known: a control that works only because some code is private is a finding, not a
mitigation. Privacy in inference isn't promised: participants in a ring can read what passes through their stage, the
coordinator sees prompts and outputs, and every surface says so, so confidentiality from a participant is never a
mitigation to claim.

Scope: the threat model per plane, the checks S1 to S10 with the evidence each demands, the abuse-path output. The
rubric for everything else is the review skill (its checks 13 and 24 take their evidence from here).

## The threat model, per plane

Ask the same questions of every change: which trust boundary it touches; which assets sit behind it; what a realistic
attacker can do there and, as explicitly, what they cannot; which abuse paths (exfiltration, escalation, integrity,
denial of service) the change opens or closes; which mitigation exists, with evidence, and which is recommended.

| plane | boundary and assets | attacker: capabilities, and non-capabilities |
|---|---|---|
| data (the ring) | peer links keyed by the node key; frames carry activations, the head stage sees token ids and the coordinator sees text; the coordinator enforces the server-signed policy in the epoch manifest and never authors it | a malicious or buggy participant controlling one machine: drop, delay, replay or forge frames, claim a stale epoch; a participant controlling the coordinator can read prompts and outputs. Participants cannot sign as the server, author policy, or authenticate as another enrolled identity |
| control (server to node) | the epoch manifest and execution profile, signed; leases renewed on a cadence, each renewal bound to ring, epoch, issuer incarnation and an increasing renewal id; heartbeats consuming a fresh nonce | a node replaying a signed renewal to extend validity, forging a heartbeat, presenting a stale incarnation; an outsider through the repository's CI; cannot sign as the server or author policy |
| client | requests through the coordinator's endpoint; committed tokens are client-held replay state | a client replaying or forging a delivery receipt, using a token past its expiry; cannot reach the ring except through the coordinator's admission |
| node (the machine) | the engine process, its files and its environment; the node key as a service-owned key file | another local user or process, a tampered binary, a rogue update; the owner reading their own logs, which must hold no secret |

## The checks

S1. **Signatures are verified against the received bytes.** Verification takes the bytes as they arrived; canonical
    serialisation (RFC 8785, no floats in signed documents) is for producing what you sign and hash, never for
    reconstructing what you verify. The algorithm is fixed by the contract and never read from the message. Digests and
    tags are compared in constant time. Evidence: the verify call and the bytes it takes, traced from the socket.
S2. **Freshness is durable.** A nonce is consumed in the same transaction as the effect it guards and survives a
    restart; an in-memory set of seen nonces is a finding. Validity is anchored to the receiver's own recorded time, so
    a delayed or replayed renewal consumes validity instead of creating more; renewal ids and epochs are monotone and
    persist across incarnations. Evidence: the two-restart replay test.
S3. **Keys are purpose-scoped and never leave their home.** One key, one purpose; the node key is minted at join and
    revocable, and appears in no log, fixture or error message. Test keys are generated per run, or are marked test
    vectors that verify nothing in production. Evidence: every place the key material is read, listed.
S4. **Secrets are never in code, fixtures or logs.** Secrets come from the environment at run time; gitleaks runs at
    commit and in CI; exception messages are treated as sensitive; the scrubber is a backstop, not the plan; the
    repository holds no credential and gets a full-history scan before it is made public. Evidence: the grep for
    secret-shaped values over the diff and its fixtures, under Checks run.
S5. **Every external input is parsed by the contracts package,** with size limits, before anything reads it; refusal
    over fabrication; no untyped mapping crosses a boundary. Sharp edges on every knob: what happens at 0, empty, None,
    a negative value and the range's maximum; the default is the safe value; a value that switches a safety mechanism
    off is refused at parse, never defaulted; no production boolean turns verification or signing off. Evidence: the
    parser at the entry point and the range table for each new value.
S6. **Reserved.** The desktop shell's checks apply in the repository that holds the shell.
S7. **Nothing private in this repository**: no private fixture, document or credential. What stays private is small:
    signing keys, the fleet's credentials, verification thresholds, the sampling and replay selection and canary
    material, anti-abuse and reputation coefficients, and operational configuration. Anything else that "must stay
    secret to be safe" is a design finding. Evidence: the diff's file list.
S8. **CI workflows are hardened.** `permissions: {}` at the top and the minimum grant per job; every `uses:` pinned to a
    full 40-character SHA with the version in a comment; no contributor-controlled value (`github.event.*`,
    `github.head_ref`, commit messages, branch names) inside `run:` or `github-script`, since the runner pastes it into
    the shell first (pass it through `env:`); no `pull_request_target` or `workflow_run` job that checks out and runs
    fork code; `persist-credentials: false` on checkout; secrets never echoed and no `set -x` near them; multiline data
    into `$GITHUB_ENV` or `$GITHUB_OUTPUT` only through a random-delimiter heredoc. A fork `pull_request` with a
    read-only token and no secrets is not the danger; the privileged triggers are. Evidence: the trigger, the
    permissions block and each `${{ }}` inside `run:`, quoted. Enforcer: actionlint and zizmor (offline) in the lint
    lane's `workflows` group, the commit hook and CI; review.
S9. **Supply chain.** Exact pins from one lock per language; cargo deny and cargo vet, deptry and pip-audit; no
    executable in git; releases attested; a new dependency comes with its decision. Evidence: the lock diff.
S10. **Privacy in telemetry.** No prompts, tokens or user text in any field; no node keys, bearer tokens, presigned
    URLs, nonces or escrowed material; digests as 12-hex prefixes. Evidence: the new fields against the scrubber test.

## Output

Per finding: the check, the plane, `path:line` (the line contains what is named), the abuse path in one sentence
(attacker, capability used, asset, effect), the existing mitigation with its evidence or "none found" with the locations
searched, the recommended mitigation tied to a component or boundary, likelihood and impact each low, medium or high
with a one-line reason, severity (MUST or NICE) and confidence 0 to 100 (under 80 to the low-confidence list). Then the
assumptions and non-capabilities the ranking rests on, and Checks run with each command. No verdict.

## Rationalisations, pre-refuted

| excuse | reality |
|---|---|
| "it's documented" | nobody reads the warning under deadline; make the safe path the only path |
| "nobody would set that" | configuration is code and wrong configuration ships; validate and refuse |
| "that code is private" | the protocol is safe with every source known, or it isn't safe |
| "the scrubber will catch it" | the scrubber is the backstop; the field should never exist |
| "the fixture key is fake anyway" | a fake key in a fixture teaches the pattern; generate per run |
| "it's a small workflow change" | two lines of YAML on a privileged trigger are remote code execution with secrets |

## References

Structure follows openai/skills `security-threat-model` (Apache-2.0) and github/awesome-copilot
`github-actions-hardening` (MIT); the sharp-edge questions follow the ideas of Trail of Bits `sharp-edges`
(CC-BY-SA-4.0; ideas only, the text is written here). The adaptation record is `../ADAPTATIONS.md`.
