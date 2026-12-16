---
name: reproduce
description: Use when someone asks to reproduce or rerun Lampas's published DeepSeek V4 Flash, V4 Pro or MiMo-V2.6-Pro-RL results on their own vast.ai account.
---

# Reproduce our published results

`lampas reproduce` rents a ring, runs the published benchmark, compares the results with ours and shuts the machines
down. Follow the same steps we take: check the setup, read vast's supply to judge whether a ring is likely and get the
user's yes to the cost. Follow the run, explain each wait, report the result beside ours and check that nothing's left
renting.

## Rules

- Never print, echo, log or paste the vast key or put it on a command line. Check only the settings file's mode and the
  count of `VAST_API_KEY` lines.
- Get the user's yes to the dry run's figures before anything rents. `lampas reproduce` without `--dry-run` rents at
  once and asks nothing.
- Leave machine shutdown and destruction to `lampas reproduce` and `lampas down`. Never stop, destroy or change a vast
  instance or Google Cloud machine yourself, or touch one this run didn't create, even if it looks idle or forgotten.
- Don't place a ring by hand, edit the records or work around a refusal. Tell the user what the command said.
- Compression of the activations between stages is off in every result we published, and `reproduce` can't turn it on.
- `lampas reproduce` needs network access to reach vast, even for a dry run, and uses SSH to reach the rented machines.
  A real run takes about an hour to several hours, so it has to outlive your turn. If your sandbox blocks network
  access or background jobs, ask the user to run the commands in their own terminal and follow the run's `lines.log`.

## 1. Check the setup

Run `lampas --version` and if it fails, install Lampas with the `uv tool install` line in the README's quick start.

Run `test -n "$VAST_API_KEY"` to check for an exported key. If it's unset or empty, check the file without showing its
contents:

- On macOS, run `stat -f %Lp ~/.config/lampas/.env`. On Linux, run `stat -c %a ~/.config/lampas/.env`. Expect `600`.
  If others can read the file, the fix is `chmod 600 ~/.config/lampas/.env`.
- Run `grep -cE '^(export )?VAST_API_KEY=.' ~/.config/lampas/.env`. Expect `1`.

The dry run checks the rest. Its first lines name the `owner`, the `vast` account and its credit, then the `vast` CLI.
`LAMPAS_OWNER` sets the owner in each machine's label and defaults to the user name. Pass any refusal to the user,
including the `fix` line when one command fixes it.

## 2. Read vast's supply before renting

Run `lampas reproduce --dry-run` for Flash, `lampas reproduce deepseek-v4-pro --dry-run` for Pro or
`lampas reproduce mimo-v2.6-pro-rl --dry-run` for MiMo. They rent nothing and cost nothing, so repeat them freely.

`record` names the published record checked by its SHA-256. `bench` gives the parts and expected spend against the
balance. For Flash it reads `a 20-prompt check, then 419 prompts; about 19 USD of your ... USD vast balance`.
`plan` gives the model, stages and cards, ending `nothing is rented by --dry-run`. Pro and MiMo add a line such as
`harder to set up: vast lists 11 RTX PRO 6000 cards close together less often than deepseek-v4-flash's 3`.

- `refused: vast's RTX PRO 6000 hosts seat at most N stages within <bar>, and <model> needs S stages; try later`
  means no area seats a ring within the limits now.
- Up to five `area` lines read `<area>: N offers on M hosts, modelled lap X ms, Y USD/h, seats the ring on vast alone`.
  The one ending `, chosen` seats the planned ring. A `plan` line starting `only N machines fit here` means the pool
  is thin and the run ends if too many machines fail their checks.
- The plan models the lap, the network time around the ring. The search measures round trips between every pair and
  can still find no ring. One of our Flash searches rented 10 candidates in 5 countries. Its best mean hop round trip
  was 15.37 ms, over the 15 ms limit. It shut every machine down and spent 13.16 USD with nothing measured.
- Flash usually seats its 3 stages. Pro rarely seats its 11, and MiMo its 8.
- In our samples, vast listed a median of 12 usable European hosts between 03:00 and 08:00 UTC against 6 between
  15:00 and 17:00 UTC. Every sample that could seat Pro fell between about 23:40 and 07:50 UTC. For Pro and MiMo,
  waiting for that window can save the cost of a search now. Offer to repeat the dry run every 30 to 60 minutes if the
  user agrees.
- `--candidates N` sets the pool size, at least as many machines as stages. The default is 2 x stages + 1, so 7 for
  Flash, 17 for MiMo and 23 for Pro. A larger pool improves the chance of finding a ring and costs more.

## 3. Ask before anything rents

Give the user the vast balance and the `price` and `warning` lines with the figures from their dry run. The warning
gives the expected spend and the most the machines can bill if the user's computer stops before the search ends.

There's no spend cap. A balance under the at-most figure is refused before anything rents. The dry run prints no time
estimate. Our Flash run took 72 minutes and cost 20.78 USD. Pro took about 16 hours and cost about 545 USD, and MiMo
about 10 hours and 153 USD.

The `next` line gives the command. Explain that it reads vast's listing again and rents at once, so the figures can
move a little. Ask for a plain yes to the cost.

## 4. Run it and follow it

After the user's yes, start Flash with `nohup lampas reproduce > reproduce.out 2>&1 &` so it outlives your turn. Add
`deepseek-v4-pro` or `mimo-v2.6-pro-rl` after `reproduce` for Pro or MiMo, or let the user run the command in their own
terminal.

Follow `lines.log` in the newest run folder under `~/.local/share/lampas/runs/`. It holds every line. `search` gives
the candidate count, expected search time and cost, and says every machine shuts down if the search finds no ring.
`time` estimates the whole run. The first `stop` line gives the run's name:

```
Ctrl-C ends the run and shuts down every machine; from another terminal, lampas down <run>
each machine also shuts itself down at <time> if the run is still going then
```

Each step gives an estimate from our runs. Tell the user when the run moves from finding the ring to setting it up,
measuring and shutting down. Include the spend so far from `spend`.

| Step | What you're waiting for |
| --- | --- |
| `rent`, `check` | Renting the candidates and waiting for each to start, then checking each one's GPU and network. `rent` gives their locations. |
| `rtt`, `speed` | Timing round trips between every pair, then measuring each connection's speed. |
| `choose` | Choosing the ring with the shortest round trips that meets the limits. The line reads `round trips: mean X ms, under the 15 ms limit; the slowest, Y ms, under the 25 ms limit`. |
| `trace`, `survey`, `ring` | Tracing each hop both ways to show it crosses the public internet between two networks, measuring each ring connection's speed, then timing messages around the ring. |
| `release`, `install`, `weights` | Shutting down unused machines, installing the engine, then downloading each machine's slice of the model and loading it onto its GPU. |
| `measure` | Running the 20-prompt check, then the 419-prompt benchmark. Pro adds the same 419 prompts at temperature 0. Each dataset's figures fill in as prompts finish. |
| `down` | Copying each machine's records home, then shutting it down. |

To stop, use `lampas down <run>` or Ctrl-C in the run's terminal. Both copy the records home before shutdown. Closing
the terminal leaves the run going. The run keeps the laptop awake, and if the laptop stops anyway, each machine shuts
itself down at the time its `stop` line gives.

## 5. When it ends

`result` gives the record's path. The `compare` rows put each dataset's rate beside the rate our record expects on
this ring. The judge prints a line per class, then `verdict` gives `reproduced`, `not reproduced` or `inconclusive`.
The final `down` line confirms `every machine is shut down; the run's records are in <folder>`.

| Exit status | What it means |
| --- | --- |
| `0` | Every part was measured, the verdict was `reproduced` and every machine is shut down. |
| `1` | A check failed, a part ended short, the run stopped, the search found no ring or the verdict wasn't `reproduced`. Nothing's left running. Read `verdict` when present because a measured run can exit `1` too. |
| `2` | The command refused before anything rented. |
| `3` | A machine may be left. A `failed:` line that ends `end them with lampas down <run>` names the command to run. |

## 6. Report

Run the summary in [references/records.md](references/records.md). Report in this order:

1. Give each part's label, `validation` or `working check`. For a working check, give its reasons. Its rates aren't a
   result and the judge skips them.
2. Give the median tok/s per sequence across the 120 main prompts and its 95% interval. The rate counts committed
   tokens reaching one request's client per second after its first token.
3. Put each class's median rate, E[C] and share of drafts accepted beside ours. E[C] is the expected tokens committed
   per round. Acceptance is the share of drafted tokens the target model accepts. E[C] and acceptance should match
   ours closely because neither depends on the ring. Rates vary with the lap. The CLI's `compare` rows and verdict
   keep our stages' time and replace our lap with the user's. The judge checks each class of each benchmark part for
   E[C] within 10% of ours and median rate within 15% of ours projected onto the user's ring.
4. Give time to first token, how long the client waits for its first token, at 1k, 2k, 4k and 8k tokens. Give the
   median, p95 and slowest of the 59 prompts at each length.
5. Give the stages and their networks, then the mean and largest hop round trip at the choice and at each part's gate,
   the check just before the part starts. Compare the mean with 15 ms and the largest with 25 ms. Confirm that each hop
   connects two different networks and each cluster has one stage, so no two stages share a vast host or machine, a
   public /24 network or a cloud zone. Give each hop's rate in Mbit/s.

## 7. Make sure nothing is left renting

Exit `0` with the final `down` line confirms every machine is shut down. On exit `3`, or if a line says boxes may be
left, run the `lampas down <run>` it names. Repeat until it exits `0`.

Once no `reproduce` run is going, run `lampas down` with no name. It says `no run is live` and lists any machine with
the user's owner label that no run holds as
`<id> (<label>) is held by no run; destroy it through its provider if it's yours`. Tell the user about those machines
and let them decide in vast's console. Never run `lampas down` while a run is going unless the user wants it ended.

## 8. When it fails or can't seat a ring

- If the command refuses before renting, pass on the refusal and fix what it says.
- If no area seats the ring, wait and repeat the dry run.
- For Pro or MiMo, if vast still can't seat the ring, offer the user the option of adding Google Cloud G4 machines
  themselves, as our Pro ring did with 3 G4s beside 8 vast machines. A G4 (`g4-standard-48`) holds one RTX PRO 6000.
  The user sets this up and runs it, and we haven't tested it for users. It needs a Google Cloud project with G4 spot
  quota, `gcloud` signed in, and three variables exported: `GCP_CONFIGURATION` (a `gcloud` configuration's name),
  `GCP_PROJECT` and `GCP_NETWORK` (a network made for these machines alone). Then
  `lampas reproduce deepseek-v4-pro -- --cloud gcp:<zone>=1` rents one spot G4 in that zone beside vast's machines.
  Add one `--cloud` per zone, since a zone holds at most one stage. Google can reclaim a spot G4 mid-run, which stops
  the run.
- If the search ends without a ring, read the `failed:` line for the reason, how the machines ended and what was spent.
  Every machine is shut down. Try later.
- `N of M routes weren't shown to cross the internet` means those machines' routers don't answer traces. The search
  needs other machines.
- If a part ended short or the run stopped, get the user's yes to the new figures and rerun the same command. A fresh
  ring resumes with only the prompts missing from the record and skips parts already measured.
- If an earlier run still holds a machine, the new run is refused. When the user wants the earlier run ended, run
  `lampas down <run>` first.
