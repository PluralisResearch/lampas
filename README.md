<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/banner-dark.svg">
  <img src="docs/figures/banner-light.svg" alt="lampas: 1T+ parameter models pipelined over the public internet" width="660">
</picture>

[![status: research preview](https://img.shields.io/badge/status-research_preview-96700F?style=flat-square)](#quick-start)
[![release: v0.1.0](https://img.shields.io/badge/release-v0.1.0-022548?style=flat-square)](https://github.com/PluralisResearch/lampas/releases/tag/v0.1.0)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-022548?style=flat-square)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-022548?style=flat-square)](cli/pyproject.toml)

</div>

# Lampas

Lampas serves 1T+ parameter models as a ring of rented GPUs over the public internet, each GPU running one stage, a
consecutive slice of the model's layers.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/round-dark.svg">
  <img alt="A ring of six stages, a schematic. Each GPU runs one stage, a slice of the model's layers. Activations for the current token and K drafted tokens cross the public internet from stage to stage. The last stage, the tail, holds the verifier and the drafter, outputs the committed tokens and sends only token IDs back to the first stage, the head." src="docs/figures/round-light.svg">
</picture>

To learn more about how we designed Lampas, read our blog post,
[Decentralized Serving of 1T+ Models on Consumer Hardware](https://pluralis.ai/blog/decentralized-serving-of-1t-models/).
To be connected with other GPU owners and run inference pools together, register on our
[compute pool page](https://pluralis.ai/pool-inference-compute/).

## Quick start

To get results like ours, start Claude Code or Codex in a clone of this repository and ask it to run the
[`reproduce` skill](.claude/skills/reproduce/SKILL.md).

For DeepSeek V4 Flash, you can also run `lampas reproduce` yourself.

- You'll need [uv](https://docs.astral.sh/uv/), git, OpenSSH, curl and a [vast.ai](https://vast.ai) account with credit.
- Export `VAST_API_KEY` or put `VAST_API_KEY=...` on a line in `~/.config/lampas/.env`,
  readable only by you (`chmod 600`).
- `--dry-run` checks your setup and estimates the cost without renting any machines.

```bash
uv tool install "git+https://github.com/PluralisResearch/lampas@v0.1.0#subdirectory=cli"
lampas reproduce --dry-run
lampas reproduce
```

`lampas reproduce` runs DeepSeek V4 Flash by default. It rents 7 RTX PRO 6000 machines, keeps 3 on different hosts and
networks, and shuts down the other 4. It prints your tokens per second per sequence beside ours and shuts down the ring.

Our Flash estimate is based on our run, which took 72 minutes and cost 20.78 USD. Yours can cost more.

For DeepSeek V4 Pro and MiMo-V2.6-Pro-RL, use the skill. Finding a MiMo or Pro ring can take a while, and you still
might not get one. Vast.ai rarely has 8 to 11 RTX PRO 6000 machines available at once, each on a different host and
network, with fast enough round trips between them. Our Pro ring added 3 Google Cloud G4s to 8 vast machines, and the
skill shows how to add them. It took about 16 hours and cost about 545 USD.

## Contributing

From time to time we open [issues](https://github.com/PluralisResearch/lampas/issues) we'd be happy for you to take on.
[`CONTRIBUTING.md`](CONTRIBUTING.md) explains how to send a pull request.

## Licence

[Apache License 2.0](LICENSE). [`NOTICE`](NOTICE) lists the code we've adopted.
Each model's weights keep their own licence.

## Citation

If you use Lampas in your research, please cite it:

```bibtex
@software{lampas2026,
  author  = {Miahi, Erfan and Siriwardhana, Shamane and
             Ranaweera, Sandushan and Ramasinghe, Sameera},
  title   = {{Lampas: 1T+ parameter models pipelined over the public internet}},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/PluralisResearch/lampas}
}
```
