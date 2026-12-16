# Security

Lampas 0.1 is a single-party research preview, provided as is under the Apache License 2.0, without warranties or
conditions of any kind (sections 7 and 8 of the license). We don't offer security support and can't guarantee anything
about its security. We don't promise to answer reports, fix vulnerabilities or publish advisories. You use it at your
own discretion and risk, on machines and accounts you're responsible for.

Before you run it, know that:

- you rent every machine in the ring, and each machine's host can read its stage's inputs and outputs,
  since that's how a pipeline stage works;
- a rented machine runs on someone else's hardware, so its replies, records and archives are untrusted input to your
  laptop;
- the `lampas` command reads your vast.ai key from the environment or `~/.config/lampas/.env`, and rents and destroys
  machines on your vast.ai account.
