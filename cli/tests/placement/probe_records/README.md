# Probe ring records

The records real probe rings wrote on loopback, one file per role, which the launcher's tests read as a box's
`probe.jsonl`. PROBE-1's clean and path-refused cases hold each record they write to every line kind and field
`clean/` and `path-refused/` hold for its role, so a change to a line's fields records all three cases again in the
same change.

- `clean/`: PROBE-1's clean ring, from `cargo nextest run --manifest-path node/transport/Cargo.toml --profile network
  -p pluralis-ring-probe --all-features --locked -E 'test(a_clean_ring)'`, then
  `node/transport/target/tmp/probe/clean/<role>/probe.jsonl` copied to `clean/<role>.jsonl`.
- `body-killed/`: three probes started and given their go files as PROBE-1's tests do, with one body, the body killed
  (SIGKILL) 5 s after the go files: `ring-probe --adapter quic --role <role> --bind 127.0.0.1:0 --seconds 10
  --round-ms 53 --decode 603+196608 --prefill 618+262144 --plan 350+0 --records <folder>/<role>` for head, body and
  tail, each go file `<predecessor's ready address>\n<successor's>\n`. The head and the tail exit 1.
- `path-refused/`: PROBE-1's path-refused ring, whose body's go file names the head at 127.0.0.2, from `cargo nextest
  run --manifest-path node/transport/Cargo.toml --profile network -p pluralis-ring-probe --all-features --locked -E
  'test(a_link_from_outside)'`, then `node/transport/target/tmp/probe/path-refused/<role>/probe.jsonl` copied to
  `path-refused/<role>.jsonl`. All three probes exit 1.

Before committing, replace any address outside 127.0.0.0/8 and `[::]` with a documentation one (`2001:db8::1`,
`192.0.2.1`), since this repository will be public.
