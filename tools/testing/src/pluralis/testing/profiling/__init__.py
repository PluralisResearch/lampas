"""The gpu lane's profile runs Nsight Compute over each engine kernel at its served shapes and Nsight Systems over a
short served sequence, and turns each into a compact summary that says what bounds a kernel and how far it is from the
roofline.

`tools/check gpu --profile` runs it after the lane's tests (`python -m pluralis.testing.profiling`), and
`box run --profile` runs that on a rented box and copies the summary and the raw reports back. The modules: `nsight`,
the two tools as subprocesses and the outcomes of a run they refuse; `workload`, the GPU work each tool watches;
`kernels` and `timeline`, the parsers and derivations over the tools' CSV exports; `summary`, the merged record and its
Markdown table. Only `workload` imports torch, so the lane runner and the parsers' tests stay light.
"""
