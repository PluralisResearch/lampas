"""The stage is the layer range this process runs, with the queue and the fence in front of it, and on the tail the
step after the layers.

One concept per module: `stage.py` (`Stage`, a frame's rows through the stage model, row by row and position by
position), `run_queue.py` (`RunQueue`, decode before prefill, bounded by the transport's credit windows), `fence.py`
(`Fence`, which drops work from a stale epoch, fencing token or session before it changes anything), `verifier.py`
(`Verifier`, a round's drafts against the target's rows, each draw at its address, and the next block's drafts),
`tail.py` (`Tail`, the tail's step: verify, write the kept taps into the drafter's window, draft) and `teacher_rows.py`
(`TeacherRows`, a test ring's record of each teacher-forced row).
"""
