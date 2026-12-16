"""Frames between stages and the links that carry them.

`codec.py` (`FrameCodec`) turns a plan, hidden rows and stamps into frame v1 and back, and refuses a frame the model
contradicts; `links.py` holds the ingress and egress threads on the two links. The frame format is a contract in
`pluralis.contracts`, and frame bytes move only through the transport (`pluralis.transport`).
"""
