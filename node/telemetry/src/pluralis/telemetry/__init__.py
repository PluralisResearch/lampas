"""The one event sink for the node's Python processes (phase 3).

Components never call a logger. They receive a bound logger from the sink and emit typed events from the closed
`subsystem.object.verb` catalog, rendered as the events envelope: schema_version, UTC ts, event_name, level, outcome,
subsystem, phase, evidence_kind and offset, then the correlation ids in scope. The sink module is the only module that
imports logging or structlog (ruff TID251). Later the daemon in `node/nodelet/` ships the local record to the server
from a bounded outbox; until then the record stays on the node.
"""
