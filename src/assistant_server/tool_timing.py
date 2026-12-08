"""Correlated request-facing tool timings; excludes arguments and credentials."""

import time


class ToolTiming:
    def __init__(self, progress):
        self.progress = progress
        self.active = {}
        self.records = []

    def begin(self, identity, name):
        if identity in self.active:
            return
        self.active[identity] = (time.perf_counter(), name)
        self.progress("planner.tool", tool_id=identity, tool_name=name, state="active")

    def end(self, identity, failed=False, cancelled=False):
        value = self.active.pop(identity, None)
        if value is None:
            return
        started, name = value
        row = {
            "tool_id": identity,
            "tool_name": name,
            "state": "cancelled" if cancelled else "error" if failed else "complete",
            "duration_ms": round((time.perf_counter() - started) * 1000, 3),
        }
        self.records.append(row)
        self.progress("planner.tool", **row)
