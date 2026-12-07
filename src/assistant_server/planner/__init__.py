"""The planner: one request in, a validated plan out.

contract: the turn input, the stable context, turn notes, errors and the standing rules.
actions: the action catalog (JSON schemas) and the plan validator.
claude_cli: the Claude backend through the headless `claude` CLI on the user's own login.
sessions: which saved CLI session each of its processes forks from, and when each is deleted.
"""
