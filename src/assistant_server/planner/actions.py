"""The action catalog: what a planner may propose, as JSON schemas, and the plan validator.

Actions come in sets (ActionSet): a device's own actions (declared as JSON, the format of
load_actions), the planner's own tools, the custom skills' actions, an integration's
screens. Each set says where it goes in the prompt and the schema (`order`), whether it is
offered only to requests of a given mode (`optional`), whether each of its actions gets its
own typed schema branch (`typed`) or shares the compact slot object, and an extra payload
check. The planner may only propose offered actions, and the host validates every action
of a plan against the whole catalog before anything is carried out.

A plan is {speech, actions (at most four), memory_updates, follow_up, voice}. Actions named
in Catalog.riders (an integration's reply card, say) ride along and do not count.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Callable

from .. import wording

SKILL_ACTIONS_FILE = Path(__file__).resolve().parents[1] / "skills/actions.json"


def load_actions(path):
    """{name: action} from a JSON action file: {"version", "name", "actions": [{"name",
    "description", "arguments_schema"}]}."""
    return {a["name"]: a for a in json.loads(Path(path).read_text())["actions"]}


@dataclass
class ActionSet:
    name: str
    actions: dict
    order: int = 50
    optional: bool = False
    typed: bool = False
    offered: bool = True
    check: Callable | None = None
    refusal: str | None = None


@dataclass
class Section:
    """A skill's instructions in the planner's prompt, with the actions it explains."""

    title: str
    text: Callable
    order: int = 50
    name: str | None = None
    optional: bool = False


@dataclass
class Catalog:
    sets: list = field(default_factory=list)
    sections: list = field(default_factory=list)
    # The plan's voice: "normal" and the styles the speech backend can deliver.
    voices: tuple = ("normal",)
    riders: set = field(default_factory=set)

    def register(self, action_set):
        """Add a set (a set of the same name is replaced)."""
        self.sets = sorted(
            [s for s in self.sets if s.name != action_set.name] + [action_set], key=lambda s: s.order
        )

    def unregister(self, name):
        """Remove the set of that name, if there is one."""
        self.sets = [s for s in self.sets if s.name != name]

    def register_section(self, section):
        self.sections = sorted(
            [s for s in self.sections if s.title != section.title] + [section], key=lambda s: s.order
        )

    def named(self, name):
        return next(s for s in self.sets if s.name == name)

    def _active(self, item, active):
        return not item.optional or (item.name in active)

    def offered(self, active=(), typed=None):
        """{name: action} offered to a request whose mode names `active` optional sets, in
        catalog order; `typed` True or False keeps only those sets."""
        return {
            name: action
            for s in self.sets
            if s.offered and self._active(s, active) and (typed is None or s.typed == typed)
            for name, action in s.actions.items()
        }

    def everything(self):
        """Every action a plan may hold, offered or not."""
        return {name: action for s in self.sets for name, action in s.actions.items()}

    def set_of(self, action):
        return next((s for s in self.sets if action in s.actions), None)

    def developer_instructions(self, active=()):
        """The skills' instructions and the descriptions of every action offered."""
        parts = ["%s:\n%s" % (s.title, s.text()) for s in self.sections if self._active(s, active)]
        return (
            "\n".join(parts)
            + "\nAllowed action descriptions: "
            + json.dumps({k: a["description"] for k, a in self.offered(active).items()})
        )

    def plan_schema(self, active=(), compact=True):
        return plan_schema(self.offered(active, typed=False), self.offered(active, typed=True), compact, self)

    def validate_action(self, action, arguments):
        from jsonschema import Draft7Validator

        found = self.set_of(action)
        if found is None:
            raise ValueError("Unsupported skill")
        if not isinstance(arguments, dict):
            raise ValueError("Arguments must be an object")
        schema = found.actions[action]["arguments_schema"]
        # Structured output uses null for omitted optional fields.
        arguments = {k: v for k, v in arguments.items() if v is not None or k in schema.get("required", [])}
        if "expected_revision" not in schema["properties"]:
            # Written out of habit on an action that has no revision to check (tolerate_mixed_slots).
            arguments.pop("expected_revision", None)
        Draft7Validator(schema).validate(arguments)
        if found.check is not None:
            found.check(action, arguments)
        return {"action": action, "arguments": arguments}

    def too_many_actions(self, actions):
        """More than four actions; riders do not count."""
        return sum(not (isinstance(a, dict) and a.get("action") in self.riders) for a in actions) > 4

    def validate_plan(self, plan):
        from ..memory.lists import validate_updates

        if (
            not isinstance(plan, dict)
            or not {"speech", "actions"} <= set(plan)
            or set(plan) - {"speech", "actions", "memory_updates", "follow_up", "voice"}
        ):
            raise ValueError("Invalid assistant plan")
        if not isinstance(plan["speech"], str) or len(plan["speech"]) > 1600:
            raise ValueError("Speech too long")
        if not isinstance(plan["actions"], list) or self.too_many_actions(plan["actions"]):
            raise ValueError("Too many actions")
        if "follow_up" in plan and type(plan["follow_up"]) is not bool:
            raise ValueError("Invalid follow-up flag")
        if plan.get("voice", "normal") not in self.voices:
            raise ValueError("Invalid voice")
        return {
            **({"follow_up": plan["follow_up"]} if "follow_up" in plan else {}),
            # Only a delivery other than the usual voice is kept.
            **({"voice": plan["voice"]} if plan.get("voice", "normal") != "normal" else {}),
            "speech": plan["speech"].strip(),
            "actions": [self.validate_action(x["action"], slots_inside(x)) for x in plan["actions"]],
            "memory_updates": validate_updates(plan.get("memory_updates", [])),
        }

    def refuse_inactive(self, actions, active=()):
        """ValueError when the plan holds an action of an optional set this request was not
        offered and whose set says so (`refusal`)."""
        for s in self.sets:
            if s.refusal and not self._active(s, active) and any(a["action"] in s.actions for a in actions):
                raise ValueError(s.refusal)


def slots_inside(item):
    """An action's arguments, with the slots written beside `arguments` put back inside it.

    In a long answer (a skill's whole draft) the planner now and then closes `arguments`
    early and writes a slot or two after it, beside "action". tolerate_mixed_slots lets
    that past the CLI's check; validate_action then checks them like any other slot."""
    arguments = item["arguments"]
    beside = {k: v for k, v in item.items() if k not in ("action", "arguments")}
    if not beside or not isinstance(arguments, dict):
        return arguments
    arguments = dict(arguments)
    for key, value in beside.items():
        if arguments.get(key) is None:
            arguments[key] = value
        elif value is not None and value != arguments[key]:
            raise ValueError("Slot written twice: " + key)
    return arguments


def strict_object(schema):
    """The same object schema with every key required and the optional ones nullable,
    as strict structured output needs."""
    schema = copy.deepcopy(schema)
    required = schema.get("required", [])
    for key, value in schema["properties"].items():
        if key not in required:
            schema["properties"][key] = {"anyOf": [value, {"type": "null"}]}
    schema["required"] = list(schema["properties"])
    return schema


def plan_schema(slots, typed=None, compact=True, catalog=None):
    """The JSON schema of a plan offering `slots` (actions sharing one compact slot object)
    and `typed` actions (each with its own branch). Not compact: one strict branch per action."""
    catalog = catalog or CATALOG
    typed = typed or {}
    if compact and typed:
        # Keep native actions compact, but give typed actions their own arguments. Shared
        # slots let an end operation accidentally carry non-null start fields, even under
        # constrained generation.
        schema = plan_schema(slots, None, True, catalog)
        native = schema["properties"]["actions"].get("items")
        choices = [native] if native else []
        for name, action in typed.items():
            choices.append(
                {
                    "type": "object",
                    "properties": {
                        "action": {"type": "string", "enum": [name]},
                        "arguments": copy.deepcopy(action["arguments_schema"]),
                    },
                    "required": ["action", "arguments"],
                    "additionalProperties": False,
                }
            )
        schema["properties"]["actions"] = {"type": "array", "items": {"anyOf": choices}}
        return schema
    actions = {**slots, **typed}
    if not actions:
        # No action is offered: an empty list (an enum may not be empty).
        return _plan(None, catalog)
    if compact:
        # A small fixed slot object avoids repeating every action schema in each prompt.
        # The catalog still validates each action.
        slot_schemas = {}
        for action in actions.values():
            for name, schema in action["arguments_schema"]["properties"].items():
                slot_schemas[name] = {"anyOf": [copy.deepcopy(schema), {"type": "null"}]}
        item = {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": list(actions)},
                "arguments": {
                    "type": "object",
                    "properties": slot_schemas,
                    "required": list(slot_schemas),
                    "additionalProperties": False,
                },
            },
            "required": ["action", "arguments"],
            "additionalProperties": False,
        }
        return _plan(item, catalog)
    choices = []
    for name, action in actions.items():
        choices.append(
            {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": [name]},
                    "arguments": strict_object(action["arguments_schema"]),
                },
                "required": ["action", "arguments"],
                "additionalProperties": False,
            }
        )
    return _plan({"anyOf": choices}, catalog)


def _plan(item, catalog):
    return {
        "type": "object",
        "properties": {
            "speech": {"type": "string"},
            "actions": {"type": "array", "items": item} if item else {"type": "array", "maxItems": 0},
            "memory_updates": memory_schema(catalog),
            "follow_up": {"type": "boolean"},
            "voice": {"type": "string", "enum": list(catalog.voices)},
        },
        "required": ["speech", "actions", "memory_updates", "follow_up", "voice"],
        "additionalProperties": False,
    }


def tolerate_mixed_slots(schema):
    """Let the check made on the planner's answer accept what validate_action accepts.

    The planner is asked for null in every slot that does not apply, and it often writes
    a typed action with other actions' slots beside its own (all null), or a native action
    with a null expected_revision. That fits no branch of the anyOf, so the CLI refused the
    answer and it was written again, costing seconds (a third of planned answers in one
    measurement). The slots of every action offered are accepted as null; validate_action
    drops those nulls, so nothing else changes. A native action written with only its own
    slots (calendar.show with view and date) is accepted too, the absent slots read as null:
    validate_action checks what each action itself requires. A slot written beside
    `arguments` instead of inside it is accepted as well: validate_plan puts it back
    (slots_inside). Not for strict output schemas, which have no patternProperties."""
    items = schema["properties"]["actions"].get("items")
    if items is None:
        return schema
    choices = items.get("anyOf")
    branches = choices or [items]
    slots = sorted({slot for branch in branches for slot in branch["properties"]["arguments"]["properties"]})
    if slots:
        for branch in branches:
            branch["patternProperties"] = {"^(%s)$" % "|".join(slots): {}}
    native = (choices[0] if choices else items)["properties"]["arguments"]
    native["required"] = []
    if not choices:
        return schema
    choices[0]["properties"]["arguments"]["properties"]["expected_revision"] = {"type": ["integer", "null"]}
    every = sorted({slot for choice in choices for slot in choice["properties"]["arguments"]["properties"]})
    for choice in choices:
        arguments = choice["properties"]["arguments"]
        spare = [slot for slot in every if slot not in arguments["properties"]]
        if spare:
            arguments["patternProperties"] = {"^(%s)$" % "|".join(spare): {"type": "null"}}
    return schema


def memory_schema(catalog=None):
    """The plan's memory_updates field. How to fill it in is written on the fields, not in
    the prompt; the words of the announcement stay the planner's ("Saving", "Updating",
    "Forgetting")."""
    voices = (catalog or CATALOG).voices
    return {
        "type": "array",
        "description": (
            "Entries to save, update or forget in the two lists of user_profile; empty when "
            "there is nothing to save. Whenever this is not empty, speech says so plainly and "
            'names what, for example "Saving that you don\'t have a car as a memory.", "Saving '
            'your preference for sarcastic answers.", "Updating your preference: helpful answers '
            'instead of sarcastic.", "Forgetting your address." Never save silently, and never '
            "say you saved something without an entry here. Dropping a manner or preference "
            '("stop being sarcastic") is such an update too: say that the preference is updated '
            "or forgotten, not only that you will stop."
        ),
        "items": {
            "type": "object",
            "properties": {
                "kind": {
                    "type": "string",
                    "enum": ["memory", "preference"],
                    "description": "memory: a fact about the household. preference: how you should behave.",
                },
                "key": {
                    "type": "string",
                    "description": (
                        "A short stable snake_case name. Reuse the key of the existing entry this "
                        "one replaces or contradicts, so that entry is updated."
                    ),
                },
                "value": {
                    "type": ["string", "null"],
                    "description": (
                        "One plain sentence of at most 200 characters, or null to forget the entry. "
                        'A preference is written as the behaviour itself ("Answer in a gloomy voice '
                        'and manner."), with the condition the user means, if any ("in the morning", '
                        '"when we talk about the garden", "when appropriate"). Never "when asked": '
                        "doing what is asked needs no preference."
                    ),
                },
                # The voice rule answers take (one at a time per owner). The host keeps it
                # with its preference, so the planner only speaks up when the manner changes.
                "quick_answer_voice": {
                    "anyOf": [{"type": "string", "enum": list(voices)}, {"type": "null"}],
                    "description": (
                        "Timers, the volume, the time and the weather are answered at once by fixed "
                        "rules that cannot read the preferences; all they can follow is one voice. "
                        "Give the matching voice when this preference sets the manner of all your "
                        'answers ("be sarcastic from now on", "I like a gloomy voice"); it replaces '
                        'the one before. Give "normal" when this update ends such a manner, so quick '
                        "answers go back to the usual voice. Otherwise null (a preference with a "
                        "condition the rules cannot check, one about something else, a memory): "
                        "whatever is active stays as it is. The host keeps the voice with its "
                        "preference and ends it when that preference is forgotten; "
                        "user_profile.quick_answer_voice shows the household's, and user_profile.personal "
                        "the speaker's own, which applies instead."
                    ),
                },
                # Whose entry it is. Besides one sentence of the standing rules (which
                # entries apply), this description is the planner's whole instruction about
                # people: a paragraph in the prompt cost it the thread of the conversation.
                "person": {
                    "type": ["string", "null"],
                    "description": (
                        "Whose entry this is: the name in speaker when a recognised speaker talks "
                        "about themselves, a name from user_profile.people when the request names "
                        "that person, otherwise null (the whole household)."
                    ),
                },
            },
            "required": ["kind", "key", "value", "quick_answer_voice", "person"],
            "additionalProperties": False,
        },
    }


def _custom_check(action, arguments):
    from ..skills.store import validate_payload

    validate_payload(action, arguments)


def _custom_instructions():
    from ..skills.store import instructions

    return instructions()


# The process's catalog. Custom skills (assistant_server.skills) are part of the package;
# an integration registers its devices' actions, its own tools and its screens.
CATALOG = Catalog()
CATALOG.register(
    ActionSet(
        "custom",
        load_actions(SKILL_ACTIONS_FILE),
        order=50,
        optional=True,
        typed=True,
        check=_custom_check,
        refusal="Custom skill action without any custom skill",
    )
)
CATALOG.register_section(
    Section("Custom skills skill", _custom_instructions, order=50, name="custom", optional=True)
)
