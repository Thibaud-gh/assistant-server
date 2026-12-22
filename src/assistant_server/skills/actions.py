"""The skills' own actions (skill.*, picture.*) and the builder's rules, put in the planner's
catalog when this package is imported. They are offered to a request saved skills take part
in (Setup.custom), and carried out by the store (store.SkillStore.apply)."""

from pathlib import Path

from .. import wording
from ..features import Feature, register
from ..planner.actions import load_actions
from .files import parse_data
from .pages import check_html, html_limit
from .routing import slug

ACTIONS_FILE = Path(__file__).with_name("actions.json")
SKILL_FILE = Path(__file__).with_name("SKILL.md")


def instructions():
    """The skill builder's rules, as the planner reads them (package data, through the
    integration's wording)."""
    return wording.apply(SKILL_FILE.read_text().split("---", 2)[-1].strip())


def validate_payload(action, arguments):
    if arguments.get("html") is not None:
        check_html(arguments["html"], html_limit(action))
    if arguments.get("data") is not None:
        parse_data(arguments["data"])
    if arguments.get("name") is not None:
        slug(arguments["name"])


class Skills(Feature):
    name = "custom"
    actions = load_actions(ACTIONS_FILE)
    typed = True
    refusal = "Custom skill action without any custom skill"
    section = ("Custom skills skill", 50)

    def instructions(self):
        return instructions()

    def check_arguments(self, action, arguments):
        validate_payload(action, arguments)


register([Skills()])
