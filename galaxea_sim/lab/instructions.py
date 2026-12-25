"""Turn an instruction such as "put the red can in the basket, then stack the blue cube on the red cube" into goals.

Goals say what success means, and the scripted planner carries them out in order. Anything that does not match the scene
is an error that lists what is there, never a guess.
"""
import re

VERBS = r"(?:pick up|pick|put|place|move|drop|set|pack|stack|repair)"
RELATIONS = r"(?:in slot|into slot|on slot|onto slot|in to|on top of|inside|into|onto|in|on|at|to)"
CLAUSE = re.compile(rf"^(?P<obj>.+?)\s+(?P<rel>{RELATIONS})\s+(?P<dest>.+)$")
SPLIT = re.compile(r"(?:\s*[.;,]\s*|\s+)(?:and\s+then|then|and)\s+|\s*[.;,]\s*")
LEAD = re.compile(rf"^(?:please\s+)?(?:first\s+)?(?:{VERBS}\s+)?")
EVERYTHING = {"everything", "all objects", "all of the objects", "all the objects", "all items"}


class InstructionError(ValueError):
    pass


def _clean(text):
    text = re.sub(r"[^a-z0-9' .,;]+", " ", text.lower().replace("’", "'"))
    text = re.sub(r"(?:,?\s+(?:and|then|and then))\s+(?:put|place|drop|set|move)\s+(?:it|them)\s+", " ", text)  # pick up X and place it in Y
    return re.sub(r"\s+", " ", text).strip(" .,;")


def _words(name):
    return [w for w in re.findall(r"[a-z0-9]+", name.lower().replace("'", "")) if w not in ("the", "a", "an")]


def _match(phrase, items, what):
    """The item a phrase names: its words must all be in the item's name. An exact name wins over a longer one."""
    want = _words(phrase)
    exact = [it for it in items if _words(it["name"]) == want]
    hits = exact or [it for it in items if want and set(want) <= set(_words(it["name"]))]
    if len(hits) == 1:
        return hits[0]
    names = ", ".join(it["name"] for it in (hits or items)) or "nothing"
    problem = f"'{phrase}' could be more than one thing" if hits else f"there is no {what} called '{phrase}'"
    raise InstructionError(f"{problem}. {'Choose one of' if hits else 'The scene has'}: {names}")


def parse(text, items):
    """Goals for an instruction: dicts of object, dest (item keys), slot (or None) and prompt (that step on its own)."""
    visible = [it for it in items if it["actor"].get_pose().p[2] > -1]
    objects = [it for it in visible if it["kind"] == "object"]
    trays = [it for it in visible if it["slots"]]
    goals, waiting, steps = [], [], []
    for clause in filter(None, (LEAD.sub("", c.strip()) for c in SPLIT.split(_clean(text)))):
        m = CLAUSE.match(clause)
        if not m:  # "the red cube" in "put the red cube and the blue cube in the basket"
            waiting.append(clause)
            continue
        steps += [(obj, m["rel"], m["dest"].strip()) for obj in (*waiting, m["obj"])]
        waiting = []
    if waiting:
        raise InstructionError(f"I can't tell where '{waiting[0]}' should go. Say it like 'put the red cube in the bowl' or 'stack the blue cube on the red cube'")
    for obj, rel, dest in steps:
        slot = re.fullmatch(r"(?:the )?(?:slot )?([a-z0-9]) ?(?:slot)?(?: (?:of|on|in) (?:the )?(.+))?", dest)
        if trays and slot and slot[1].upper() in {s for t in trays for s in t["slots"]}:
            tray = _match(slot[2], trays, "tray") if slot[2] else trays[0]
            if not slot[2] and len(trays) > 1:
                raise InstructionError("there is more than one tray. Say which, for example 'slot A of the tray'")
            target, slot = tray, slot[1].upper()
        else:
            slot = None
            target = _match(dest, [it for it in visible if it["kind"] != "prop"], "place")
            if target["slots"]:
                raise InstructionError(f"say which slot of the {target['name']}: {', '.join(target['slots'])}")
            if target["kind"] == "object" and "in" in rel.split()[0]:
                raise InstructionError(f"the {target['name']} is not a container. To stack, say 'on the {target['name']}'")
        phrase = re.sub(r"^the ", "", obj)
        if phrase in EVERYTHING:
            done = {g["object"] for g in goals}
            chosen = [it for it in objects if it is not target and it["key"] not in done]
            if slot or target["kind"] != "container":
                raise InstructionError("'everything' needs a container to go in")
            if not chosen:
                raise InstructionError("there are no objects to move")
        else:
            chosen = [_match(phrase, objects, "object")]
        for it in chosen:
            if it is target:
                raise InstructionError(f"the {it['name']} can't be put on itself")
            where = f"in slot {slot}" if slot else f"{'in' if target['kind'] == 'container' else 'on'} the {target['name']}"
            goals.append(dict(object=it["key"], dest=target["key"], slot=slot, prompt=f"pick up the {it['name']} and place it {where}"))
    if not goals:
        raise InstructionError("the instruction is empty")
    return goals
