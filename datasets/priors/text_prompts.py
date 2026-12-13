"""Text prompt templates for object and interaction labels.

Keeping prompt construction here makes the textual prior independent of the
model implementation and ensures that training and evaluation use identical
phrasing.
"""

OBJECT_PROMPT_TEMPLATE = "a video segment of {object_label}"
VERB_PROMPT_TEMPLATE = "a video segment of a person {verb_phrase} someone or something"


# Progressive phrases for the interaction vocabularies used by VidHOI and
# Action Genome. Spatial relations use "being" and ambiguous labels are
# expressed as interactions so that every entry fits the same video template.
VERB_PHRASES = {
    "lean on": "leaning on",
    "watch": "watching",
    "above": "being above",
    "next to": "being next to",
    "behind": "being behind",
    "away": "moving away from",
    "towards": "moving towards",
    "in front of": "being in front of",
    "hit": "hitting",
    "hold": "holding",
    "wave": "waving to",
    "pat": "patting",
    "carry": "carrying",
    "point to": "pointing to",
    "touch": "touching",
    "play(instrument)": "playing",
    "release": "releasing",
    "ride": "riding",
    "grab": "grabbing",
    "lift": "lifting",
    "use": "using",
    "press": "pressing",
    "inside": "being inside",
    "caress": "caressing",
    "pull": "pulling",
    "get on": "getting on",
    "cut": "cutting",
    "hug": "hugging",
    "bite": "biting",
    "open": "opening",
    "close": "closing",
    "throw": "throwing",
    "kick": "kicking",
    "drive": "driving",
    "get off": "getting off",
    "push": "pushing",
    "wave hand to": "waving a hand to",
    "feed": "feeding",
    "chase": "chasing",
    "kiss": "kissing",
    "speak to": "speaking to",
    "beneath": "being beneath",
    "smell": "smelling",
    "clean": "cleaning",
    "lick": "licking",
    "squeeze": "squeezing",
    "shake hand with": "shaking hands with",
    "knock": "knocking on",
    "hold hand of": "holding the hand of",
    "shout at": "shouting at",
    # Action Genome labels are already progressive in most cases.
    "looking at": "looking at",
    "not looking at": "not looking at",
    "unsure": "interacting ambiguously with",
    "on the side of": "being on the side of",
    "in": "being in",
    "carrying": "carrying",
    "covered by": "being covered by",
    "drinking from": "drinking from",
    "eating": "eating",
    "have it on the back": "carrying on the back",
    "holding": "holding",
    "leaning on": "leaning on",
    "lying on": "lying on",
    "not contacting": "not contacting",
    "other relationship": "interacting with",
    "sitting on": "sitting on",
    "standing on": "standing on",
    "touching": "touching",
    "twisting": "twisting",
    "wearing": "wearing",
    "wiping": "wiping",
    "writing on": "writing on",
}


_IRREGULAR_GERUNDS = {
    "be": "being",
    "die": "dying",
    "lie": "lying",
    "run": "running",
    "sit": "sitting",
    "tie": "tying",
}


def normalize_text_label(label: str) -> str:
    """Normalize separators and repeated whitespace in a class label."""
    normalized = str(label).strip().replace("_", " ")
    return " ".join(normalized.split())


def _fallback_progressive_phrase(label: str) -> str:
    """Convert the first word of an unseen verb phrase to a gerund."""
    words = label.split(maxsplit=1)
    verb = words[0]
    suffix = f" {words[1]}" if len(words) == 2 else ""
    if verb in _IRREGULAR_GERUNDS:
        gerund = _IRREGULAR_GERUNDS[verb]
    elif verb.endswith("ing"):
        gerund = verb
    elif verb.endswith("ie"):
        gerund = f"{verb[:-2]}ying"
    elif verb.endswith("e") and not verb.endswith(("ee", "ye", "oe")):
        gerund = f"{verb[:-1]}ing"
    else:
        gerund = f"{verb}ing"
    return f"{gerund}{suffix}"


def render_object_prompt(label: str) -> str:
    """Render one object label as a video-segment prompt."""
    return OBJECT_PROMPT_TEMPLATE.format(object_label=normalize_text_label(label))


def render_verb_prompt(label: str) -> str:
    """Render one interaction label as a progressive video-segment prompt."""
    normalized = normalize_text_label(label)
    phrase = VERB_PHRASES.get(normalized)
    if phrase is None:
        phrase = _fallback_progressive_phrase(normalized)
    return VERB_PROMPT_TEMPLATE.format(verb_phrase=phrase)


def render_object_prompts(labels):
    return [render_object_prompt(label) for label in labels]


def render_verb_prompts(labels):
    return [render_verb_prompt(label) for label in labels]
