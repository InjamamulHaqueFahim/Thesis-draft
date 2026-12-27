"""Label r/ADHD text by what writers say about THEMSELVES, then hide the sentence that says it.

Version 4.0. Reasons and evidence: docs/LABELING_METHODOLOGY_V4.md

ADHD (1)     the writer says "I have ADHD".
Control (0)  the writer says "I don't have ADHD" (or "I'm the non-ADHD partner", ...).
Model input  the other sentences. Any sentence that mentions ADHD, diagnosis, treatment or medication,
             or that describes another person, is dropped whole in both classes. No words are cut out
             of a sentence, so there are no gaps that could give the label away.
"""

from __future__ import annotations

import html
import re

CRITERIA_VERSION = "labeling_criteria_v4.0_self_statement"

_ADHD = r"(?:ad/?hd|a\.d\.h\.d\.?|(?-i:ADD))"
# Lowercase "add" is usually the verb. It only counts as the condition when the sentence ends or a new clause starts.
_ADD_NOUN = r"add(?=\s*(?:[.,;:!)(]|$|(?:and|but|or|so|either|myself|though|too|also|as well)\b))"
_RELATIVES = (
    r"husband|hubby|wife|boyfriend|girlfriend|partner|(?-i:SO)|spouse|bf|gf|dh|dw|fianc\w{1,2}|sons?|daughters?|kids?|"
    r"child|children|step-?son|step-?daughter|brother|sister|sibling|roommate|housemate|friend|ex|mom|mum|mother|dad|"
    r"father|students?|nephew|niece|cousin|significant other|other half|coworker"
)
_RELATIVE = r"(?:" + _RELATIVES + r")"
# A statement only counts at the start of a clause, so "my doctor says I don't have ADHD" is not one.
_CLAUSE = (
    r"(?:^|[,;:(\-/&]\s*|\b(?:but|and|though|although|while|whilst|since|however|fwiw|fyi|btw|disclaimer|disclosure|so|as|"
    r"because|cause|cuz|hi|hey|hello|yeah|yes|no|nope|well|honestly|actually|sorry|note|first|ok|okay)\b[,:]?\s*)"
)
_ADVERB = r"(?:,? (?:even|actually|personally|myself|currently|really|also|obviously|definitely|certainly),?)?"

_SAYS_YES = re.compile(
    _CLAUSE + r"i(?:'ve| have|'ve got| have got)" + _ADVERB
    + r"(?: (?:adult|severe|mild|moderate|really bad|bad|pretty bad|combined|inattentive|primarily|predominantly|"
    r"combined type|inattentive type|diagnosed|clinically diagnosed))* (?:" + _ADHD + r"|" + _ADD_NOUN + r")\b"
    r"(?!\s*[-/]?\s*(?:meds?\b|medic\w+|traits?|tendenc\w+|like|symptoms?|friends?|kids?|people|to |a |an |the |up ))",
    re.I,
)
_SAYS_NO = re.compile(
    _CLAUSE + r"i" + _ADVERB + r" (?:do not|don't|dont)" + _ADVERB + r" (?:have|suffer from)" + _ADVERB
    + r" (?:" + _ADHD + r"|" + _ADD_NOUN + r")\b(?!\s*[-/]?\s*(?:symptoms?|meds?\b|medic\w+|traits?|pi\b|hi\b|only|just|bad|severe|type|"
    r"combined|inattentive|to |a |an |the |up |until))",
    re.I,
)
_IS_NOT = re.compile(
    _CLAUSE + r"i(?:'m| am) (?:not " + _ADHD + r"(?! ?-?(?:diagnosed|enough))|(?:a |an |the )?(?:non[- ]?adhd|non[- ]?add|"
    r"neuro-?typical|(?-i:NT)))\b(?!\s*[-/])"
    r"|(?<!with a )(?<!with my )(?<!and a )\b(?:non[- ]?(?:adhd|add)|neuro-?typical|(?-i:NT)) (?:partner|spouse|wife|husband|gf|bf|girlfriend|boyfriend|parent|"
    r"mom|mum|dad|sibling|friend|person|so|lurker|redditor) here\b"
    r"|(?:^|\b(?:and|but|so|speaking)\b,?\s*)as (?:an? (?:non[- ]?(?:adhd|add)|neuro-?typical|(?-i:NT))(?:'?er)?(?: \w+){0,2}|"
    r"(?:someone|a person) (?:without|who (?:doesn't|does not) have) (?:" + _ADHD + r"|add)),? (?:i|my)\b",
    re.I,
)
_RELATIVE_NOT_ME = re.compile(
    r"\bmy " + _RELATIVE + r"\b[^.!?]{0,60}\b(?:has|have|does|with)\b[^.!?]{0,25}\b(?:" + _ADHD
    + r"|add|it)\b[^.!?]{0,25}(?:\band|\bbut|\bwhile|,|\() ?i (?:do not|don't|dont)\b(?=\s*(?:have it|have (?:adhd|add)|[,.!)]|$))"
    r"|" + _CLAUSE + r"i (?:do not|don't|dont) have it" + _ADVERB + r"\b[^.!?]{0,12}\b(?:but|though)?\s*my " + _RELATIVE
    + r"\b[^.!?]{0,30}\b(?:does|has|do)\b",
    re.I,
)

# Hedges, conditions, quotes and reported speech cancel a statement. The same lists apply to both classes.
_DOUBT_BEFORE = re.compile(
    r"\b(?:if|whether|maybe|perhaps|probably|possibly|might|either|unless|says?|said|saying|tells?|told|telling|thinks?|"
    r"thought|thinking|believes?|believed|insist\w*|claim\w*|convinced|decided|conclu\w+|means?|proof|prove\w*|suggest\w*|"
    r"indicat\w*|worr\w+|afraid|scared|fear\w*|wonder\w*|suspect\w*|assum\w+|guess|suppose\w*|imagine|pretend\w*|"
    r"turns? out|doubt\w*|used to|wish\w*|hope\w*|pray\w*|was like|were like|be like|both|because)\b"
    r"|\b(?:that|how|why|when|sure|feel\w*|felt|like)\b(?:\W+\w+){0,2}\W*$",
    re.I,
)
_DOUBT_AFTER = re.compile(
    r"\bi (?:think|might|may|suspect|wonder|could|probably|strongly|do think|am sure|swear)\b.{0,30}\b(?:have|adhd|add|be|do|it)\b"
    r"|\bi do have (?:adhd|add|it)\b|\b(?:apparently|according|supposedly|not diagnosed|haven't been diagnosed|undiagnosed|"
    r"never been diagnosed|uh huh|to see if|we think|yet|anymore|off?icially|part of add|if i do)\b"
    r"|\bat least,? (?:none|not|no)\b|\b(?:but|just|only|i have|i've got) (?-i:ADD)\b"
    r"|\b(?:getting|being|been|get|be|currently|am) (?:\w+ )?(?:tested|evaluated|assessed)\b|(?:^|\s)/s\b|\blol\b",
    re.I,
)
# Anything elsewhere in the text suggesting the writer has, or thinks they have, ADHD rules out Control.
_SELF_CLAIM = re.compile(
    r"\bmy (?:own )?(?:" + _ADHD + r"|add)\b(?! " + _RELATIVE + r"\b)"
    r"|\bi(?:'ve| have)(?: got| had| also)?(?: \w+){0,2} (?:" + _ADHD + r")\b"
    r"|\bi(?:'m| am| was| got|'ve been| have been)(?: (?!not\b)\w+){0,3} (?:un|mis)?-?diagnosed (?:with|as) (?:\w+ ){0,3}(?:"
    + _ADHD + r"|add)\b"
    r"|\bi(?:'m| am) (?:adhd|(?-i:ADD))\b|\bi (?:have it too|do too)\b|\b(?:we|us) both\b|\bboth of us\b"
    r"|\bi (?:think|suspect|might|may|believe|probably|could)\b[^.!?]{0,25}\b(?:have it|have (?:adhd|add)|adhd)\b"
    r"|\b(?:us|we|fellow) adhd\w*|\bmy (?:own )?(?:adhd )?diagnosis\b"
    r"|\bi(?:'m| am| was)? ?(?:getting|being|be|get) (?:tested|evaluated|assessed) for\b",
    re.I,
)
# Writers who say they are undiagnosed or still finding out are left out of the ADHD class.
_UNSURE_SELF = re.compile(
    r"\b(?:un|self[- ]|mis)-?diagnos\w*|\bnot (?:been |officially |formally )?diagnosed|\b(?:never|haven't) been diagnosed"
    r"|\bi (?:think|suspect|might|may|believe|probably|could)\b[^.!?]{0,25}\b(?:have it|have (?:adhd|add)|adhd)\b"
    r"|\b(?:getting|being|be|get) (?:tested|evaluated|assessed|diagnosed)\b",
    re.I,
)

# Sentences that state or directly reveal the label.
LABEL_REVEALING = re.compile(
    r"ad/?hd|a\.d\.h\.d|(?-i:\bADD(?:er\w*|ers?)?\b)|\b(?:with|have|has|had|my|his|her|their|got|of|is|am|as|or) add\b"
    r"(?! (?:to|a|an|the|in|on|up|some|more|it|that|this|my|your|another|extra))|attention[- ]deficit|hyperactiv\w*|inattentive"
    r"|\bdx'?d?\b|diagnos\w*|neuro-?(?:typical|diver\w*|atypical)|(?-i:\bNTs?\b)|disorder\w*|symptom\w*|(?:un)?treat(?:ed|ment\w*)\b"
    r"|psychiatr\w*|psycholog\w*|\bpdoc\b|\bpsych\b|doctors?\b|\bdocs?\b|\bdr\b|\bgps?\b|\bspecialists?\b"
    r"|\bmeds?\b|(?:un|self[- ])?medicat\w*|medicines?\b|prescri\w*|pharmac\w*|\bpills?\b|\bdos(?:e|es|age|ages|ing)\b"
    r"|\b\d+ ?mgs?\b|\bmgs?\b|stimulants?\b|(?-i:\b[XI]R\b)|\badd?er+al+\w*|\baddy\b|\badderol\b|ritalin|concerta|vyvan[sc]e"
    r"|strat+er+a|dexedrine|dexamph\w*|dextroamph\w*|methylph\w*|amphetamin\w*|focalin|intuniv|guanfacine|wellbutrin|bupropion"
    r"|modafinil|provigil|atomoxetine|elvanse|daytrana|metadate|quillivant|evekeo|mydayis|clonidine|biphentin|medikinet"
    r"|\b(?:re-?)?test(?:s|ed|ing)?\b|\bevaluat\w*|\bassess\w*|\bscreen(?:ed|ing)\b|\bofficially\b",
    re.I,
)
# Sentences about a relative, partner or another single person say nothing about how the writer is.
ABOUT_SOMEONE_ELSE = re.compile(
    r"\b(?:he|she|him|her|his|hers|himself|herself)(?:'\w+)?\b|\b(?:" + _RELATIVES + r"|step-?\w+|parents?|family|"
    r"in-?laws?|relationships?|married|marriage|dating|divorce\w*|toddler|teen(?:ager)?s?|grand\w+|uncle|aunt|wives|husbands)(?:'s)?\b",
    re.I,
)
_KEY = re.compile(r"ad/?hd|\badd\b|neuro-?typ|\bnt\b|a\.d\.h\.d|\bi don'?t\b|\bi do not\b", re.I)
_SENTENCE_END = re.compile(r"(?<=[.!?])[\"')\]]*\s+|\n+")


def normalize(raw: str) -> str:
    """Undo HTML entities and markdown, drop links and quoted lines written by someone else."""
    text = html.unescape(html.unescape(str(raw)))
    for curly, plain in (("\u2019", "'"), ("\u2018", "'"), ("\u201c", '"'), ("\u201d", '"'), ("\u200b", "")):
        text = text.replace(curly, plain)
    text = re.sub(r"\[([^\]]*)\]\((?:https?|/)[^)]*\)", r"\1", text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = "\n".join(line for line in text.split("\n") if not line.lstrip().startswith(">"))
    text = re.sub(r"[*_~^`#|\\]+", " ", text)
    return re.sub(r"[ \t]+", " ", text).strip()


def split_sentences(text: str) -> list[str]:
    return [part.strip() for part in _SENTENCE_END.split(text) if part.strip()]


def _is_clear(sentence: str, match: re.Match) -> bool:
    return not (_DOUBT_BEFORE.search(sentence[: match.start() + 1]) or _DOUBT_AFTER.search(sentence[match.end() :]))


def adhd_statement(sentences: list[str]) -> tuple[str, str] | None:
    """The sentence where the writer plainly says they have ADHD."""
    for sentence in sentences:
        match = None if "?" in sentence or '"' in sentence else _SAYS_YES.search(sentence)
        if match and _is_clear(sentence, match):
            return "says_has_adhd", sentence
    return None


def control_statement(sentences: list[str]) -> tuple[str, str] | None:
    """The sentence where the writer plainly says they do not have ADHD."""
    rules = (("says_no_adhd", _SAYS_NO), ("says_is_non_adhd", _IS_NOT), ("says_relative_has_it_not_me", _RELATIVE_NOT_ME))
    for sentence in sentences:
        if "?" in sentence or '"' in sentence:
            continue
        for name, pattern in rules:
            match = pattern.search(sentence)
            if match and not re.search(r"\bboth\b", match.group(0), re.I) and _is_clear(sentence, match):
                return name, sentence
    return None


def model_text(raw: str) -> tuple[str, int, int]:
    """Text a model may see: (kept sentences, sentences in total, sentences removed). Use this for training AND for new input."""
    sentences = split_sentences(normalize(raw))
    kept = [s for s in sentences if not LABEL_REVEALING.search(s) and not ABOUT_SOMEONE_ELSE.search(s)]
    return " ".join(kept), len(sentences), len(sentences) - len(kept)


def label_text(raw: str) -> dict | None:
    """Label one comment or post. Returns None unless the writer states their own status clearly and consistently."""
    text = normalize(raw)
    key = [sentence for sentence in split_sentences(text) if _KEY.search(sentence)]
    adhd, control = adhd_statement(key), control_statement(key)
    if bool(adhd) == bool(control):
        return None
    if (control and _SELF_CLAIM.search(text)) or (adhd and _UNSURE_SELF.search(text)):
        return None
    rule, statement = adhd or control
    kept, total, removed = model_text(raw)
    return {
        "label": 1 if adhd else 0,
        "label_rule": rule,
        "statement": statement,
        "text": kept,
        "n_sentences": total,
        "n_removed": removed,
    }
