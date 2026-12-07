"""Rule-based lexical marker scan (a grounding tool for Agent 3).

These markers are INDICATIVE only: many words are shared between varieties.
Speech-to-text normalises spelling, so only spoken words/phrases are used.
"""
from __future__ import annotations

import re

# accent -> list of (regex, note)
LEXICON: dict[str, list[tuple[str, str]]] = {
    "British": [
        (r"\bmate\b", "informal address 'mate'"), (r"\binnit\b", "tag 'innit'"), (r"\blorry\b", "'lorry' for truck"),
        (r"\bbloke\b", "'bloke'"), (r"\bcheers\b", "'cheers' as thanks"), (r"\bqueue\b", "'queue' for line"),
        (r"\bbrilliant\b", "'brilliant' as general approval"), (r"\bproper\b", "intensifier 'proper'"),
        (r"\bquite right\b", "'quite right'"), (r"\bfortnight\b", "'fortnight'"),
    ],
    "American": [
        (r"\by'?all\b", "'y'all'"), (r"\bgotten\b", "'gotten'"), (r"\bawesome\b", "'awesome'"),
        (r"\bdude\b", "'dude'"), (r"\btruck\b", "'truck'"), (r"\bapartment\b", "'apartment'"),
        (r"\bsidewalk\b", "'sidewalk'"), (r"\bfall semester\b", "'fall' semester"), (r"\bI guess\b", "'I guess'"),
        (r"\bwanna\b", "'wanna'"),
    ],
    "Australian": [
        (r"\barvo\b", "'arvo' afternoon"), (r"\bheaps\b", "'heaps' meaning lots"), (r"\bno worries\b", "'no worries'"),
        (r"\bg'?day\b", "'g'day'"), (r"\bmate\b", "'mate'"), (r"\breckon\b", "'reckon'"),
        (r"\bservo\b", "'servo'"), (r"\bbrekkie\b", "'brekkie'"), (r"\bfair dinkum\b", "'fair dinkum'"),
    ],
    "Canadian": [
        (r"\beh\b", "tag 'eh'"), (r"\btoque\b", "'toque'"), (r"\bloonie\b", "'loonie'"), (r"\btoonie\b", "'toonie'"),
        (r"\bwashroom\b", "'washroom'"), (r"\bsorry about that\b", "habitual apology phrase"),
        (r"\bdouble double\b", "'double double'"), (r"\bpop\b", "'pop' for soda"),
    ],
    "Indian": [
        (r"\bdo the needful\b", "'do the needful'"), (r"\bkindly\b", "'kindly' requests"), (r"\bprepone\b", "'prepone'"),
        (r"\brevert back\b", "'revert back'"), (r"\bonly\b(?= (?:today|now|here|there|yesterday)\b)", "emphatic 'only' after time/place"),
        (r"\b(?:here|there|today) itself\b", "'itself' emphasis"), (r"\blakhs?\b", "'lakh'"), (r"\bcrores?\b", "'crore'"),
        (r"\byaar\b", "'yaar'"), (r"\bisn'?t it\b", "invariant tag 'isn't it'"), (r"\bout of station\b", "'out of station'"),
        (r"\bgood name\b", "'good name'"), (r"\bacha\b|\bachha\b", "'acha'"), (r"\bonly na\b", "'only na'"),
    ],
    "Irish": [
        (r"\bcraic\b", "'craic'"), (r"\bgrand\b", "'grand' as OK"), (r"\bfeck\b", "'feck'"), (r"\beejit\b", "'eejit'"),
        (r"\bsure look\b", "'sure look'"), (r"\bamn'?t\b", "'amn't'"), (r"\bafter (?:doing|having|being)\b", "'after + -ing' perfect"),
        (r"\byoke\b", "'yoke'"),
    ],
    "Scottish": [
        (r"\bwee\b", "'wee'"), (r"\baye\b", "'aye'"), (r"\bdinnae\b", "'dinnae'"), (r"\bcannae\b", "'cannae'"),
        (r"\bbairn\b", "'bairn'"), (r"\bkirk\b", "'kirk'"), (r"\bbonnie\b", "'bonnie'"), (r"\bginger\b(?= (?:beer|juice))", "'ginger' for soft drink"),
        (r"\bouttae\b|\bout of\b(?=.*\bwee\b)", "Scots phrasing"),
    ],
    "South African": [
        (r"\blekker\b", "'lekker'"), (r"\bbraai\b", "'braai'"), (r"\bjust now\b", "'just now' (soon)"), (r"\bnow now\b", "'now now'"),
        (r"\bja\b", "'ja'"), (r"\brobots?\b(?= (?:is|are|was|turn|light)\b)", "'robot' for traffic light"),
        (r"\bshame\b", "'shame' as sympathy"), (r"\bisit\b", "'isit'"), (r"\bboet\b", "'boet'"),
    ],
}


def scan_lexicon(text: str) -> list[dict]:
    """Return [{accent, term, count, note}] for every marker present in the transcript."""
    hits: list[dict] = []
    for accent, entries in LEXICON.items():
        for pattern, note in entries:
            matches = re.findall(pattern, text, flags=re.IGNORECASE)
            if matches:
                hits.append({"accent": accent, "term": note, "count": len(matches), "note": note})
    hits.sort(key=lambda h: (-h["count"], h["accent"]))
    return hits
