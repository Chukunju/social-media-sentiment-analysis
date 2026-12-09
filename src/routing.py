import re

DEVA = re.compile(r"[\u0900-\u097F]")
MARKERS = {"hai", "hain", "nahi", "nahin", "bhai", "kya", "bahut", "bahot", "bohot",
           "acha", "accha", "achha", "mast", "yaar", "lekin", "hota", "hoga", "wala",
           "wali", "mein", "mera", "meri", "aap", "kaise", "kyun", "kitna", "thoda",
           "sahi", "abhi", "bhi", "aur"}


def deva_share(t):
    letters = [c for c in t if c.isalpha()]
    return sum(bool(DEVA.match(c)) for c in letters) / len(letters) if letters else 0.0


def marker_hits(t):
    return sum(w in MARKERS for w in re.findall(r"[a-z]+", t.lower()))


def is_indic(t):
    return deva_share(t) >= 0.3 or marker_hits(t) >= 2
