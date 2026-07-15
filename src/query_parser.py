"""
query_parser.py
----------------
Structured data deserves structured filtering, not just fuzzy semantic
search. This module pulls hard constraints (discovery year, telescope,
planet size, discovery method, star type) out of a natural-language
question so the retriever can filter *before* ranking -- e.g. for
"exoplanets discovered by Kepler in 2014 roughly the size of Earth",
we want an exact filter on year=2014 and facility~Kepler, not just
"whichever documents mention those words most."
"""

import re

FACILITY_ALIASES = {
    "kepler": "kepler",
    "tess": "transiting exoplanet survey satellite (tess)",
    "transiting exoplanet survey satellite": "transiting exoplanet survey satellite (tess)",
    "k2": "k2",
    "trappist": "trappist",
    "hatnet": "hatnet",
    "superwasp": "superwasp",
    "corot": "corot",
    "hubble": "hubble space telescope",
    "keck": "w. m. keck observatory",
    "very large telescope": "very large telescope",
    "vlt": "very large telescope",
    "la silla": "la silla observatory",
}

METHOD_ALIASES = {
    "transit": "transit",
    "radial velocity": "radial velocity",
    "doppler": "radial velocity",
    "wobble": "radial velocity",
    "imaging": "imaging",
    "direct imaging": "imaging",
    "microlensing": "microlensing",
    "lensing": "microlensing",
    "pulsar": "pulsar timing",
    "pulsar timing": "pulsar timing",
}

SPECTRAL_WORDS = {
    "o-type": "O", "o type": "O",
    "b-type": "B", "b type": "B",
    "a-type": "A", "a type": "A",
    "f-type": "F", "f type": "F",
    "g-type": "G", "g type": "G", "sun-like": "G", "solar-type": "G",
    "k-type": "K", "k type": "K",
    "m-type": "M", "m type": "M", "red dwarf": "M",
}

SIZE_WORDS = {
    "earth-size": (0.8, 1.25), "earth-sized": (0.8, 1.25), "earth sized": (0.8, 1.25),
    "size of earth": (0.8, 1.25), "roughly the size of earth": (0.8, 1.25),
    "super-earth": (1.25, 2.0), "super earth": (1.25, 2.0),
    "mini-neptune": (2.0, 6.0), "sub-neptune": (2.0, 6.0),
    "neptune-size": (3.0, 5.0), "neptune-sized": (3.0, 5.0),
    "jupiter-size": (9.0, 15.0), "jupiter-sized": (9.0, 15.0), "gas giant": (8.0, 25.0),
}


def parse_query(text):
    """Returns a dict of extracted filters: year, year_range, facility,
    method, spectral_class, radius_range. Any key not detected is left out.
    """
    q = text.lower()
    filters = {}

    # Year: exact year, or "between X and Y" / "since X" / "before X"
    year_range = re.search(r"between\s+(\d{4})\s+and\s+(\d{4})", q)
    if year_range:
        filters["year_range"] = (int(year_range.group(1)), int(year_range.group(2)))
    else:
        since = re.search(r"(since|after)\s+(\d{4})", q)
        before = re.search(r"before\s+(\d{4})", q)
        exact = re.search(r"\bin\s+(\d{4})\b", q) or re.search(r"\b(19|20)\d{2}\b", q)
        if since:
            filters["year_range"] = (int(since.group(2)), 9999)
        elif before:
            filters["year_range"] = (0, int(before.group(1)))
        elif exact:
            year = int(exact.group(1)) if exact.re.pattern.startswith(r"\bin") else int(exact.group(0))
            filters["year"] = year

    # Discovery facility / telescope
    for alias, canonical in FACILITY_ALIASES.items():
        if alias in q:
            filters["facility"] = canonical
            break

    # Discovery method
    for alias, canonical in METHOD_ALIASES.items():
        if alias in q:
            filters["method"] = canonical
            break

    # Spectral / star type
    for alias, letter in SPECTRAL_WORDS.items():
        if alias in q:
            filters["spectral_class"] = letter
            break

    # Size, in Earth radii -- explicit numeric range or descriptive phrase
    numeric_range = re.search(
        r"radius\s+(?:between\s+)?([\d.]+)\s*(?:and|-|to)\s*([\d.]+)", q)
    if numeric_range:
        filters["radius_range"] = (float(numeric_range.group(1)), float(numeric_range.group(2)))
    else:
        for phrase, rng in SIZE_WORDS.items():
            if phrase in q:
                filters["radius_range"] = rng
                break

    return filters
