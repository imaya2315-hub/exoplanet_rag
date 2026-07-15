"""
build_corpus.py
----------------
Converts each structured planet record into a natural-language sentence,
the way the assignment describes:

    "Kepler-186f is an exoplanet discovered in 2014. It orbits an M-type
     star and has a radius 1.17 times that of Earth."

This is the bridge between structured tabular data and a text-based
retrieval system -- each sentence becomes one "document" in the corpus.
"""

SPECTRAL_DESC = {
    "O": "an extremely hot, massive O-type star",
    "B": "a hot, blue-white B-type star",
    "A": "a hot, white A-type star",
    "F": "a yellow-white F-type star",
    "G": "a G-type star like the Sun",
    "K": "a cooler, orange K-type star",
    "M": "a cool, red M-type dwarf star",
}


def _safe_float(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def spectral_class(st_spectype):
    if not st_spectype:
        return None
    letter = st_spectype.strip()[0].upper()
    return letter if letter in SPECTRAL_DESC else None


def row_to_sentence(row):
    """Build one descriptive sentence (well, a short paragraph) per planet."""
    name = row.get("pl_name", "").strip()
    host = row.get("hostname", "").strip()
    year = row.get("disc_year", "").strip()
    method = row.get("discoverymethod", "").strip()
    facility = row.get("disc_facility", "").strip()
    radius = _safe_float(row.get("pl_rade"))
    mass = _safe_float(row.get("pl_bmasse"))
    period = _safe_float(row.get("pl_orbper"))
    spect = spectral_class(row.get("st_spectype"))
    dist = _safe_float(row.get("sy_dist"))

    parts = []

    sentence = f"{name} is an exoplanet"
    if year:
        sentence += f" discovered in {year}"
    if method:
        sentence += f" using the {method} method"
    if facility:
        sentence += f" by the {facility} facility"
    sentence += "."
    parts.append(sentence)

    if spect:
        star_bit = f"It orbits {host}, {SPECTRAL_DESC[spect]}" if host else f"It orbits {SPECTRAL_DESC[spect]}"
    elif host:
        star_bit = f"It orbits the star {host}"
    else:
        star_bit = None
    if star_bit:
        if period:
            star_bit += f", completing one orbit every {period:g} days"
        star_bit += "."
        parts.append(star_bit)

    size_bits = []
    if radius:
        size_bits.append(f"a radius {radius:g} times that of Earth")
    if mass:
        size_bits.append(f"a mass of about {mass:g} Earth masses")
    if size_bits:
        parts.append("It has " + " and ".join(size_bits) + ".")

    if dist:
        parts.append(f"The system lies roughly {dist:g} parsecs from Earth.")

    return " ".join(parts)


def build_corpus(rows):
    """Returns (documents, metadata) -- parallel lists. `documents[i]` is the
    sentence for planet i; `metadata[i]` is the original row plus derived
    numeric/categorical fields used for structured filtering later.
    """
    documents, metadata = [], []
    for row in rows:
        doc = row_to_sentence(row)
        meta = dict(row)
        meta["_disc_year_num"] = _safe_float(row.get("disc_year"))
        meta["_pl_rade_num"] = _safe_float(row.get("pl_rade"))
        meta["_pl_bmasse_num"] = _safe_float(row.get("pl_bmasse"))
        meta["_st_spectype_class"] = spectral_class(row.get("st_spectype"))
        meta["_discoverymethod_lower"] = (row.get("discoverymethod") or "").lower()
        meta["_disc_facility_lower"] = (row.get("disc_facility") or "").lower()
        documents.append(doc)
        metadata.append(meta)
    return documents, metadata


if __name__ == "__main__":
    import sys, os
    sys.path.insert(0, os.path.dirname(__file__))
    from fetch_data import load_dataset

    rows = load_dataset()
    docs, meta = build_corpus(rows)
    for d in docs[:5]:
        print(d)
        print()
