from collect_multi import fetch_multilingual

# Devanagari query text written as escapes so the file stays plain ASCII
DEVA_Q = "\u0930\u093f\u0935\u094d\u092f\u0942 \u0939\u093f\u0902\u0926\u0940"
JOBS = [("Mahindra Thar", DEVA_Q, "deva"),
        ("Samsung Galaxy", "review hindi", ""),
        ("iPhone 17", "review hindi", "")]
for brand, suffix, tag in JOBS:
    try:
        fetch_multilingual(brand, suffix, tag=tag)
    except Exception as e:
        print("FAILED", brand, "->", e)
