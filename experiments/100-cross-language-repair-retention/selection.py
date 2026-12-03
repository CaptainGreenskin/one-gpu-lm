"""Deterministic exposures and retention sampling for the preregistered ten updates."""
from collections import Counter
from hashlib import sha256


LANGUAGES = ("python", "javascript", "cpp")


def ranked(value):
    return sha256(value.encode("utf-8")).digest()


def select(population, action_order):
    if len(action_order) != len(set(action_order)) or len(action_order) != 10:
        raise ValueError("Require ten distinct prior repository actions")
    sequence = ["q099-02", "q099-07", "q099-08"]
    if any(population.get(k, {}).get("role") != "repair" for k in sequence):
        raise ValueError("Require all three independently checked sequence repairs")
    per_language = {}
    for language in ("javascript", "cpp"):
        rows = [k for k,r in population.items() if r["corpus"] == "093" and
                r["role"] == "repair" and r["language"] == language]
        rows.sort(key=lambda k:ranked(f"100/{language}/{population[k]['slot']}"))
        if rows:
            per_language[language] = rows
    if not per_language:
        raise ValueError("No independently witnessed cross-language repair is available")
    counts = Counter()
    cross = []
    for _ in range(7):
        language = min(per_language,key=lambda lang:(counts[lang],LANGUAGES.index(lang)))
        rows = per_language[language]
        cross.append(rows[counts[language] % len(rows)])
        counts[language] += 1

    eligible = {lang:sorted((k for k,r in population.items() if r["language"] == lang and r["role"] == "retain"),
                            key=lambda k:(not population[k]["recovered"],ranked(k))) for lang in LANGUAGES}
    anchors = []
    taken = Counter()
    for lang, target in zip(LANGUAGES,(2,4,4)):
        n = min(target,len(eligible[lang]))
        anchors.extend(eligible[lang][:n])
        taken[lang] = n
    while len(anchors) < 10:
        room = [lang for lang in LANGUAGES if taken[lang] < len(eligible[lang])]
        if not room:
            raise ValueError("Ten distinct passing parent answers are required")
        lang = min(room,key=lambda s:(taken[s],LANGUAGES.index(s)))
        anchors.append(eligible[lang][taken[lang]])
        taken[lang] += 1

    schedule = []
    for repair, keep, action in zip(sequence+cross,anchors,action_order,strict=True):
        for mode,key in (("whole",repair),("edit",repair),("retain",keep),("action",action)):
            schedule.append({"epoch":1,"labels":mode,"source":key})
    return schedule
