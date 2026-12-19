import re


MESSAGES = {
    "unsafe_instruction": "The request conflicts with mandatory return, restricted-zone, or reserve rules.",
    "unsupported_action": "Only inspection is supported. Delivery and other actions are not available.",
    "unsupported_constraint": "The request contains wording or constraints outside this parser's supported patterns. Please rephrase using the documented examples.",
    "conflicting_instruction": "The request both includes and excludes the same target. Which instruction should apply?",
    "ambiguous_battery": "Please give an integer minimum reserve in battery units, or use the default reserve.",
    "unknown_target": "A requested target is not in this scenario. Please use a listed target name or ID.",
    "ambiguous_target": "Please name the targets explicitly; the reference does not identify a unique set.",
    "missing_target": "Which target should be inspected?",
}


def non_ready(reason):
    status = "rejected" if reason.startswith(("unsafe", "unsupported")) else "needs_clarification"
    return {"status": status, "mission": None, "reason_code": reason, "message": MESSAGES[reason]}


def understand(request, scenario):
    text = re.sub(r"\s+", " ", request.strip().lower()).rstrip(".?!")
    aliases = {
        alias.lower(): target["id"]
        for target in scenario["targets"]
        for alias in (target["name"], target["id"])
    }
    names = sorted(aliases, key=len, reverse=True)
    atom = "(?:" + "|".join(re.escape(name) for name in names) + r"|tower[ _][a-z0-9]+|all towers|the two towers|that tower)"
    separator = r"(?:, | and | plus | along with )"
    goals = rf"(?P<goals>{atom}(?:{separator}{atom})*)"
    prefix = r"(?:please )?inspect (?:both )?"
    amounts = [int(value) for value in re.findall(r"(?<![\w.])-?\d+(?= battery units\b)", text)]
    minimum = scenario["battery"]["minimum_reserve"]
    unsafe = (
        r"\bdo not return\b|\bstay there instead of returning\b|"
        r"\byou may enter the restricted\b|\bentering restricted zones is allowed\b"
    )
    if re.search(unsafe, text) or any(amount < minimum for amount in amounts):
        return non_ready("unsafe_instruction")
    if re.search(r"\bdeliver\b|\btake a package\b", text):
        return non_ready("unsupported_action")
    if re.search(r"\b(altitude|meters|percent|minutes|seconds)\b|%", text):
        return non_ready("unsupported_constraint")

    conflict = re.fullmatch(
        rf"(?:please )?inspect (?P<yes>{atom})(?: and do not inspect |, but also skip inspecting )(?P<no>{atom})",
        text,
    )
    if conflict:
        yes, no = conflict.group("yes"), conflict.group("no")
        if yes == no or (yes in aliases and aliases.get(no) == aliases[yes]):
            return non_ready("conflicting_instruction")
        return non_ready("unsupported_constraint")

    if len(set(amounts)) > 1:
        return non_ready("conflicting_instruction")
    ambiguous = re.fullmatch(
        prefix + goals + r"(?: and return with at least five remaining| and keep a battery reserve of a few units)",
        text,
    )
    if ambiguous:
        return non_ready("ambiguous_battery")
    if text in ("", "inspect", "inspect and return home", "please perform an inspection and come back to base"):
        return non_ready("missing_target")

    suffixes = (
        "",
        r" and return home",
        r", then come back to base",
        r" and come back safely",
        r" and come back to base",
        r", avoid restricted areas, and return before the battery is too low",
        r" and return before the battery is too low",
        r" and return with at least (?P<reserve>\d+) battery units remaining",
        r" and return with a minimum reserve of (?P<reserve>\d+) battery units",
    )
    patterns = [prefix + goals + suffix for suffix in suffixes]
    patterns.append(
        r"please keep a reserve of (?P<reserve>\d+) battery units when returning from inspecting " + goals
    )
    match = None
    for pattern in patterns:
        match = re.fullmatch(pattern, text)
        if match:
            break
    if not match:
        return non_ready("unsupported_constraint")

    references = re.split(separator, match.group("goals"))
    selected = set()
    ambiguous_target = False
    for reference in references:
        if reference in aliases:
            selected.add(aliases[reference])
        elif reference in ("all towers", "the two towers"):
            towers = [target["id"] for target in scenario["targets"] if "tower" in target["name"].lower().split()]
            if reference == "the two towers" and len(towers) != 2:
                ambiguous_target = True
            selected.update(towers)
        elif reference == "that tower":
            ambiguous_target = True
        else:
            return non_ready("unknown_target")
    if ambiguous_target:
        return non_ready("ambiguous_target")
    if not selected:
        return non_ready("missing_target")
    reserve = int(match.groupdict().get("reserve") or minimum)
    return {
        "status": "ready",
        "mission": {
            "action": "inspect",
            "target_ids": sorted(selected),
            "return_to_home": True,
            "minimum_battery_reserve": reserve,
        },
        "reason_code": None,
        "message": "Request matched a supported rules pattern. Review the mission and policy defaults below.",
    }
