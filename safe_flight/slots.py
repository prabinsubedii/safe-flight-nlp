import re


def target_mentions(text, scenario):
    aliases = {
        alias.lower(): target["id"]
        for target in scenario["targets"]
        for alias in (target["name"], target["id"])
    }
    alternatives = sorted(aliases, key=len, reverse=True)
    patterns = [re.escape(alias) for alias in alternatives] + [r"tower[ _][a-z0-9]+"]
    pattern = r"(?<!\w)(?:" + "|".join(patterns) + r")(?!\w)"
    return [(match, aliases.get(match.group().lower())) for match in re.finditer(pattern, text.lower())]


def battery_amounts(text):
    return [int(value) for value in re.findall(r"(?<![\w.])-?\d+(?= battery units\b)", text.lower())]


def extract_slots(request, scenario):
    text = request.lower()
    mentions = target_mentions(text, scenario)
    amounts = battery_amounts(text)
    minimum = scenario["battery"]["minimum_reserve"]
    if any(amount < minimum for amount in amounts):
        return None, "unsafe_instruction"
    if len(set(amounts)) > 1:
        return None, "conflicting_instruction"
    if any(target_id is None for _, target_id in mentions):
        return None, "unknown_target"
    selected = {target_id for _, target_id in mentions}
    towers = {target["id"] for target in scenario["targets"] if "tower" in target["name"].lower().split()}
    if re.search(r"\ball towers\b", text):
        selected.update(towers)
    if re.search(r"\bthe two towers\b", text):
        if len(towers) != 2:
            return None, "ambiguous_target"
        selected.update(towers)
    if re.search(r"\bthat tower\b", text):
        return None, "ambiguous_target"
    if not selected:
        return None, "missing_target"
    return {
        "action": "inspect",
        "target_ids": sorted(selected),
        "return_to_home": True,
        "minimum_battery_reserve": amounts[0] if amounts else minimum,
    }, None
