from collections.abc import Callable


def make_reward(spec: dict) -> Callable[[str], float]:
    """Compile explicit JSON criteria into a deterministic score in [-1, 1]."""
    fields = {"exact_match", "required_phrases", "forbidden_phrases", "min_chars", "max_chars"}
    if not isinstance(spec, dict) or not spec or spec.keys() - fields:
        raise ValueError("reward must contain recognized criteria")

    checks: list[Callable[[str], bool]] = []
    if "exact_match" in spec:
        reference = spec["exact_match"]
        if not isinstance(reference, str):
            raise ValueError("exact_match must be a string")
        checks.append(lambda answer: answer == reference)

    for field in ("required_phrases", "forbidden_phrases"):
        if field not in spec:
            continue
        phrases = spec[field]
        if not isinstance(phrases, list) or not phrases or any(
            not isinstance(phrase, str) or not phrase for phrase in phrases
        ):
            raise ValueError(f"{field} must be a nonempty list of nonempty strings")
        present = field == "required_phrases"
        for phrase in dict.fromkeys(phrases):
            checks.append(lambda answer, phrase=phrase, present=present: (phrase in answer) == present)

    minimum = spec.get("min_chars", 0)
    maximum = spec.get("max_chars")
    for field in ("min_chars", "max_chars"):
        if field in spec and (type(spec[field]) is not int or spec[field] < 0):
            raise ValueError(f"{field} must be a nonnegative integer")
    if maximum is not None and maximum < minimum:
        raise ValueError("max_chars must be greater than or equal to min_chars")
    if "min_chars" in spec:
        checks.append(lambda answer: len(answer) >= minimum)
    if maximum is not None:
        checks.append(lambda answer: len(answer) <= maximum)

    def reward(answer: str) -> float:
        if not isinstance(answer, str):
            raise TypeError("reward expects a string")
        return 2.0 * sum(check(answer) for check in checks) / len(checks) - 1.0

    return reward
