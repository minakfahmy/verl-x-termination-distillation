def closure_metrics(rows):
    total = len(rows)
    unforced_passes = sum(
        closed_naturally and passed_tests
        for closed_naturally, passed_tests in rows
    )
    passes = sum(passed_tests for _, passed_tests in rows)
    premature_closes = sum(
        closed_naturally and not passed_tests
        for closed_naturally, passed_tests in rows
    )

    return {
        "Unforced pass@1": unforced_passes / total,
        "Forced pass@1": passes / total,
        "Closure gap": (passes - unforced_passes) / total,
        "Premature closure rate": premature_closes / total,
    }


# Each pair is (closed naturally, generated code passed the tests).
example = [
    (True, True),
    (False, True),
    (True, False),
    (False, False),
]

for name, value in closure_metrics(example).items():
    print(f"{name}: {value:.0%}")
