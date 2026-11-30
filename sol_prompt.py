"""Recovered HASTIKA Task A prompt and request parameters. This module has no network calls."""

TEST_DEMOS = (6314, 2611, 2860, 3301, 1750, 5820, 2908, 6181, 2767, 373, 5330, 5917, 518, 6233, 5427, 442)
CLASSES = {0: "Non-Hate", 1: "Hate"}

def build_prompt(indices, raw_train, y, raw_test, demos=TEST_DEMOS):

    lines = [
        "Classify Kannada-English code-mixed YouTube comments",
        "using the HASTIKA Task A binary annotation scheme.",
        "Allowed labels: Hate and Non-Hate.",
        "Use the labeled TRAINING examples to infer the",
        "annotation convention, including romanized Kannada,",
        "mixed English and informal spellings.",
        "Do not automatically classify every profane comment as Hate.",
        "Return exactly one label for each requested idx.",
        "",
        "LABELED TRAINING EXAMPLES:"
    ]

    for j in demos:
        lines.append(
            f"Comment: {raw_train[j]}\n"
            f"Gold label: {CLASSES[int(y[j])]}\n"
        )

    lines.append("\nUNLABELED COMMENTS TO CLASSIFY:")

    for j in indices:
        lines.append(
            f"idx={int(j)}: {raw_test[int(j)]}"
        )

    return "\n".join(lines)
