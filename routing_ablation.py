"""Evaluate the frozen HASTIKA Task A routing ablation by test ID."""
import argparse
from collections import Counter
import csv
import io
import json
from pathlib import Path
import zipfile

LABELS = ("Non-Hate", "Hate")
AUDIT_NAME = "SOL_TEST_PRE_CORRECTED_AUDIT.csv"


def csv_rows(path, member=None):
    if member and zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            names = [name for name in archive.namelist() if Path(name).name == member]
            if len(names) != 1:
                raise ValueError(f"Expected one {member} inside {path}, found {len(names)}")
            content = archive.read(names[0]).decode("utf-8-sig")
        return list(csv.DictReader(io.StringIO(content)))
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def by_id(rows, columns, source):
    required = {"id", *columns}
    if not rows or not required <= rows[0].keys():
        raise ValueError(f"{source}: expected CSV columns {sorted(required)}")
    result = {}
    for row in rows:
        key = row["id"]
        if not key or key != key.strip() or key in result:
            raise ValueError(f"{source}: invalid or duplicate ID {key!r}")
        if any(row[column] is None for column in columns):
            raise ValueError(f"{source}: incomplete row for ID {key}")
        result[key] = row
    return result


def binary_label(value):
    lookup = {"non-hate": "Non-Hate", "hate": "Hate", "0": "Non-Hate", "1": "Hate"}
    try:
        return lookup[value.strip().casefold()]
    except KeyError as error:
        raise ValueError(f"Unrecognized Task A label {value!r}") from error


def route_flag(value):
    lookup = {"true": True, "false": False, "1": True, "0": False}
    try:
        return lookup[value.strip().casefold()]
    except KeyError as error:
        raise ValueError(f"Unrecognized pre_route flag {value!r}") from error


def score(gold, predictions):
    if not gold:
        return None
    counts = Counter(zip(gold, predictions))
    confusion = [[counts[a, b] for b in LABELS] for a in LABELS]
    per_label = {}
    for label in LABELS:
        tp = counts[label, label]
        denom = gold.count(label) + predictions.count(label)
        per_label[label] = 2 * tp / denom if denom else 0.0
    correct = sum(counts[label, label] for label in LABELS)
    return {
        "n": len(gold),
        "correct": correct,
        "accuracy": correct / len(gold),
        "macro_f1": sum(per_label.values()) / len(LABELS),
        "class_f1": per_label,
        "confusion_matrix": confusion,
    }


def evaluate(gold_path, audit_path, final_path=None, check_historical_run=True):
    gold = by_id(csv_rows(gold_path), ("Label",), "gold labels")
    audit = by_id(
        csv_rows(audit_path, AUDIT_NAME),
        ("champion_label", "pre_route", "final_label"),
        "corrected routing audit",
    )
    if gold.keys() != audit.keys():
        raise ValueError("Gold and audit IDs differ. Use the released test gold and corrected audit.")
    ids = sorted(gold)
    truth = [binary_label(gold[key]["Label"]) for key in ids]
    base = [binary_label(audit[key]["champion_label"]) for key in ids]
    final = [binary_label(audit[key]["final_label"]) for key in ids]
    routed = [route_flag(audit[key]["pre_route"]) for key in ids]
    if final_path:
        frozen = by_id(csv_rows(final_path), ("label",), "published final predictions")
        if frozen.keys() != gold.keys() or [
            binary_label(frozen[key]["label"]) for key in ids
        ] != final:
            raise ValueError("Audit final labels differ from the separately saved final predictions.")
    if any(a != b and not route for a, b, route in zip(base, final, routed)):
        raise ValueError("Audit changes a label outside the pre-call route.")

    fixed = sum(a != y and b == y for y, a, b in zip(truth, base, final))
    broken = sum(a == y and b != y for y, a, b in zip(truth, base, final))
    changed = sum(a != b for a, b in zip(base, final))
    base_score = score(truth, base)
    final_score = score(truth, final)
    if not base_score or not final_score:
        raise ValueError("The evaluation files are empty.")
    if check_historical_run:
        actual = (len(truth), sum(routed), changed, final_score["correct"])
        if actual != (806, 105, 36, 673) or round(final_score["macro_f1"], 6) != 0.834945:
            raise ValueError(
                f"Run fingerprint {actual} does not match the corrected historical run "
                "(806 rows, 105 routed, 36 changed, 673 correct, Macro-F1 0.834945)."
            )

    by_subset = {}
    for name, is_routed in (("routed", True), ("unrouted", False)):
        subset = [i for i, flag in enumerate(routed) if flag == is_routed]
        subset_gold = [truth[i] for i in subset]
        by_subset[name] = {
            "ensemble_only": score(subset_gold, [base[i] for i in subset]),
            "ensemble_plus_sol": score(subset_gold, [final[i] for i in subset]),
        }
    return {
        "class_order": LABELS,
        "ensemble_only": base_score,
        "ensemble_plus_sol": final_score,
        "macro_f1_delta": final_score["macro_f1"] - base_score["macro_f1"],
        "accuracy_delta": final_score["accuracy"] - base_score["accuracy"],
        "routed_count": sum(routed),
        "changed_count": changed,
        "fixed": fixed,
        "broken": broken,
        **by_subset,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gold", required=True, type=Path)
    parser.add_argument("--audit", required=True, type=Path, help="Corrected audit CSV or backup ZIP")
    parser.add_argument("--final", type=Path, help="Separate final predictions CSV for verification")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        result = evaluate(args.gold, args.audit, args.final)
    except (ValueError, OSError, zipfile.BadZipFile) as error:
        parser.exit(1, f"{error}\n")
    report = json.dumps(result, indent=2)
    if args.output:
        args.output.write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
