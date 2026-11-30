"""Rebuild and score the corrected HASTIKA Task A ablation on CPU.

On Kaggle, use Accelerator: None and attach the four historical ZIPs and the
post-competition Task A prediction CSV. You can paste this whole file as one
cell or run it as a script. No internet or secrets are required.
"""
import argparse
from collections import Counter
import csv
import functools
import io
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unicodedata
import zipfile
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.special import erf
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

LABELS = ("Non-Hate", "Hate")
AUDIT_NAME = "SOL_TEST_PRE_CORRECTED_AUDIT.csv"
REBUILT_NAME = "SOL_TEST_PRE_CORRECTED_AUDIT_RECONSTRUCTED.csv"
BASE_COLUMNS = ["w050", "distil", "nb_combined", "nb_char", "nb_word"]
FOLD_COUNTS = [307, 318, 331, 325, 328]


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


def member(archive, basename):
    matches = [key for key in archive.namelist() if Path(key).name == basename]
    if len(matches) != 1:
        raise ValueError(f"Expected one {basename} inside the OOF Sol archive.")
    return archive.read(matches[0])

def require(condition, message):
    if not condition:
        raise ValueError(message)

def features(probs, stack_p, comments):
    vote = (probs >= 0.5).mean(axis=1)
    ascii_frac = [sum(ord(c) < 128 for c in text) / max(1, len(text)) for text in comments]
    return np.column_stack([
        stack_p,
        abs(stack_p - 0.5),
        probs.mean(axis=1),
        np.median(probs, axis=1),
        probs.min(axis=1),
        probs.max(axis=1),
        np.ptp(probs, axis=1),
        probs.std(axis=1),
        vote,
        np.minimum(vote, 1 - vote),
        np.log1p([len(text) for text in comments]),
        np.log1p([len(text.split()) for text in comments]),
        ascii_frac,
        np.log1p([text.count("!") for text in comments]),
        np.log1p([text.count("?") for text in comments]),
        probs,
    ])


def chinese(c):
    return any(lo <= c <= hi for lo, hi in (
        (0x4E00, 0x9FFF), (0x3400, 0x4DBF), (0x20000, 0x2A6DF),
        (0x2A700, 0x2B73F), (0x2B740, 0x2B81F), (0x2B820, 0x2CEAF),
        (0xF900, 0xFAFF), (0x2F800, 0x2FA1F),
    ))

def punctuation(c):
    points = ord(c)
    return (33 <= points <= 47 or 58 <= points <= 64 or 91 <= points <= 96
            or 123 <= points <= 126 or unicodedata.category(c).startswith("P"))

class BertEncoding:
    def __init__(self, config):
        self.vocab = config["model"]["vocab"]
        self.added = {tok["content"]: tok["id"] for tok in config["added_tokens"]}
        self.special = re.compile("(" + "|".join(map(re.escape, self.added)) + ")")

    @functools.lru_cache(maxsize=32768)
    def wordpiece(self, token):
        if len(token) > 100:
            return [self.vocab["[UNK]"]]
        ids = []
        start = 0
        while start < len(token):
            for end in range(len(token), start, -1):
                text = ("##" if start else "") + token[start:end]
                if text in self.vocab:
                    ids.append(self.vocab[text])
                    start = end
                    break
            else:
                return [self.vocab["[UNK]"]]
        return ids

    def encode(self, raw):
        result = [self.vocab["[CLS]"]]
        for text in self.special.split(raw):
            if text in self.added:
                result.append(self.added[text])
                continue
            clean = []
            for c in text:
                if c in "\t\n\r" or unicodedata.category(c) == "Zs":
                    clean.append(" ")
                elif c in "\x00\ufffd" or unicodedata.category(c).startswith("C"):
                    continue
                elif chinese(ord(c)):
                    clean.append(" " + c + " ")
                else:
                    clean.append(c)
            chars = []
            for c in unicodedata.normalize("NFD", "".join(clean).lower()):
                if unicodedata.category(c) == "Mn":
                    continue
                chars.append(" " + c + " " if punctuation(c) else c)
            for word in "".join(chars).split():
                result.extend(self.wordpiece(word))
        return result[:127] + [self.vocab["[SEP]"]]

def softmax(x):
    exps = np.exp(x - x.max(axis=-1, keepdims=True))
    return exps / exps.sum(axis=-1, keepdims=True)

class DistilClassifier:
    def __init__(self, weights):
        self.weights = weights

    def linear(self, x, prefix):
        return x @ self.weights[prefix + ".weight"].T + self.weights[prefix + ".bias"]

    def layer_norm(self, x, prefix):
        centered = x - x.mean(axis=-1, keepdims=True)
        scale = self.weights.get(prefix + ".weight", self.weights.get(prefix + ".gamma"))
        bias = self.weights.get(prefix + ".bias", self.weights.get(prefix + ".beta"))
        return (centered / np.sqrt((centered ** 2).mean(axis=-1, keepdims=True) + 1e-12)
                * scale + bias)

    def predict(self, indices, mask):
        emb = "distilbert.embeddings."
        batch, length = indices.shape
        x = (self.weights[emb + "word_embeddings.weight"][indices]
             + self.weights[emb + "position_embeddings.weight"][:length])
        x = self.layer_norm(x, emb + "LayerNorm")
        for layer in range(6):
            prefix = f"distilbert.transformer.layer.{layer}."
            qkv = []
            for name in ("q", "k", "v"):
                projection = self.linear(x, prefix + "attention." + name + "_lin")
                qkv.append(projection.reshape(batch, length, 12, 64).transpose(0, 2, 1, 3))
            q, k, v = qkv
            logits = (q / 8) @ k.swapaxes(-1, -2)
            logits = np.where(mask[:, None, None, :], logits, -1e9)
            attention = softmax(logits) @ v
            attention = attention.transpose(0, 2, 1, 3).reshape(batch, length, 768)
            attn_out = self.linear(attention, prefix + "attention.out_lin")
            x = self.layer_norm(x + attn_out, prefix + "sa_layer_norm")
            hidden = self.linear(x, prefix + "ffn.lin1")
            hidden = 0.5 * hidden * (1 + erf(hidden / np.sqrt(np.float32(2))))
            output = self.linear(hidden, prefix + "ffn.lin2")
            x = self.layer_norm(x + output, prefix + "output_layer_norm")
        pooled = np.maximum(self.linear(x[:, 0], "pre_classifier"), 0)
        return softmax(self.linear(pooled, "classifier"))

def distil_probabilities(checkpoint, comments):
    with ZipFile(checkpoint) as archive:
        tok = BertEncoding(json.loads(archive.read("distilbert_full6446/tokenizer.json")))
        config = json.loads(archive.read("distilbert_full6446/config.json"))
        assert config["id2label"] == {"0": "Non-Hate", "1": "Hate"}
        raw = archive.read("distilbert_full6446/model.safetensors")
    header_size = int.from_bytes(raw[:8], "little")
    config = json.loads(raw[8:8+header_size])
    weights = {}
    for name, layout in config.items():
        if name != "__metadata__":
            assert layout["dtype"] == "F32"
            weights[name] = np.frombuffer(
                raw, dtype="<f4", offset=8 + header_size + layout["data_offsets"][0],
                count=np.prod(layout["shape"]),
            ).reshape(layout["shape"])
    model = DistilClassifier(weights)
    tokens = [tok.encode(text) for text in comments]
    predictions = np.empty((len(tokens), 2), dtype=np.float32)
    order = sorted(range(len(tokens)), key=lambda i: len(tokens[i]))
    with threadpool_limits(limits=4, user_api="blas"):
        for start in range(0, len(tokens), 16):
            rows = order[start:start + 16]
            length = max(len(tokens[i]) for i in rows)
            inputs = np.zeros((len(rows), length), dtype=np.int64)
            for j, i in enumerate(rows):
                inputs[j, :len(tokens[i])] = tokens[i]
            predictions[rows] = model.predict(inputs, inputs != 0)
            if start % 160 == 0:
                print(f"DistilBERT {start + len(rows)}/{len(tokens)}", flush=True)
    return predictions


def read_inputs(final_backup, train_path, test_path, final_path):
    train = pd.read_csv(train_path, usecols=["Label", "Comment"])
    test = pd.read_csv(test_path, usecols=["id", "Comment"])
    final = pd.read_csv(final_path, usecols=["id", "label"])
    require(len(test) == len(final) == 806 and test.id.is_unique and final.id.is_unique
            and set(test.id) == set(final.id), "Test and final prediction IDs differ.")
    final = final.set_index("id").loc[test.id, "label"].to_numpy()
    require(set(final) <= set(LABELS), "Unexpected label in the saved final predictions.")
    with ZipFile(final_backup) as archive:
        archived = pd.read_csv(io.BytesIO(member(archive, "HASTIKA_TaskA_FINAL_probability_audit.csv")))
        with np.load(io.BytesIO(member(archive, "taskA_FINAL_OOF_PACKAGE.npz")), allow_pickle=False) as pkg:
            base_oof = np.column_stack([pkg[key] for key in BASE_COLUMNS]).astype(float)
            y = pkg["y"].astype(int)
            folds = pkg["fold_ids"].astype(int)
            nested = pkg["champion_nested_meta"].astype(float)
        spec = json.loads(member(archive, "taskA_FINAL_MANIFEST.json"))["meta"]

    require(archived.id.is_unique and set(archived.id) == set(test.id),
            "The archived probability table does not match the test IDs.")
    require(np.array_equal(train.Label.map({"Non-Hate": 0, "Hate": 1}), y),
            "The training CSV has a different label order from the frozen OOF package.")
    require(abs(f1_score(y, nested >= 0.5, average="macro") - 0.830200129733242) < 1e-9,
            "Unexpected OOF experiment.")
    return train, test, final, archived.set_index("id").loc[test.id], base_oof, y, folds, nested, spec

def reconstruct(inputs, oof_sol, distil, classical=None, use_manifest=False):
    train, test, final, archived, base_oof, y, folds, nested, spec = inputs
    base = archived[["p_W050", "p_Distil", "p_CombinedNB", "p_CharNB", "p_WordNB"]].to_numpy(copy=True)
    if classical is not None:
        base[:, [0, 2, 3, 4]] = classical
    require(distil.shape == (806,) and np.isfinite(distil).all(), "Invalid Distil test probabilities.")
    base[:, 1] = distil

    rank_score = base_oof.std(axis=1)
    hard_indices = []
    sol_labels = []
    with ZipFile(oof_sol) as archive:
        for fold, expected in enumerate(FOLD_COUNTS):
            threshold = np.quantile(rank_score[folds != fold], 0.75)
            hard = np.flatnonzero((folds == fold) & (rank_score >= threshold))
            name = "SOL_HARD307_CHECKPOINT.json" if fold == 0 else f"SOL_FOLD{fold}_CHECKPOINT.json"
            old = json.loads(member(archive, name))
            answers = old["predictions"]
            require(old["model"] == "openai/gpt-6.1-sol", f"Unexpected model in fold {fold}.")
            require(len(hard) == expected and set(map(str, hard)) == set(answers),
                    f"Unexpected OOF split or missing historical answers in fold {fold}.")
            hard_indices.extend(hard)
            sol_labels.extend(LABELS.index(answers[str(i)]) for i in hard)

    hard = np.asarray(hard_indices, dtype=int)
    benefit = (np.asarray(sol_labels) == y[hard]).astype(int)
    benefit -= ((nested[hard] >= 0.5) == y[hard]).astype(int)
    require(((benefit == 1).sum(), (benefit == -1).sum()) == (288, 260),
            "Unexpected historical router targets.")
    stack = LogisticRegression(C=1.0, solver="lbfgs", max_iter=2000).fit(base_oof, y)
    print("Max meta coefficient difference from archived model:",
          np.max(np.abs(stack.coef_ - np.asarray(spec["coefficients"]))))
    if use_manifest:
        from scipy.special import expit
        stack_p = expit(base @ np.asarray(spec["coefficients"])[0] + spec["intercept"][0])
    else:
        stack_p = stack.predict_proba(base)[:, 1]
    router = make_pipeline(StandardScaler(), LogisticRegression(
        C=0.5, max_iter=3000, random_state=42,
    )).fit(features(base_oof, nested, train.Comment.fillna("").astype(str).to_numpy())[hard], benefit)
    candidates = np.flatnonzero(base.std(axis=1) >= np.quantile(rank_score, 0.75))
    x = features(base, stack_p, test.Comment.fillna("").astype(str).to_numpy())
    prob = router.predict_proba(x[candidates])
    classes = list(router[-1].classes_)
    gain = prob[:, classes.index(1)] - prob[:, classes.index(-1)]
    selected = candidates[gain > 0]
    route = np.isin(np.arange(len(test)), selected)
    champion = np.asarray(LABELS)[(stack_p >= 0.5).astype(int)]
    changed = champion != final
    fingerprint = {
        "candidates": len(candidates), "routed": int(route.sum()),
        "changed": int(changed.sum()), "changes_outside_route": int((changed & ~route).sum()),
        "nearest_stack_decision_margin": float(np.min(np.abs(stack_p - 0.5))),
        "nearest_gate_decision_margin": float(np.min(np.abs(gain))),
        "nearest_disagreement_margin": float(np.min(np.abs(base.std(axis=1) - np.quantile(rank_score, 0.75)))),
    }
    print("Reconstruction:", json.dumps(fingerprint))
    audit = pd.DataFrame({
        "id": test.id,
        "champion_p_hate": stack_p,
        "champion_label": champion,
        "pre_route": route,
        "final_label": final,
    })
    return audit, fingerprint



def get_input(paths, explicit, names):
    if explicit:
        source = Path(explicit)
        require(source.is_file(), f"File not found: {source}")
        return source
    for name in names:
        for root in paths:
            matches = sorted(root.rglob(name)) if root.exists() else []
            if matches:
                return matches[0]
    raise FileNotFoundError("Attach one of these files: " + ", ".join(names))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--taska-backup")
    parser.add_argument("--splits")
    parser.add_argument("--oof-sol")
    parser.add_argument("--model")
    parser.add_argument("--final")
    parser.add_argument("--audit", help="Existing corrected audit CSV or its backup ZIP")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)
    kaggle = Path("/kaggle/working")
    paths = [Path("/kaggle/input"), kaggle] if kaggle.exists() else [Path.cwd()]
    output = args.output_dir or (kaggle if kaggle.exists() else Path.cwd())
    output.mkdir(exist_ok=True, parents=True)
    splits = get_input(paths, args.splits, [
        "HASTIKA_task splits_submitted(1).zip", "HASTIKA_task splits_submitted.zip",
    ])
    final = get_input(paths, args.final, [
        "HASTIKA TASK A final predictions(after comp).csv", "predictions (1)(1).csv",
    ])
    with TemporaryDirectory() as temp:
        temp = Path(temp)
        gold = temp / "hastika_binary_test.csv"
        with ZipFile(splits) as archive:
            gold.write_bytes(member(archive, gold.name))
        if args.audit:
            result = evaluate(gold, Path(args.audit), final)
            result["provenance"] = "Scored the supplied corrected audit."
        else:
            backup = get_input(paths, args.taska_backup, [
                "HASTIKA_TASKA_FINAL_BACKUP.zip", "HASTIKA_TASKA_FINAL_BACKUP (2).zip",
            ])
            raw_sol = get_input(paths, args.oof_sol, [
                "HASTIKA_SOL_ALL_FOLDS_BACKUP(2).zip", "HASTIKA_SOL_ALL_FOLDS_BACKUP.zip",
            ])
            model = get_input(paths, args.model, ["distilbert_full6446_CORRECT.zip"])
            train = temp / "hastika_binary_train.csv"
            with ZipFile(splits) as archive:
                train.write_bytes(member(archive, train.name))
            inputs = read_inputs(backup, train, gold, final)
            # read_inputs loads only the ID and text from the test file.
            comments = inputs[1]["Comment"].fillna("").astype(str).tolist()
            distil = distil_probabilities(model, comments)[:, 1]
            audit, fingerprint = reconstruct(inputs, raw_sol, distil)
            actual = tuple(fingerprint[k] for k in (
                "candidates", "routed", "changed", "changes_outside_route",
            ))
            require(actual == (221, 105, 36, 0),
                    f"Run signature {actual} differs from the corrected notebook log.")
            staged = temp / REBUILT_NAME
            audit.to_csv(staged, index=False)
            result = evaluate(gold, staged, final)
            result["provenance"] = (
                "Reconstructed ensemble and route from archived model and OOF inputs "
                "and scored the original saved final labels."
            )
            result["fingerprint"] = fingerprint
            (output / REBUILT_NAME).write_bytes(staged.read_bytes())

    destination = output / "routing_ablation_results.json"
    destination.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("Saved", destination)
    print(f"Ensemble only Macro-F1: {result['ensemble_only']['macro_f1']:.6f}")
    print(f"Ensemble + Sol Macro-F1: {result['ensemble_plus_sol']['macro_f1']:.6f}")
    print(f"Fixed {result['fixed']} errors and introduced {result['broken']} errors.")


if __name__ == "__main__":
    # IPython injects kernel arguments when code is pasted directly in a cell.
    main([] if "get_ipython" in globals() else None)
