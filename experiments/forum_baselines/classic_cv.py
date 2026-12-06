"""CPU-only preference baselines on the public prediction split."""

import argparse
from collections import defaultdict
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image, ImageOps

from run import is_four_image, load_public
from aesmme_aesthetic_memory.mam import digest, own_spans, write_json


# Weak supervision from first-person, affirmative or negative judgments.
POSITIVE = r"\bi\s+(?:(?:really|quite|especially|particularly|do)\s+)?(?:like|love|enjoy)\b|\bmy favou?rite\b|\b(?:this|that) (?:works for me|appeals to me)\b"
NEGATIVE = r"\bi\s+(?:(?:really|quite|especially|particularly|do)\s+)?(?:dislike|hate)\b|\bi\s+(?:do not|don't|did not|didn't)\s+(?:really\s+)?(?:like|enjoy)\b|\b(?:not to my taste|not my cup of tea|doesn't work for me|leaves me cold)\b"
AMBIGUOUS = r"\b(?:but|however|although|except|whereas|even though|rather than|prefer|if)\b|[?\"“”]"
ASK_NEGATIVE = r"\bdislike\b|\bnegatively\b|\bleast likely\b|\bless to (?:her|his|their) taste\b"
ASK_POSITIVE = r"\bpositiv(?:e|ely)\b|\bbest matches\b|\blike most\b|\bfavou?rite\b"


def image_paths(blocks, block_type):
    for block in blocks:
        if block["type"] == "image":
            yield block["path"]
        elif block["type"] in block_type:
            yield from image_paths(block["content"], block_type)


def history_examples(row):
    labels = defaultdict(set)
    posts = defaultdict(set)
    for post in row["history"]["posts"]:
        if post["author"] != row["target_name"]:
            continue
        text = " ".join(own_spans(post["content"])).lower().replace("’", "'")
        if re.search(AMBIGUOUS, text):
            continue
        pos, neg = (bool(re.search(pattern, text)) for pattern in (POSITIVE, NEGATIVE))
        if pos == neg:
            continue
        paths = set(image_paths(post["content"], {"format", "quote"}))
        if len(paths) == 1:
            path, = paths
            if any(block["type"] == "unavailable_image" for block in post["content"]):
                continue
            labels[path].add(int(pos))
            posts[path].add(post["id"])
    return {path: (next(iter(signs)), sorted(posts[path])) for path, signs in labels.items() if len(signs) == 1}


def normalized(values):
    values = np.asarray(values, dtype=np.float64).ravel()
    return values / max(1e-12, np.linalg.norm(values))


@lru_cache(maxsize=8192)
def features(path):
    with Image.open(path) as source:
        source.draft("RGB", (96, 96))
        image = ImageOps.exif_transpose(source)
        aspect = np.tanh(np.log(image.width / image.height))
        image.thumbnail((96, 96), Image.Resampling.BILINEAR)
        rgba = image.convert("RGBA")
        rgb = Image.new("RGB", rgba.size, "white")
        rgb.paste(rgba, mask=rgba.getchannel("A"))
        rgb = rgb.resize((64, 64), Image.Resampling.BILINEAR)

    hsv = np.asarray(rgb.convert("HSV"), dtype=np.int32)
    hue, sat, val = hsv.transpose(2, 0, 1)
    color_bins = (hue // 16) * 32 + (sat // 32) * 4 + val // 64
    color = normalized(np.sqrt(np.bincount(color_bins.ravel(), minlength=512)))

    gray = np.asarray(rgb.convert("L"), dtype=float)
    gy, gx = np.gradient(gray)
    orientation = (np.arctan2(gy, gx) % np.pi) * (9 / np.pi)
    bins = orientation.astype(int) % 9
    cells = np.arange(64).reshape(8, 8).repeat(8, axis=0).repeat(8, axis=1)
    hog_cells = np.bincount((cells * 9 + bins).ravel(), np.hypot(gx, gy).ravel(),
                            minlength=64 * 9).reshape(8, 8, 9)
    hog = normalized([normalized(hog_cells[y:y + 2, x:x + 2]) for y in range(7) for x in range(7)])

    center = gray[1:-1, 1:-1]
    lbp_codes = np.zeros(center.shape, dtype=np.uint8)
    for bit, (y, x) in enumerate(((0, 0), (0, 1), (0, 2), (1, 2), (2, 2), (2, 1), (2, 0), (1, 0))):
        lbp_codes |= (gray[y:y + 62, x:x + 62] >= center).astype(np.uint8) << bit
    lbp = normalized(np.sqrt(np.bincount(lbp_codes.ravel(), minlength=256)))
    return np.r_[color, hog, lbp, aspect]


@lru_cache(maxsize=8192)
def pixel_source_hash(path):
    with open(path, "rb") as stream:
        return sha256(stream.read()).hexdigest()


def annotated_examples(row, annotation):
    if (annotation["user_id"], annotation["history_id"]) != (row["user_id"], row["history"]["id"]):
        raise ValueError("Historical labels do not match the current user and snapshot")
    posts = {post["id"]: post for post in row["history"]["posts"]}
    order = {pid: i for i, pid in enumerate(posts)}
    for entry in annotation["entries"]:
        pid = entry["post_id"]
        source, ordinal = entry["ref"].rsplit("/image", 1)
        post = posts[pid]
        paths = list(image_paths(posts[source]["content"], {"format", "quote"}))
        index = int(ordinal) - 1
        if (order[source] > order[pid] or post["author"] != row["target_name"]
                or not any(entry["quote"] in span for span in own_spans(post["content"]))
                or not 0 <= index < len(paths) or pixel_source_hash(paths[index]) != entry["sha256"]):
            raise ValueError("Historical label could not be bound to its source post and image")
        polarity = {"positive": 1, "negative": 0}[entry["polarity"]]
        yield paths[index], polarity, [pid]


def predict(row, method, examples):
    question = row["question"]
    options = question["options"]
    four = is_four_image(question)
    candidates = [[o["image"]["path"]] for o in options] if four else [[im["path"] for im in question["images"]]]
    candidate_hashes = {pixel_source_hash(path) for group in candidates for path in group}
    support = {}
    for path, polarity, post_ids in examples:
        image_hash = pixel_source_hash(path)
        if image_hash not in candidate_hashes:
            support.setdefault(image_hash, []).append((path, polarity, post_ids))
    examples = [matches[0] for matches in support.values() if len({x[1] for x in matches}) == 1]
    if not all(candidates):
        raise ValueError("Expected an image or image group for every prediction")
    test = np.asarray([np.mean([features(path) for path in group], axis=0) for group in candidates])
    classes = np.asarray([polarity for _, polarity, _ in examples])
    num_pos, num_neg = int(classes.sum()), len(classes) - int(classes.sum())
    scores = np.zeros(len(test))
    fitted_svm = method == "svm" and num_pos > 0 and num_neg > 0
    if fitted_svm:
        from sklearn.svm import LinearSVC
        train = np.asarray([features(path) for path, _, _ in examples])
        model = LinearSVC(C=1.0, class_weight="balanced", dual=True, random_state=0)
        scores = model.fit(train, classes).decision_function(test)
    elif examples:
        train = np.asarray([features(path) for path, _, _ in examples])
        distances = np.sum((test[:, None, :] - train[None, :, :]) ** 2, axis=-1)
        for polarity, sign in ((0, -1), (1, 1)):
            same = distances[:, classes == polarity]
            if same.shape[1]:
                scores += sign / (1 + np.sort(same, axis=1)[:, :3].mean(axis=1))

    if four:
        negative, positive = (bool(re.search(pattern, question["prompt"].lower())) for pattern in
                              (ASK_NEGATIVE, ASK_POSITIVE))
        if negative == positive:
            raise ValueError(f"Unknown four-image preference direction for {question['id']}")
        oriented = -scores if negative else scores
        label = max((option["label"] for option in options),
                    key=lambda label: (oriented[ord(label) - ord("A")], digest([question["id"], label])))
    else:
        labels = {o["text"].lower(): o["label"] for o in options}
        if set(labels) != {"positive", "negative"}:
            raise ValueError("Classical CV supports only the preference prediction split")
        label = labels["positive" if scores[0] >= 0 else "negative"]
    return {"prediction": label, "positive_support": num_pos, "negative_support": num_neg,
            "fit": "linear_svm" if fitted_svm else "nearest_evidence" if examples else "no_evidence",
            "source_posts": sorted({post for _, _, ids in examples for post in ids}),
            "visual_scores": scores.tolist()}


def main():
    import PIL
    import sklearn

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--history-labels", type=Path, help="Optional previously extracted work-level labels")
    args = parser.parse_args()
    rows = load_public(args.dataset)
    annotations = json.loads(args.history_labels.read_text()) if args.history_labels else None
    if annotations is not None and annotations["items"].keys() != {row["question"]["id"] for row in rows}:
        raise ValueError("Historical annotation coverage differs from the prediction split")
    args.output.mkdir(parents=True, exist_ok=False)
    protocol = {"methods": ["knn", "svm"], "features": ["HSV", "HOG", "LBP", "aspect_ratio"],
                "device": "cpu", "gold_read": False, "model_calls": 0, "questions": len(rows),
                "code_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
                "inputs_sha256": digest(rows), "numpy": np.__version__, "pillow": PIL.__version__,
                "scikit_learn": sklearn.__version__, "status": "running"}
    if annotations is not None:
        protocol.update(history_labels=annotations["source"], history_labels_sha256=digest(annotations))
    write_json(args.output / "protocol.json", protocol)
    try:
        examples = {}
        for row in rows:
            qid = row["question"]["id"]
            examples[qid] = [(path, sign, pids) for path, (sign, pids) in history_examples(row).items()]
            if annotations is not None:
                examples[qid].extend(annotated_examples(row, annotations["items"][qid]))
        for method in protocol["methods"]:
            records = [
                {"user_id": row["user_id"], "history_id": row["history"]["id"],
                 "question_id": row["question"]["id"],
                 "arms": {"baseline": predict(row, method, examples[row["question"]["id"]])}}
                for row in rows
            ]
            write_json(args.output / method / "predictions.json", records)
        protocol["status"] = "complete"
    except Exception:
        protocol["status"] = "failed"
        raise
    finally:
        write_json(args.output / "protocol.json", protocol)


if __name__ == "__main__":
    main()
