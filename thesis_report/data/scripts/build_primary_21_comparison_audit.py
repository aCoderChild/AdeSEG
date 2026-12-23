#!/usr/bin/env python3
"""Reaggregate the frozen 21-sequence report panel; never run model inference.

The 21st CMSA row is a separate cropped MPS run joined to 20 historical CPU
runs. The MedSAM2 framewise seq23 inference view is not verified. Consequently
this is a mixed-run, method-specific descriptive aggregation, not a claim of a
fully matched-input benchmark or of independent validation.
"""

import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "thesis_report/data"
DRIVE = Path.home() / "Library/CloudStorage/GoogleDrive-phammaianh11102005@gmail.com/My Drive/AdeSEG/outputs"
EXPERIMENT = DRIVE / "experiment"
EXPECTED = {"comparator_evidence.json": "2c0f334a9256151e445ad9c3ef20242ad2c882472e7acccd350ec4118f772e20",
            "present_frame_comparison.csv": "546404df5c926f7fb0e3468257f2a1a7ee80f406f2d1c2282056a5823344568d"}
AUDIT = EXPERIMENT / "prompt_boundary_verification_20261116b/cmsa_author_seq23_matched_frame_audit_v1.json"
AUDIT_SHA = "e03bc0dc07bc15f6bd64ab32733a2477d655e0144c520e2fa423d7d33cfa6d24"
OLD_LEAN = EXPERIMENT / "lean_polypgen_full_v1/attempt03/comparison.md"
OLD_LEAN_SHA = "22871a4edd2c4341cc1497976c89832d05179f540d87e90b6569377c9e4f36ce"
OLD_CMSA_SETUP = EXPERIMENT / "cmsa_net_polypgen_v1/full_attempt01/setup.json"
OLD_CMSA_SETUP_SHA = "39efa111e0d9602149b8eb2a732eab879334e236b579235e7e0dbccc0ba8698b"
NEW_CMSA_RECEIPT = EXPERIMENT / "contrast_refinement_v1/cmsa_seq23_viewport_mps_v1_attempt02/full/receipt.json"
NEW_CMSA_RECEIPT_SHA = "27d8ef963163b0680d72a6356345ecc64cec16545ff924b196058c767ba4490e"
OUTPUT = DATA / "primary_21_comparison_audit.json"
SEQUENCES = {f"seq{i}" for i in range(2, 24)} - {"seq7"}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_bound(path, expected):
    data = Path(path).read_bytes()
    if digest(data) != expected:
        raise ValueError(f"SHA-256 differs: {path}")
    return data


def validate_score(value):
    value = float(value)
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("Dice score must be finite and in [0, 1]")
    return value


def index_rows(rows):
    result = {}
    for sequence, entries in rows.items():
        for row in entries:
            key = (sequence, int(row["source_frame_index"]))
            if key in result:
                raise ValueError(f"duplicate frame: {key}")
            result[key] = row
    return result


def build():
    evidence = json.loads(read_bound(DATA / "comparator_evidence.json", EXPECTED["comparator_evidence.json"]))
    old_lean = read_bound(OLD_LEAN, OLD_LEAN_SHA).decode("utf-8")
    if "| lean | 0.73446 |" not in old_lean or "Initial ground-truth mask, CPU FP32" not in old_lean:
        raise ValueError("historical Lean reference context differs")
    old_cmsa = json.loads(read_bound(OLD_CMSA_SETUP, OLD_CMSA_SETUP_SHA))
    new_cmsa = json.loads(read_bound(NEW_CMSA_RECEIPT, NEW_CMSA_RECEIPT_SHA))
    identity = new_cmsa["identity"]
    for key in ("checkpoint_sha256", "author_revision", "author_test_sha256"):
        if old_cmsa[key] != identity[key]:
            raise ValueError(f"nominal CMSA setup differs in {key}")
    if (old_cmsa["device"] != "cpu" or old_cmsa["clip_length"] != 4
            or old_cmsa["probability_threshold"] != 128 or identity["device"] != "mps"
            or identity["normalization"] != "released"):
        raise ValueError("CMSA mixed-run protocol differs")
    joined_bytes = read_bound(DATA / "present_frame_comparison.csv", EXPECTED["present_frame_comparison.csv"])
    joined = list(csv.DictReader(joined_bytes.decode("utf-8").splitlines()))
    if len(joined) != 1683 or {r["sequence"] for r in joined} != SEQUENCES:
        raise ValueError("21-sequence / 1683 present-frame cohort differs")
    keys = [(r["sequence"], int(r["source_frame_index"])) for r in joined]
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate joined sequence/frame")
    subset = [r for r in joined if r["common20_cohort"] == "True"]
    if len(subset) != 1647 or {r["sequence"] for r in subset} != SEQUENCES - {"seq23"}:
        raise ValueError("20-sequence / 1647 present-frame subset differs")
    if any(r["common20_cohort"] != ("False" if r["sequence"] == "seq23" else "True") for r in joined):
        raise ValueError("common-20 flag differs")

    source_keys = ("automatic_18", "automatic_priority_3", "lean_21", "native_21_aggregate", "cmsa_20",
                   "framewise_yolo_csv", "framewise_yolo_sequence_csv")
    source_bytes = {k: read_bound(evidence["sources"][k]["path"], evidence["sources"][k]["sha256"])
                    for k in source_keys}
    score_sources = {k: json.loads(source_bytes[k]) for k in
                     ("automatic_18", "automatic_priority_3", "lean_21", "cmsa_20")}
    if any(not s.get("passed") for s in score_sources.values()):
        raise ValueError("a source score audit did not pass")
    indexes = {k: index_rows(s["rows"]) for k, s in score_sources.items()}
    image_scores = defaultdict(list)
    for row in csv.DictReader(source_bytes["framewise_yolo_csv"].decode("utf-8").splitlines()):
        image_scores[(row["sequence"], row["frame"])].append(row)

    fields = (("sam21_dice", None, "native"), ("lean_dice", "lean_21", "lean_author_mps"),
              ("samurai_dice", None, "samurai"), ("sam2long_dice", None, "sam2long"),
              ("cmsa_dice", "cmsa_20", "cmsa"))
    for row in joined:
        key = (row["sequence"], int(row["source_frame_index"]))
        for field, source, method in fields:
            if field == "cmsa_dice" and row["sequence"] == "seq23":
                if row[field] != "":
                    raise ValueError("historical seq23 CMSA must not be used")
                continue
            source = source or ("automatic_priority_3" if row["sequence"] in {"seq11", "seq20", "seq23"}
                                else "automatic_18")
            source_row = indexes[source].get(key)
            if (source_row is None or not source_row["post_prompt"] or not source_row[method]["present"]
                    or not math.isclose(validate_score(row[field]), validate_score(source_row[method]["dice"]),
                                        abs_tol=1e-12, rel_tol=0)):
                raise ValueError(f"source Dice/presence mismatch for {key}, {field}")
        found = image_scores[(row["sequence"], Path(row["source_filename"]).stem)]
        if (len(found) != 1 or not math.isclose(validate_score(row["framewise_yolo_dice"]),
                                                 validate_score(found[0]["dice"]), abs_tol=1e-12, rel_tol=0)):
            raise ValueError(f"framewise source mismatch for {key}")

    audit = json.loads(read_bound(AUDIT, AUDIT_SHA))
    if (not audit.get("passed") or audit.get("viewport_xyxy") != [446, 0, 1280, 720]
            or audit.get("initial_prompt_ordinal") != 0 or len(audit["rows"]) != 56
            or audit.get("label_outside_viewport_pixels") != 0):
        raise ValueError("cropped seq23 CMSA audit differs")
    seq23_rows = [row for row in audit["rows"] if row["ordinal"] > 0 and row["cmsa"]["present"]]
    if len(seq23_rows) != 36:
        raise ValueError("expected 36 labeled-present seq23 frames")
    joined23 = {int(row["source_frame_index"]): row for row in joined if row["sequence"] == "seq23"}
    if len(joined23) != 36 or set(joined23) != {int(row["source_frame_index"]) for row in seq23_rows}:
        raise ValueError("seq23 present identities differ")
    for row in seq23_rows:
        record = joined23[int(row["source_frame_index"])]
        if not math.isclose(validate_score(record["lean_dice"]), validate_score(row["author_lean"]["dice"]),
                            abs_tol=1e-12, rel_tol=0):
            raise ValueError("seq23 author Lean score differs from crop audit")

    names = (("SAM 2.1 baseline", "sam21_dice"), ("Lean-SAM2", "lean_dice"),
             ("SAMURAI", "samurai_dice"), ("SAM2Long", "sam2long_dice"),
             ("MedSAM2 frame-wise (YOLO per image)", "framewise_yolo_dice"), ("CMSA-Net (mixed-run)", "cmsa_dice"))
    summaries = []
    for name, field in names:
        per_sequence = defaultdict(list)
        for row in joined:
            if field != "cmsa_dice" or row["sequence"] != "seq23":
                per_sequence[row["sequence"]].append(validate_score(row[field]))
        if field == "cmsa_dice":
            per_sequence["seq23"] = [validate_score(row["cmsa"]["dice"]) for row in seq23_rows]
        if set(per_sequence) != SEQUENCES or sum(map(len, per_sequence.values())) != 1683:
            raise ValueError(f"cohort mismatch: {name}")
        seq_means = {k: mean(v) for k, v in sorted(per_sequence.items())}
        summaries.append({"method": name, "sequence_dice": mean(seq_means.values()),
                          "frame_dice": mean(v for values in per_sequence.values() for v in values),
                          "sequences": len(per_sequence), "present_frames": 1683,
                          "seq23_dice": seq_means["seq23"], "per_sequence_dice": seq_means})

    med_sequence_rows = list(csv.DictReader(source_bytes["framewise_yolo_sequence_csv"].decode("utf-8").splitlines()))
    all_frames_21 = [r for r in med_sequence_rows if r["sequence"] in SEQUENCES]
    if len(all_frames_21) != 21 or sum(int(r["frames"]) for r in all_frames_21) != 2141:
        raise ValueError("historic MedSAM2 all-frame denominator differs")
    return {"format": "primary_21_comparison_audit_v1", "passed": True,
            "scope": "21 sequences; 1683 labeled-present post-automatic-prompt frame identities; exploratory descriptive comparison",
            "sequences": sorted(SEQUENCES, key=lambda s: int(s[3:])), "present_frames": 1683,
            "rows": summaries,
            "historical_medsam_all_frame_reference": {"sequences": 21, "all_frames": 2141,
                "sequence_dice": mean(validate_score(r["dice"]) for r in all_frames_21),
                "description": "All-frame sequence-macro mean, including empty and initialization frames; not the present-target metric."},
            "historical_lean_gt_prompt_reference": {"sequence_dice": 0.73446, "sequences": 21,
                "description": "Earlier initial-GT-mask CPU FP32 run; different prompt and target set; CPU RoPE discrepancy was later identified."},
            "cmsa_mixed_run_provenance": {"historical_setup_device": "cpu", "seq23_device": "mps",
                "matching_nominal_checkpoint_sha256": identity["checkpoint_sha256"],
                "matching_nominal_author_revision": identity["author_revision"],
                "matching_nominal_author_test_sha256": identity["author_test_sha256"],
                "qualification": "The historical setup record is not cryptographically bound to every saved prediction; source-image hashes are unavailable for its 20-sequence archive."},
            "source_sha256": {"comparator_evidence.json": EXPECTED["comparator_evidence.json"],
                              "present_frame_comparison.csv": EXPECTED["present_frame_comparison.csv"],
                              "cmsa_seq23_matched_audit": AUDIT_SHA,
                              "historical_lean_comparison": OLD_LEAN_SHA,
                              "historical_cmsa_setup": OLD_CMSA_SETUP_SHA,
                              "seq23_cmsa_receipt": NEW_CMSA_RECEIPT_SHA,
                              **{k: evidence["sources"][k]["sha256"] for k in source_keys}},
            "limitations": ["Prior CMSA twenty sequences are historical CPU outputs lacking inference image-hash and original setup-completion binding; cropped seq23 is a separate MPS run, so CMSA is a mixed-run contextual aggregate.",
                "Seq23 MedSAM2's inference-time view is not verified against Lean's retrospectively selected crop; its saved masks are full-frame but do not establish the original inference crop.",
                "Framewise MedSAM2 checkpoint, detector and preprocessing provenance is not established by its CSV.",
                "Prompting and temporal access differ: framewise YOLO per image, unprompted CMSA clips, and video initialization/propagation; SAM2Long is offline.",
                "Prior results are repeatedly inspected and do not establish independent generalization or causal architectural comparisons."]}


def main():
    result = build()
    encoded = (json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    if OUTPUT.exists() and OUTPUT.read_bytes() != encoded:
        raise FileExistsError(f"existing output differs: {OUTPUT}")
    if not OUTPUT.exists():
        OUTPUT.write_bytes(encoded)
    print(json.dumps({"path": str(OUTPUT), "sha256": digest(encoded),
                      "rows": [{k: r[k] for k in ("method", "sequence_dice", "frame_dice")} for r in result["rows"]]}))


if __name__ == "__main__":
    main()
