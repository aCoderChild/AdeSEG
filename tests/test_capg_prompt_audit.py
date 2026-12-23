import json

import numpy as np
from PIL import Image

from scripts.audit_capg_prompts import audit


def test_capg_audit_reports_point_correctness(tmp_path):
    root = tmp_path / "data" / "seq8" / "masks"
    root.mkdir(parents=True)
    mask = np.zeros((20, 20), dtype=np.uint8)
    mask[5:15, 5:15] = 255
    Image.fromarray(mask).save(root / "0.jpg")
    prompts = tmp_path / "prompts.jsonl"
    prompts.write_text(json.dumps({
        "video_id": "seq8", "frame_index": 0,
        "direct_prompt": {
            "point_coords": [[10, 10], [1, 1]],
            "point_labels": [1, 0],
            "point_confidences": [0.9, 0.8],
        },
    }) + "\n")
    result = audit(prompts, tmp_path / "data")
    assert result["per_sequence"]["seq8"]["positive"]["accuracy"] == 1.0
    assert result["per_sequence"]["seq8"]["negative"]["accuracy"] == 1.0
