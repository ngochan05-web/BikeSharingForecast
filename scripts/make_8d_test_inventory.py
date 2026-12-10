import json
import subprocess
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
verification = root / "outputs/verification"
before = json.loads((verification / "model_interpretation_8d_test_inventory.json").read_text(encoding="utf-8"))
command = [sys.executable, "-m", "pytest", "--collect-only", "-q", "--basetemp=.pytest_tmp_codex", "-p", "no:cacheprovider"]
result = subprocess.run(command, cwd=root, capture_output=True, text=True, encoding="utf-8", errors="replace", check=True)
text = result.stdout + "\n" + result.stderr
after_ids = sorted({line.strip() for line in text.splitlines() if line.strip().startswith("tests/") and "::" in line})
old_ids = before["before_node_ids"]
added = sorted(set(after_ids) - set(old_ids))
removed = sorted(set(old_ids) - set(after_ids))
inventory = {
    "step": "8D", "before_count": len(old_ids), "after_count": len(after_ids),
    "before_node_ids": old_ids, "after_node_ids": after_ids,
    "added_node_ids": added, "removed_node_ids": removed,
    "old_node_ids_preserved": not removed and set(old_ids).issubset(after_ids),
    "inventory_status": "PASS" if not removed and after_ids else "FAIL",
    "source_snapshot": "outputs/verification/model_interpretation_8d_test_inventory.json",
}
(verification / "error_analysis_8d_test_inventory.json").write_text(json.dumps(inventory, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
temp_output = verification / ".pytest_collect_8d_after.txt"
if temp_output.exists():
    temp_output.unlink()
print(json.dumps({k: inventory[k] for k in ("before_count", "after_count", "added_node_ids", "removed_node_ids", "old_node_ids_preserved", "inventory_status")}, ensure_ascii=False, indent=2))
