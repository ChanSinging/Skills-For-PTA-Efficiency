import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import report_gen

FIXTURE = Path(__file__).parent / "fixtures" / "state_sample.json"

def test_render_has_all_sections():
    state = json.loads(FIXTURE.read_text(encoding="utf-8"))
    text = report_gen.render(state, FIXTURE.parent / "workdirs_sample")
    for sec in ("## 本周任务概览", "## 详细结果", "## 观察与 do-not-sync", "## 分支清单"):
        assert sec in text

def test_render_marks_deferred_blocked():
    state = json.loads(FIXTURE.read_text(encoding="utf-8"))
    text = report_gen.render(state, FIXTURE.parent / "workdirs_sample")
    assert "BLOCKED" in text and "190672" in text.split("BLOCKED")[1][:200]

def test_render_lists_observe():
    state = json.loads(FIXTURE.read_text(encoding="utf-8"))
    text = report_gen.render(state, FIXTURE.parent / "workdirs_sample")
    assert "193115" in text.split("## 观察与 do-not-sync")[1][:300]
