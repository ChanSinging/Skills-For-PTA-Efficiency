import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import report_gen

FIXTURE = Path(__file__).parent / "fixtures" / "state_sample.json"
WORKDIR = FIXTURE.parent / "workdirs_sample"
DATE = "2026-10-13"


def render():
    state = json.loads(FIXTURE.read_text(encoding="utf-8"))
    return report_gen.render_all(state, WORKDIR, gen_date=DATE)


def test_one_doc_per_execution_task():
    docs = render()
    assert set(docs) == {"report_2026-08-16_189863.md", "report_2026-08-16_190672.md"}


def test_template_sections_present():
    for text in render().values():
        for sec in (
            "| 需求链接 |", "| 需求背景 |", "| PR 信息 |", "| 需求负责人 |", "| 转测人 / 自验人 |",
            "| 自验环境 |", "| 测试范围 |", "| 转测时间 |", "| 自验结论 |",
            "## 一、需求背景", "### 1.1", "### 1.2", "### 1.3",
            "## 二、代码修改内容及原理", "### 2.1", "### 2.2", "### 2.3",
            "## 三、自验用例运行方法", "### 3.1", "### 3.2", "### 3.3", "### 3.4",
            "## 四、自验通过结果和证据", "### 4.1", "### 4.2", "### 4.3", "### 4.4", "### 4.5",
            "## 五、转测说明",
        ):
            assert sec in text


def test_observe_task_has_no_doc():
    assert not any("193115" in name for name in render())


def test_deferred_conclusion_and_notes():
    text = render()["report_2026-08-16_190672.md"]
    assert "自验未完成(已阻塞)" in text
    assert "hccl init failed 3x" in text


def test_in_progress_conclusion():
    text = render()["report_2026-08-16_189863.md"]
    assert "未完成(进行中)" in text


def test_human_placeholders_and_s6_slots():
    text = render()["report_2026-08-16_189863.md"]
    assert "【填写：需求总览链接】" in text
    assert "【填写：上库 PR 链接(push 后)】" in text
    assert "【S6-FILL" in text
    assert "https://github.com/pytorch/pytorch/pull/189863" in text


def test_not_involved_rows():
    text = render()["report_2026-08-16_189863.md"]
    assert text.count("不涉及(") == 3


def test_baseline_in_env_tables():
    text = render()["report_2026-08-16_189863.md"]
    assert text.count("2.14.0.dev20260719 @ e7003ce") == 2


def test_functional_table_from_result():
    text = render()["report_2026-08-16_189863.md"]
    assert "pass=1 fail=1 skip=0 error=0" in text
    assert "↳ test_reduce_scatter" in text


def test_absent_result_renders_not_executed():
    text = render()["report_2026-08-16_190672.md"]
    assert "| — | 本轮未执行 | — |" in text


def test_main_writes_out_dir(tmp_path):
    report_gen.main(["--state", str(FIXTURE), "--workdir", str(WORKDIR), "--out-dir", str(tmp_path)])
    assert (tmp_path / "report_2026-08-16_189863.md").exists()
    assert (tmp_path / "report_2026-08-16_190672.md").exists()
    assert not (tmp_path / "report_2026-08-16_193115.md").exists()
