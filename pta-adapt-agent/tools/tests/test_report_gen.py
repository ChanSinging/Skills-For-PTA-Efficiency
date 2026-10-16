import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import report_gen

FIXTURE = Path(__file__).parent / "fixtures" / "state_sample.json"
WORKDIR = FIXTURE.parent / "workdirs_sample"
DATE = "2026-10-13"
WEEK = "2026-08-16"
WEEK_DOC = f"report_{WEEK}.md"


def render():
    state = json.loads(FIXTURE.read_text(encoding="utf-8"))
    return report_gen.render_all(state, WORKDIR, gen_date=DATE)


def task_docs():
    return {name: text for name, text in render().items() if name != WEEK_DOC}


def test_week_folder_contents():
    assert set(render()) == {
        WEEK_DOC,
        "report_2026-08-16_189863.md",
        "report_2026-08-16_190672.md",
        "report_2026-08-16_191111.md",
    }


def test_template_sections_present():
    for text in task_docs().values():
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


def test_week_report_sections():
    text = render()[WEEK_DOC]
    for sec in (
        "# PTA 自主适配周报（agent 生成）",
        "> 输入周报: .pta_upstream_watch/report_2026-08-16.md",
        "## 本周任务概览（2026-08-16）",
        "| 任务 | PR | 优先级 | 类型 | 状态 | 尝试 |",
        "|------|----|--------|------|------|------|",
        "## 详细结果",
        "## 观察与 do-not-sync",
        "## 分支清单",
        "> 安全规则: agent 不 push。以上分支与报告审阅通过后，由人工完成推送/合入。",
    ):
        assert sec in text


def test_week_report_covers_all_tasks():
    text = render()[WEEK_DOC]
    for row in (
        "| T-001 | #189863 | P1 | TEST_ENABLE | done | 0/3 |",
        "| T-002 | #193115 | P2 | OBSERVE | pending | 0/3 |",
        "| T-003 | #190672 | P2 | TEST_ENABLE | deferred | 3/3 |",
        "| T-004 | #191111 | P2 | TEST_ENABLE | done | 1/3 |",
    ):
        assert row in text
    assert "- #193115 [OBSERVE] MONITOR_UPSTREAM" in text


def test_week_report_blocked_and_notes():
    text = render()[WEEK_DOC]
    assert text.count("**BLOCKED**") == 1
    # execution tasks render the structured summary block; watch tasks a one-line 备注
    assert text.count("**PR 测试移植与验证小结**") == 2
    assert "【处理结论】" in text
    assert "hccl init failed 3x" in text
    assert "备注: 分类补漏（MONITOR_UPSTREAM）" in text
    assert "状态: done | build: ok" in text
    assert "测试: pass=1 fail=1 skip=0 error=0" in text


def test_week_report_branch_list():
    text = render()[WEEK_DOC]
    assert text.count("— 本地，未推送；审阅后由人工推送") == 2
    assert "- `adapt/2026-W34/189863_P1` — 本地，未推送；审阅后由人工推送" in text
    assert "- `adapt/2026-W34/190672_P2` — 本地，未推送；审阅后由人工推送" in text


def test_deferred_conclusion_and_notes():
    text = render()["report_2026-08-16_190672.md"]
    assert "自验未完成(已阻塞)" in text
    assert "hccl init failed 3x" in text


def test_task_doc_renders_summary_block():
    text = render()["report_2026-08-16_191111.md"]
    assert "**PR 测试移植与验证小结**" in text
    assert "【处理结论】" in text
    assert "【产物路径与补充说明】" in text
    # the summary block replaces the old inline remaining-issues line
    assert "遗留问题/问题单：" not in text


def test_task_doc_without_notes_renders_placeholder():
    # an execution task with empty notes (state inconsistency) still renders the
    # summary heading with a visible placeholder — never the legacy label
    state = json.loads(FIXTURE.read_text(encoding="utf-8"))
    task = {"id": "T-099", "pr": 999999, "action": "PTA_ADAPTATION_REQUIRED",
            "task_type": "ADAPT", "priority": "P1", "branch": "", "status": "pending",
            "attempts": 0, "max_attempts": 3, "result": {}, "notes": ""}
    text = report_gen.render_task(state, WEEK, task, None, DATE)
    assert "**PR 测试移植与验证小结**" in text
    assert "未记录小结" in text
    assert "遗留问题/问题单：" not in text


def test_verify_task_renders_no_branch():
    docs = render()
    text = docs["report_2026-08-16_191111.md"]
    assert "附件：无代码变更（验证类任务，无需提交代码）" in text
    assert "【S6-FILL: 无代码变更(验证类任务)" in text
    assert "【S6-FILL: 来源: 分支 diff】" not in text
    assert "自验通过" in text
    week = docs[WEEK_DOC]
    assert "分支: —（验证类任务，无需提交代码）" in week
    assert "191111" not in week.split("## 分支清单")[1]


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


def test_main_writes_week_folder(tmp_path):
    report_gen.main(["--state", str(FIXTURE), "--workdir", str(WORKDIR), "--out-dir", str(tmp_path)])
    week_dir = tmp_path / WEEK
    assert sorted(p.name for p in week_dir.iterdir()) == [
        WEEK_DOC,
        "report_2026-08-16_189863.md",
        "report_2026-08-16_190672.md",
        "report_2026-08-16_191111.md",
    ]
