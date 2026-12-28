from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[2]


def _load_script(name: str, relative_path: str):
    path = ROOT / relative_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    source = "from __future__ import annotations\n" + path.read_text(encoding="utf-8")
    exec(compile(source, str(path), "exec"), module.__dict__)
    return module


TEST_RUNNER = _load_script("_tilelang_ci_test_runner", ".github/scripts/test_tilelang.py")
REPORTER = _load_script("_tilelang_ci_reporter", ".github/scripts/report_test_results.py")


def _write_pass_xml(path: Path) -> None:
    root = ET.Element("testsuites")
    suite = ET.SubElement(
        root,
        "testsuite",
        name="pytest",
        tests="1",
        failures="0",
        errors="0",
        skipped="0",
        time="0.100",
    )
    ET.SubElement(
        suite,
        "testcase",
        classname="testing.python.test_ok",
        file="testing/python/test_ok.py",
        name="test_ok",
        time="0.100",
    )
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def test_write_timeout_xml_has_failure_metadata_and_escaping(tmp_path: Path):
    xml_path = tmp_path / "timeout.xml"
    config = TEST_RUNNER.TestConfig(
        file_path="examples/a&b/test_<kernel>.py",
        test_filter="TestSuite::test_case[param<&>]",
    )

    returned = TEST_RUNNER._write_timeout_xml(config, 17, 17.25, str(xml_path))

    assert returned == str(xml_path)
    raw_xml = xml_path.read_text(encoding="utf-8")
    assert "a&amp;b" in raw_xml
    assert "test_&lt;kernel&gt;.py" in raw_xml

    root = ET.parse(xml_path).getroot()
    suite = root.find("testsuite")
    assert suite is not None
    assert suite.attrib == {
        "name": "pytest-timeout",
        "tests": "1",
        "failures": "1",
        "errors": "0",
        "skipped": "0",
        "time": "17.250",
    }
    testcase = suite.find("testcase")
    assert testcase is not None
    assert testcase.get("classname") == config.file_path
    assert testcase.get("file") == config.file_path
    assert testcase.get("name") == config.test_filter
    assert testcase.get("time") == "17.250"

    failure = testcase.find("failure")
    assert failure is not None
    assert failure.get("type") == "TimeoutError"
    assert failure.get("message") == "Test timed out after 17 seconds"
    assert "forcibly terminated with SIGKILL" in (failure.text or "")
    assert TEST_RUNNER.parse_junit_xml_counts(str(xml_path)) == (1, 1, 0, 0)

    no_filter_xml = tmp_path / "timeout_no_filter.xml"
    TEST_RUNNER._write_timeout_xml(TEST_RUNNER.TestConfig("testing/python/test_file.py"), 3, 3.0, str(no_filter_xml))
    no_filter_cases = ET.parse(no_filter_xml).findall(".//testcase")
    assert len(no_filter_cases) == 1
    assert no_filter_cases[0].get("name") == "testing/python/test_file.py"


def test_merge_and_report_include_timeout_failure(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    pass_xml = tmp_path / "pass.xml"
    timeout_xml = tmp_path / "timeout.xml"
    merged_xml = tmp_path / "merged.xml"
    _write_pass_xml(pass_xml)
    config = TEST_RUNNER.TestConfig(
        file_path="examples/hanging/test_timeout.py",
        test_filter="test_timeout",
    )
    TEST_RUNNER._write_timeout_xml(config, 600, 600.5, str(timeout_xml))

    assert TEST_RUNNER.merge_junit_xml([str(pass_xml), str(timeout_xml)], str(merged_xml))
    merged_root = ET.parse(merged_xml).getroot()
    merged_suite = merged_root.find("testsuite")
    assert merged_suite is not None
    assert merged_suite.get("tests") == "2"
    assert merged_suite.get("failures") == "1"
    timeout_case = next(tc for tc in merged_root.findall(".//testcase") if tc.find("failure") is not None)
    assert timeout_case.get("classname") == config.file_path
    assert timeout_case.get("file") == config.file_path
    assert timeout_case.find("failure").get("type") == "TimeoutError"

    parsed_cases, stats = REPORTER._parse_xml(str(merged_xml))
    parsed_timeout = next(tc for tc in parsed_cases if tc["status"] == "fail")
    assert stats == {"total": 2, "passed": 1, "failed": 1, "skipped": 0, "time": 600.6}
    assert parsed_timeout["name"] == "examples_hanging_test_timeout_py_test_timeout"
    assert "Test timed out after 600 seconds" in parsed_timeout["message"]
    assert "TimeoutError" in parsed_timeout["message"]

    args = SimpleNamespace(
        title="Timeout report",
        run_number="",
        branch="",
        env_info="",
        docker_image="",
        xml=str(merged_xml),
        job_status="",
        duration="",
        pods="",
    )
    assert REPORTER._report_single_board(args) == 1
    output = capsys.readouterr().out
    assert "examples_hanging_test_timeout_py_test_timeout" in output
    assert "Test timed out after 600 seconds" in output
    assert "TimeoutError" in output


@pytest.mark.parametrize(
    "residual",
    [
        "<?xml version='1.0'?><testsuites><testsuite tests='1' failures='0' errors='0' skipped='0'><testcase classname='old' name='same_case'/></testsuite></testsuites>",
        "<?xml version='1.0'?><testsuites><testsuite>",
    ],
    ids=["parseable", "truncated"],
)
def test_timeout_xml_replaces_residual_without_duplicates(tmp_path: Path, residual: str):
    xml_path = tmp_path / "results_0.xml"
    xml_path.write_text(residual, encoding="utf-8")
    config = TEST_RUNNER.TestConfig("testing/python/test_hang.py", "same_case")

    TEST_RUNNER._write_timeout_xml(config, 8, 8.1, str(xml_path))

    root = ET.parse(xml_path).getroot()
    testcases = root.findall(".//testcase")
    assert len(testcases) == 1
    assert testcases[0].get("classname") == config.file_path
    assert testcases[0].get("name") == config.test_filter
    assert testcases[0].find("failure").get("type") == "TimeoutError"


def test_run_python_test_timeout_keeps_failure_contract(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    class TimeoutProcess:
        pid = 1234
        returncode = None

        def communicate(self, timeout=None):
            if timeout is not None:
                raise subprocess.TimeoutExpired(cmd="pytest", timeout=timeout)
            self.returncode = -9
            return "partial output", ""

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(TEST_RUNNER.subprocess, "Popen", lambda *args, **kwargs: TimeoutProcess())
    monkeypatch.setattr(TEST_RUNNER.os, "killpg", lambda pgid, sig: None)
    config = TEST_RUNNER.TestConfig("testing/python/test_hang.py", "test_hang")

    result = TEST_RUNNER._run_python_test(config, 0, timeout=2)

    assert result.timed_out is True
    assert result.returncode == -9
    assert result.failed is True
    assert result.xml_path == "results_0.xml"
    assert (result.xml_tests, result.xml_failures, result.xml_errors, result.xml_skipped) == (1, 1, 0, 0)
    failure = ET.parse(result.xml_path).find(".//failure")
    assert failure is not None
    assert failure.get("message") == "Test timed out after 2 seconds"

    fail_list = tmp_path / "fail_list.json"
    TEST_RUNNER.dump_fail_list([result], str(fail_list))
    assert json.loads(fail_list.read_text(encoding="utf-8")) == [
        {
            "file_path": config.file_path,
            "test_filter": config.test_filter,
            "extra_args": [],
            "reason": "TIMEOUT",
        }
    ]


def test_merge_preserves_skipped_testcases(tmp_path: Path):
    pass_xml = tmp_path / "pass.xml"
    skip_xml = tmp_path / "skip.xml"
    merged_xml = tmp_path / "merged.xml"
    _write_pass_xml(pass_xml)
    root = ET.Element("testsuites")
    suite = ET.SubElement(root, "testsuite", tests="2", failures="0", errors="0", skipped="1", time="0.100")
    ET.SubElement(suite, "testcase", classname="testing.python.test_ok", name="test_ok")
    skipped_case = ET.SubElement(suite, "testcase", classname="testing.python.test_skip", name="test_skip")
    ET.SubElement(skipped_case, "skipped", message="unsupported")
    ET.ElementTree(root).write(skip_xml, encoding="utf-8", xml_declaration=True)

    assert TEST_RUNNER.merge_junit_xml([str(pass_xml), str(skip_xml)], str(merged_xml))
    merged_suite = ET.parse(merged_xml).find("testsuite")
    assert merged_suite is not None
    assert merged_suite.get("tests") == "3"
    assert merged_suite.get("skipped") == "1"
    assert len(merged_suite.findall("testcase")) == 3
    assert merged_suite.find("testcase/skipped") is not None


def test_dump_skip_list_records_partial_skips(tmp_path: Path):
    output_path = tmp_path / "skip_list.json"
    result = TEST_RUNNER.TestResult(
        TEST_RUNNER.TestConfig("testing/python/test_partial_skip.py", "test_partial_skip"),
        returncode=0,
        xml_tests=2,
        xml_skipped=1,
    )

    TEST_RUNNER.dump_skip_list([result], str(output_path))

    assert json.loads(output_path.read_text(encoding="utf-8")) == [
        {
            "file_path": "testing/python/test_partial_skip.py",
            "test_filter": "test_partial_skip",
            "extra_args": [],
            "reason": "SKIPPED",
        }
    ]


def test_load_skip_missing_file_fails_closed_in_ci(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CI_TEST_PLATFORM", "missing-board")
    with pytest.raises(FileNotFoundError, match="missing-board_skip.json"):
        TEST_RUNNER.load_skip()


def test_load_skip_missing_file_is_optional_without_platform(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("CI_TEST_PLATFORM", raising=False)
    assert TEST_RUNNER.load_skip() == set()


def test_main_returns_failure_when_no_tests_are_collected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "testing/python").mkdir(parents=True)
    monkeypatch.setattr(TEST_RUNNER, "scan_cases", lambda target: ([], []))
    monkeypatch.setattr(sys, "argv", ["test_tilelang.py"])
    assert TEST_RUNNER.main() == 1


def test_reorder_aiu_loads_is_not_collect_ignored():
    assert "testing/python/transform/test_tilelang_transform_reorder_aiu_loads.py" not in TEST_RUNNER.COLLECT_IGNORE_PATHS


def test_board_skip_matches_exact_nodes_in_one_pytest_session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("CI_TEST_PLATFORM", raising=False)
    (tmp_path / "examples/gemm").mkdir(parents=True)
    (tmp_path / "examples/pytest.ini").write_text("[pytest]\n", encoding="utf-8")
    path = "examples/gemm/test_example.py"
    (tmp_path / path).write_text(
        "import pytest\n"
        "def test_gemm(): assert False, 'board skip'\n"
        "def test_gemm_autotune(): pass\n"
        "def test_gemm_intrinsics(): pass\n"
        "@pytest.mark.parametrize('p', [1, 10])\n"
        "def test_p(p): assert p == 10\n"
        "class TestExcluded:\n"
        "    def test_named(self): assert False, 'board skip'\n"
        "class TestOther:\n"
        "    def test_named(self): assert False, 'real failure'\n"
        "    @pytest.mark.skip(reason='unsupported')\n"
        "    def test_skipped(self): pass\n",
        encoding="utf-8",
    )
    empty_path = "examples/gemm/test_all_board_skipped.py"
    (tmp_path / empty_path).write_text("def test_excluded(): assert False\n", encoding="utf-8")
    plain_path = "examples/gemm/test_plain.py"
    (tmp_path / plain_path).write_text("def test_whole_file(): pass\n", encoding="utf-8")
    collected, errors = TEST_RUNNER.collect_tests(("examples/gemm", "examples"))
    assert not errors
    skip_set = {(path, node) for node in ("test_gemm", "test_p[1]", "TestExcluded::test_named")}
    skip_set.add((empty_path, "test_excluded"))
    skip_set.add((plain_path, "test_whole"))  # 不匹配的前缀不应改动整文件选择。
    configs = {config.file_path: config for config in TEST_RUNNER._group_tests_by_file(collected, skip_set)}
    assert configs.keys() == {path, plain_path}
    assert configs[path].has_board_skips
    assert not configs[plain_path].has_board_skips
    assert TEST_RUNNER._run_python_test(configs[plain_path], 0, timeout=30).passed

    result = TEST_RUNNER._run_python_test(configs[path], 1, timeout=30)
    assert result.failed
    assert not result.session_failure
    assert (result.xml_tests, result.xml_failures, result.xml_errors, result.xml_skipped) == (5, 1, 0, 1)
    cases = ET.parse(result.xml_path).findall(".//testcase")
    assert {case.get("name") for case in cases} == {
        "test_gemm_autotune",
        "test_gemm_intrinsics",
        "test_p[10]",
        "test_named",
        "test_skipped",
    }
    TEST_RUNNER.dump_fail_list([result])
    TEST_RUNNER.dump_skip_list([result])
    assert json.loads(Path("fail_list.json").read_text(encoding="utf-8")) == [
        {"file_path": path, "test_filter": "TestOther::test_named", "extra_args": [], "reason": "FAIL"},
    ]
    assert json.loads(Path("skip_list.json").read_text(encoding="utf-8")) == [
        {"file_path": path, "test_filter": "TestOther::test_skipped", "extra_args": [], "reason": "SKIPPED"},
    ]


@pytest.mark.parametrize(
    ("returncode", "xml_tests", "xml_skipped", "status"),
    [
        (0, 2, 0, "PASS"),
        (0, 2, 1, "PASS"),
        (0, 2, 2, "SKIP"),
        (5, 2, 2, "SKIP"),
        (2, 2, 1, "FAIL"),
        (2, 2, 2, "FAIL"),
        (5, 1, 1, "FAIL"),
        (5, 0, 0, "FAIL"),
        (0, 0, 0, "FAIL"),
    ],
)
def test_session_status_requires_complete_report(returncode, xml_tests, xml_skipped, status):
    config = TEST_RUNNER.TestConfig("test_file.py", collected_filters=["test_a", "test_b"])
    result = TEST_RUNNER.TestResult(config, returncode=returncode, xml_tests=xml_tests, xml_skipped=xml_skipped)
    assert result.status_label == status
    assert result.failed is (status == "FAIL")


def test_failed_session_without_xml_is_visible_in_merged_report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)
    _write_pass_xml(Path("results_0.xml"))  # 上轮产物不能掩盖本轮没有报告的失败。
    process = SimpleNamespace(returncode=-11, communicate=lambda **kwargs: ("", "crashed"))
    monkeypatch.setattr(TEST_RUNNER.subprocess, "Popen", lambda *args, **kwargs: process)
    config = TEST_RUNNER.TestConfig("test_crash.py", collected_filters=["test_crash"])
    result = TEST_RUNNER._run_python_test(config, 0)
    assert result.failed and result.failure_count == 1
    assert TEST_RUNNER.merge_junit_xml([result.xml_path], "merged.xml")
    assert TEST_RUNNER.parse_junit_xml_counts("merged.xml") == (1, 0, 1, 0)
    assert ET.parse("merged.xml").find(".//error").text.strip() == "crashed"
    TEST_RUNNER.dump_fail_list([result])
    assert json.loads(Path("fail_list.json").read_text(encoding="utf-8"))[0]["reason"] == "SESSION_FAIL_NO_XML"


def test_runtime_all_skipped_with_conftest_exit_5(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("CI_TEST_PLATFORM", raising=False)
    (tmp_path / "conftest.py").write_text(
        "import pytest\n"
        "def pytest_terminal_summary(terminalreporter):\n"
        "    if terminalreporter.stats.get('skipped'):\n"
        "        pytest.exit('No tests were collected.', returncode=5)\n",
        encoding="utf-8",
    )
    (tmp_path / "test_skips.py").write_text(
        "import pytest\npytestmark = pytest.mark.skip(reason='CUDA not available')\ndef test_one(): pass\ndef test_two(): pass\n",
        encoding="utf-8",
    )
    config = TEST_RUNNER.TestConfig("test_skips.py", collected_filters=["test_one", "test_two"])
    result = TEST_RUNNER._run_python_test(config, 0, timeout=30)
    assert result.returncode == 5
    assert result.skipped and not result.failed
    assert result.skipped_node_names == ["test_one", "test_two"]


def test_case_timeout_does_not_stop_next_case(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    if not TEST_RUNNER._HAS_PYTEST_TIMEOUT:
        pytest.skip("需要 pytest-timeout")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(TEST_RUNNER, "TEST_TIMEOUT_SECONDS", 1)
    (tmp_path / "test_timeouts.py").write_text(
        "import time\ndef test_hang(): time.sleep(10)\ndef test_after_hang(): pass\n",
        encoding="utf-8",
    )
    config = TEST_RUNNER.TestConfig("test_timeouts.py", collected_filters=["test_hang", "test_after_hang"])
    result = TEST_RUNNER._run_python_test(config, 0, timeout=30)
    assert result.failed and not result.timed_out
    assert result.failed_node_names == [("test_hang", "FAIL")]
    assert (result.xml_tests, result.xml_failures, result.xml_errors, result.xml_skipped) == (2, 1, 0, 0)
