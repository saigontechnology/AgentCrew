"""Bounded offline parser, Click entrypoint and configured Loguru checks.

Provision the representative grammars separately and set
AGENTCREW_VERIFY_GRAMMAR_CACHE to that cache base. No test downloads from HTTP.
"""

import json
import os
import shutil
import socket
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest
import tree_sitter_language_pack as pack

from AgentCrew.modules.code_analysis import tree_sitter_runtime as runtime_code
from AgentCrew.modules.code_analysis.service import CodeAnalysisService
from AgentCrew.modules.code_analysis.symbol_lookup_service import SymbolLookupService
from AgentCrew.modules.file_editing.tree_sitter_checker import TreeSitterChecker

ROOT = Path(__file__).resolve().parents[2]
SAMPLES = [
    (
        "python",
        "py",
        "class Café:\n    def method(self):\n        return 1\n",
        "def broken(:\n",
    ),
    ("javascript", "js", 'function greet() { return "héllo"; }\n', "const x = ;"),
    ("typescript", "ts", "interface User { name: string }\n", "const x: = ;"),
    ("tsx", "tsx", "const View = () => <div>Hello</div>;\n", "const x = ;"),
    ("bash", "sh", 'greet() { echo "héllo"; }\n', "if then fi"),
    ("csharp", "cs", "class User { public int Id() { return 1; } }\n", "class {"),
    ("java", "java", "class User { int id() { return 1; } }\n", "class {"),
    ("rust", "rs", "fn greet() -> i32 { 1 }\n", "fn greet( {"),
    (
        "go",
        "go",
        "package main\nfunc greet() int { return 1 }\n",
        "package main\nfunc ( {",
    ),
    ("json", "json", '{"hello":"world"}\n', '{"hello":}'),
    ("yaml", "yaml", "hello: world\n", "hello: [unterminated"),
]


@pytest.fixture(scope="module")
def grammar_cache(tmp_path_factory):
    base = os.environ.get("AGENTCREW_VERIFY_GRAMMAR_CACHE")
    if not base:
        pytest.fail(
            "Set AGENTCREW_VERIFY_GRAMMAR_CACHE to separately provisioned 1.28.0 grammars"
        )
    source = Path(base) / "tree-sitter-language-pack" / "v1.28.0"
    target = tmp_path_factory.mktemp("grammar-cache")
    shutil.copytree(source / "libs", target / "tree-sitter-language-pack/v1.28.0/libs")
    manifest = json.loads((source / "manifest.json").read_text())
    for platform in manifest["platforms"].values():
        platform["url"] = (target / "never-download.tar.zst").as_uri()
    (target / "tree-sitter-language-pack/v1.28.0/manifest.json").write_text(
        json.dumps(manifest)
    )
    return target


@pytest.fixture
def runtime(grammar_cache, monkeypatch):
    monkeypatch.setenv(
        "TREE_SITTER_LANGUAGE_PACK_MANIFEST_URL",
        (grammar_cache / "missing-manifest.json").as_uri(),
    )
    pack.configure(pack.PackConfig(cache_dir=str(grammar_cache)))
    monkeypatch.setattr(runtime_code.TreeSitterRuntime, "_instance", None)
    guard = Mock(side_effect=AssertionError("No Python network"))
    monkeypatch.setattr(socket.socket, "connect", guard)
    instance = runtime_code.TreeSitterRuntime.get_instance()
    yield instance
    guard.assert_not_called()


@pytest.mark.parametrize("language,extension,valid,invalid", SAMPLES)
def test_real_parser_checker_and_cached_lookup(
    runtime, language, extension, valid, invalid
):
    assert runtime.is_in_manifest(language) and runtime.is_downloaded(language)
    parser = runtime.get_parser(language)
    assert parser is runtime.get_parser(language.upper())
    assert runtime.get_language(language) is runtime.get_language(language)
    assert not parser.parse(valid.encode()).root_node.has_error
    assert parser.parse(invalid.encode()).root_node.has_error
    checker = TreeSitterChecker()
    good = checker.check_syntax("example." + extension, valid)
    bad = checker.check_syntax("example." + extension, invalid)
    assert good.is_valid and good.parse_tree_available
    assert not bad.is_valid and bad.errors and bad.parse_tree_available
    assert language == good.language == bad.language
    assert runtime.detect_language_for_file("example." + extension.upper()) == language


@pytest.mark.parametrize("alias,resolved", runtime_code.ALIAS_TO_PACK.items())
def test_aliases_use_single_runtime_cache(runtime, monkeypatch, alias, resolved):
    sentinel = object()
    getter = Mock(return_value=sentinel)
    monkeypatch.setattr(runtime_code, "get_parser", getter)
    assert runtime.get_parser(" " + alias.upper() + " ") is sentinel
    assert runtime.get_parser(resolved) is sentinel
    getter.assert_called_once_with(resolved)


def test_manifest_prewarm_and_exception_contract(runtime, monkeypatch):
    assert len(runtime.get_manifest_languages()) == 371
    assert set(runtime_code.EXTENSION_TO_LANGUAGE.values()) <= set(
        runtime.get_manifest_languages()
    )
    assert runtime.prewarm(["python", "javascript"]) == 2
    assert runtime.prewarm(["not-a-real-language"]) == 0
    assert "python" in runtime.get_available_languages()
    failure = pack.DownloadError("offline unavailable")
    downloader = Mock(side_effect=failure)
    monkeypatch.setattr(runtime_code, "download", downloader)
    with pytest.raises(pack.Error) as caught:
        runtime.prewarm(["python"])
    assert caught.value is failure
    monkeypatch.setattr(runtime_code, "manifest_languages", Mock(side_effect=failure))
    with pytest.raises(pack.Error):
        runtime_code.TreeSitterRuntime().get_manifest_languages()
    getter = Mock(side_effect=failure)
    monkeypatch.setattr(runtime_code, "get_parser", getter)
    runtime._parser_cache.clear()
    result = TreeSitterChecker().check_syntax("test.py", "value = 1")
    assert result.is_valid and not result.parse_tree_available


def test_code_analysis_and_symbol_lookup_real_grammars(runtime, tmp_path):
    source = tmp_path / "example.py"
    source.write_text(
        'class Example:\n    def greet(self):\n        return "héllo"\n\nitem = Example()\nitem.greet()\n'
    )
    analysis = CodeAnalysisService()._analyze_file(str(source))
    assert analysis and "error" not in analysis
    assert "Example" in json.dumps(analysis) and "greet" in json.dumps(analysis)
    service = SymbolLookupService()
    assert service.find_definitions("Example", str(source))["matches"]
    assert service.find_references("Example", str(source))["matches"]
    assert service.find_definitions("greet", str(source))["matches"]
    assert service.find_references("greet", str(source))["matches"]


@pytest.mark.parametrize("language", ["bash", "powershell", "javascript"])
def test_skill_validator_real_grammar_and_typed_failure(runtime, monkeypatch, language):
    from AgentCrew.modules.skills.validators import SCRIPT_VALIDATORS, validate_script

    valid = {
        "bash": "echo hello\n",
        "powershell": 'Write-Output "hello"\n',
        "javascript": 'console.log("hello");\n',
    }
    invalid = {
        "bash": "if then fi",
        "powershell": "function broken {",
        "javascript": "const x = ;",
    }
    path = "scripts/check" + SCRIPT_VALIDATORS[language].extensions[0]
    assert validate_script(path, language, valid[language])["status"] == "passed"
    with pytest.raises(ValueError, match="syntax validation failed"):
        validate_script(path, language, invalid[language])
    monkeypatch.setattr(
        runtime, "get_language", Mock(side_effect=pack.DownloadError("offline grammar"))
    )
    with pytest.raises(ValueError, match="validator unavailable.*offline grammar"):
        validate_script(path, language, valid[language])


def native_probe(code, tmp_path, *, manifest=None):
    env = {
        **os.environ,
        "PYTHON_DOTENV_DISABLED": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "HOME": str(tmp_path),
        "XDG_CACHE_HOME": str(tmp_path / "cache"),
        "TREE_SITTER_LANGUAGE_PACK_CACHE_DIR": str(tmp_path / "grammars"),
        "TREE_SITTER_LANGUAGE_PACK_MANIFEST_URL": (
            manifest or tmp_path / "missing.json"
        ).as_uri(),
    }
    result = subprocess.run(
        [sys.executable, "-B", "-c", code],
        cwd=tmp_path,
        env=env,
        text=True,
        capture_output=True,
        timeout=20,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout


@pytest.mark.parametrize(
    "operation",
    ["manifest_languages()", "download(['python'])", "get_parser('python')"],
)
def test_cold_cache_failure_is_typed_bounded_and_local(tmp_path, operation):
    code = f"""
from tree_sitter_language_pack import Error, DownloadError, {operation.split("(")[0]}
try:
    {operation}
except Error as error:
    assert isinstance(error, DownloadError)
    assert not isinstance(error, RuntimeError)
    print(type(error).__name__)
else:
    raise AssertionError('Missing local manifest must fail')
"""
    assert native_probe(code, tmp_path).strip() == "DownloadError"


def test_cold_cache_download_uses_local_checked_bundle(tmp_path):
    base = (
        Path(os.environ["AGENTCREW_VERIFY_GRAMMAR_CACHE"])
        / "tree-sitter-language-pack/v1.28.0"
    )
    manifest = json.loads((base / "manifest.json").read_text())
    bundles = list((base / "bundles").glob("*.tar.zst"))
    assert len(bundles) == 1
    manifest["platforms"]["linux-x86_64"]["url"] = bundles[0].as_uri()
    local_manifest = tmp_path / "manifest.json"
    local_manifest.write_text(json.dumps(manifest))
    code = """
from tree_sitter_language_pack import download, downloaded_languages, get_parser
assert 'python' not in downloaded_languages()
assert download(['python']) == 1
assert 'python' in downloaded_languages()
assert not get_parser('python').parse(b'value = 1').root_node.has_error
assert download(['python']) == 1
print('local bundle verified')
"""
    assert (
        native_probe(code, tmp_path, manifest=local_manifest).strip()
        == "local bundle verified"
    )


@pytest.mark.parametrize("entrypoint", ["AgentCrew.main", "AgentCrew.main_docker"])
@pytest.mark.parametrize(
    "args,exit_code,expected",
    [
        (["--help"], 0, "Commands:"),
        (["chat", "--help"], 0, "--provider"),
        (["job", "--help"], 0, "TASK"),
        (["acp", "--help"], 0, "--model-id"),
        (["a2a-server", "--help"], 0, "--port"),
        (["a2a-server", "--port", "not-a-number"], 2, "--port"),
        (["a2a-server", "--store-type", "not-a-choice"], 2, "Invalid value"),
        (["chat", "--unknown-option"], 2, "No such option"),
        (["job"], 2, "Missing argument"),
    ],
)
def test_real_cli_help_and_errors_do_not_start_application(
    tmp_path, entrypoint, args, exit_code, expected
):
    code = f"""
import importlib, socket, sys
from unittest.mock import Mock
from click.testing import CliRunner
from loguru import logger
socket.socket.connect = Mock(side_effect=AssertionError('No network'))
class NoApp:
    def find_spec(self, fullname, *args):
        if fullname == 'AgentCrew.app':
            raise AssertionError('Application must not initialize')
sys.meta_path.insert(0, NoApp())
module = importlib.import_module({entrypoint!r})
logger.remove = Mock()
logger.add = Mock()
result = CliRunner().invoke(module.cli, {args!r})
assert result.exit_code == {exit_code}, (result.output, result.exception)
assert {expected!r} in result.output, result.output
socket.socket.connect.assert_not_called()
print('cli checked')
"""
    assert native_probe(code, tmp_path).strip() == "cli checked"


@pytest.mark.parametrize("entrypoint", ["AgentCrew.main", "AgentCrew.main_docker"])
def test_production_version_entrypoint_does_not_initialize_app(tmp_path, entrypoint):
    code = f"""
import importlib, sys
from unittest.mock import Mock
from click.testing import CliRunner
from loguru import logger
module = importlib.import_module({entrypoint!r})
module.cli = Mock(side_effect=AssertionError('No CLI startup'))
sys.argv = ['agentcrew', '--version']
try:
    module.cli_prod()
except SystemExit as error:
    assert error.code == 0
else:
    raise AssertionError('Expected early version exit')
module.cli.assert_not_called()
"""
    assert "AgentCrew version:" in native_probe(code, tmp_path)


@pytest.mark.parametrize(
    "entrypoint,production",
    [
        ("AgentCrew.main", False),
        ("AgentCrew.main", True),
        ("AgentCrew.main_docker", True),
    ],
)
def test_actual_configured_loguru_sinks_context_exceptions_and_shutdown(
    tmp_path, entrypoint, production
):
    code = f"""
import importlib, os
from pathlib import Path
from loguru import logger
module = importlib.import_module({entrypoint!r})
os.environ['AGENTCREW_ENV'] = {"production" if production else "development"!r}
os.environ['AGENTCREW_LOG_LEVEL'] = 'DEBUG'
os.environ['AGENTCREW_LOG_PATH'] = str(Path.cwd() / 'logs')
module.cli.callback()
assert len(logger._core.handlers) == 1
logger.bind(verification='synthetic').info('sink marker {{}}', 'héllo')
records = []
extra_sink = logger.add(lambda message: records.append(message.record), format='{{extra[verification]}}:{{message}}', catch=False)
with logger.contextualize(verification='context marker'):
    try:
        raise ValueError('synthetic error')
    except ValueError:
        logger.exception('exception marker')
logger.complete()
logger.remove(extra_sink)
logger.remove()
assert records[0]['extra']['verification'] == 'context marker'
assert records[0]['exception'].type is ValueError
if {production and entrypoint == "AgentCrew.main"!r}:
    logs = list(Path('logs').glob('*.log'))
    assert len(logs) == 1
    text = logs[0].read_text()
    assert 'sink marker héllo' in text and 'exception marker' in text
    assert 'ValueError: synthetic error' in text
print('logging checked')
"""
    assert native_probe(code, tmp_path).strip() == "logging checked"


def test_file_editing_write_and_replace_keep_syntax_reporting(runtime, tmp_path):
    from AgentCrew.modules.file_editing.safety_validator import SafetyConfig
    from AgentCrew.modules.file_editing.service import FileEditingService

    service = FileEditingService(
        SafetyConfig(allowed_paths=[str(tmp_path / "*")], create_backups=False)
    )
    path = tmp_path / "example.py"
    good = service.write_or_edit_file(str(path), "value = 1\n")
    assert good["status"] == "success" and good["syntax_check"]["is_valid"]
    replacement = "<<<<<<< SEARCH\nvalue = 1\n=======\nvalue = 2\n>>>>>>> REPLACE"
    replaced = service.write_or_edit_file(
        str(path), replacement, is_search_replace=True
    )
    assert replaced["status"] == "success" and path.read_text() == "value = 2\n"
    bad = service.write_or_edit_file(str(path), "def broken(:\n")
    assert bad["status"] == "success" and not bad["syntax_check"]["is_valid"]
    assert bad["syntax_check"]["warnings"]
