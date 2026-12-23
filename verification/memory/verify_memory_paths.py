"""Verify memory directory preparation without servers, workers, or databases."""

from __future__ import annotations

import importlib
import os
import sys
import tempfile
import unittest
from contextlib import chdir
from pathlib import Path
from unittest.mock import Mock, patch

from click.testing import CliRunner

from AgentCrew.modules.memory import chroma_service, engine_selection
from AgentCrew.modules.memory.engine_selection import MemoryEngineError


class MemoryPathChecks(unittest.TestCase):
    def setUp(self):
        self.environment = patch.dict(os.environ)
        self.environment.start()
        self.addCleanup(self.environment.stop)
        os.environ.pop("MEMORYDB_PATH", None)
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.worker = Mock()

        def make_worker(**_kwargs):
            path = os.environ.get("MEMORYDB_PATH", chroma_service.MEMORY_DB_PATH)
            self.assertTrue(Path(path).is_dir())
            return self.worker

        self.worker_factory = self.enterContext(
            patch.object(chroma_service, "MemoryWorker", side_effect=make_worker)
        )
        self.enterContext(patch.object(chroma_service, "ChromaMemoryPersistence"))
        self.enterContext(patch.object(chroma_service, "logger"))
        self.enterContext(patch.object(Path, "home", return_value=self.root / "home"))

    def chroma(self):
        service = chroma_service.ChromaMemoryService()
        self.addCleanup(service.shutdown)
        return service

    def sqlite(self):
        destination = engine_selection.sqlite_store_path()
        prepared = engine_selection.ensure_sqlite_store(
            destination,
            engine_selection.chroma_source_path(),
            engine_selection.sqlite_migration_work_path(),
        )
        self.assertEqual(prepared, destination.resolve())
        self.assertTrue(prepared.parent.is_dir())
        self.assertFalse(prepared.exists())
        return prepared

    def test_default_directory_is_created_before_chroma_worker(self):
        with chdir(self.root):
            service = self.chroma()
            self.assertEqual(service.db_path, "./memory_db")
            self.assertTrue((self.root / "memory_db").is_dir())
        self.worker.start.assert_called_once_with()

    def test_bare_relative_directory_is_created(self):
        os.environ["MEMORYDB_PATH"] = "memory_db"
        with chdir(self.root):
            self.assertEqual(self.chroma().db_path, "memory_db")
            self.assertTrue((self.root / "memory_db").is_dir())

    def test_nested_directory_is_created_recursively(self):
        path = self.root / "workspace" / ".agentcrew" / "memorydb"
        os.environ["MEMORYDB_PATH"] = str(path)
        self.assertFalse(path.exists())
        self.assertEqual(self.chroma().db_path, str(path))
        self.assertTrue(path.is_dir())

    def test_existing_directory_and_files_are_preserved(self):
        path = self.root / "memory"
        path.mkdir()
        marker = path / "synthetic.txt"
        marker.write_text("synthetic fixture", encoding="utf-8")
        os.environ["MEMORYDB_PATH"] = str(path)
        self.chroma()
        self.chroma()
        self.assertEqual(marker.read_text(encoding="utf-8"), "synthetic fixture")

    def test_file_at_chroma_root_raises_before_worker_start(self):
        path = self.root / "memory"
        path.write_text("synthetic fixture", encoding="utf-8")
        os.environ["MEMORYDB_PATH"] = str(path)
        with self.assertRaises(FileExistsError):
            self.chroma()
        self.worker_factory.assert_not_called()
        self.assertEqual(path.read_text(encoding="utf-8"), "synthetic fixture")

    def test_file_in_parent_path_raises_before_worker_start(self):
        path = self.root / "not-a-directory"
        path.write_text("synthetic fixture", encoding="utf-8")
        os.environ["MEMORYDB_PATH"] = str(path / "memory")
        with self.assertRaises(NotADirectoryError):
            self.chroma()
        self.worker_factory.assert_not_called()

    def test_chroma_permission_error_is_not_suppressed(self):
        os.environ["MEMORYDB_PATH"] = str(self.root / "denied" / "memory")
        error = PermissionError("synthetic denied directory")
        with (
            patch.object(chroma_service.os, "makedirs", side_effect=error),
            self.assertRaises(PermissionError) as caught,
        ):
            self.chroma()
        self.assertIs(caught.exception, error)
        self.worker_factory.assert_not_called()

    def test_sqlite_startup_prepares_nested_and_bare_roots(self):
        for root in ("memory_db", "workspace/.agentcrew/memorydb"):
            with self.subTest(root=root), chdir(self.root):
                os.environ["MEMORYDB_PATH"] = root
                self.sqlite()
        self.worker_factory.assert_not_called()

    def test_sqlite_file_collision_has_actionable_error(self):
        path = self.root / "memory"
        path.write_text("synthetic fixture", encoding="utf-8")
        os.environ["MEMORYDB_PATH"] = str(path)
        with self.assertRaisesRegex(MemoryEngineError, "Unable to prepare memory directory"):
            self.sqlite()
        self.assertEqual(path.read_text(encoding="utf-8"), "synthetic fixture")

    def test_sqlite_permission_error_has_actionable_error(self):
        os.environ["MEMORYDB_PATH"] = str(self.root / "denied" / "memory")
        with (
            patch.object(Path, "mkdir", side_effect=PermissionError("synthetic denied")),
            self.assertRaisesRegex(MemoryEngineError, "MEMORYDB_PATH") as caught,
        ):
            self.sqlite()
        self.assertIsInstance(caught.exception.__cause__, PermissionError)

    def test_a2a_memory_path_option_prepares_root_for_both_engines(self):
        for module_name in ("AgentCrew.main", "AgentCrew.main_docker"):
            with (
                patch.object(sys, "unraisablehook", sys.unraisablehook),
                patch("socket.has_ipv6", False),
            ):
                app_module = importlib.import_module("AgentCrew.app")
                command = importlib.import_module(module_name).a2a_server
            for engine in ("chroma", "sqlite"):
                for inline in (False, True):
                    with self.subTest(module=module_name, engine=engine, inline=inline):
                        name = module_name.rsplit(".", 1)[1]
                        path = self.root / name / engine / str(inline) / "memory"
                        os.environ["MEMORYDB_PATH"] = str(self.root / "not-selected")
                        created = []
                        application = Mock()

                        def run_server(
                            expected_path=path, selected_engine=engine, captured=created, **kwargs
                        ):
                            self.assertEqual(kwargs["memory_path"], str(expected_path))
                            self.assertEqual(os.environ["MEMORYDB_PATH"], str(expected_path))
                            captured.append(
                                self.chroma() if selected_engine == "chroma" else self.sqlite()
                            )

                        application.run_server.side_effect = run_server
                        arguments = (
                            [f"--memory-path={path}"]
                            if inline
                            else ["--memory-path", str(path)]
                        )
                        with patch.object(
                            app_module, "AgentCrewApplication", return_value=application
                        ):
                            result = CliRunner().invoke(command, arguments)
                        self.assertEqual(result.exit_code, 0, repr(result.exception))
                        application.run_server.assert_called_once()
                        self.assertEqual(len(created), 1)
                        self.assertTrue(path.is_dir())
                        self.assertFalse((self.root / "not-selected").exists())


if __name__ == "__main__":
    unittest.main()
