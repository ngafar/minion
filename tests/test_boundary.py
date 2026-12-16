from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

import minion.boundary as boundary_module
from minion.boundary import Boundary, BoundaryError, resolve_package_read


class BoundaryTests(unittest.TestCase):
    def test_read_stays_inside_workspace_and_missing_file_is_a_path(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            outside = root.parent / f"{root.name}-out.txt"
            outside.write_text("keep")
            try:
                boundary = Boundary.create(root)
                missing = boundary.resolve_read("missing.txt")
                self.assertEqual(missing, root / "missing.txt")
                with self.assertRaises(BoundaryError):
                    boundary.resolve_read(str(outside))
                with self.assertRaises(BoundaryError):
                    boundary.resolve_read("../" + outside.name)
            finally:
                outside.unlink(missing_ok=True)

    def test_write_refuses_protected_symlink_and_hardlink(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            parent = Path(raw)
            root = parent / "work"
            root.mkdir()
            protected = root / "prot"
            protected.mkdir()
            secret = protected / "a.txt"
            secret.write_text("safe")
            outside = parent / "out.txt"
            outside.write_text("keep")
            link = root / "link.txt"
            link.symlink_to(outside)
            hard = root / "hard.txt"
            os.link(secret, hard)
            boundary = Boundary.create(root, (protected,))
            with self.assertRaises(BoundaryError):
                boundary.resolve_write("prot/a.txt")
            with self.assertRaises(BoundaryError):
                boundary.resolve_write("link.txt")
            with self.assertRaises(BoundaryError):
                boundary.resolve_write("hard.txt")
            self.assertEqual(secret.read_text(), "safe")
            self.assertEqual(outside.read_text(), "keep")

    def test_exec_preflight_refuses_a_hardlink(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            parent = Path(raw)
            root = parent / "work"
            root.mkdir()
            outside = parent / "out.txt"
            outside.write_text("keep")
            os.link(outside, root / "alias.txt")
            boundary = Boundary.create(root)
            with self.assertRaises(BoundaryError):
                boundary.assert_exec_safe()
            self.assertEqual(outside.read_text(), "keep")

    def test_protected_path_must_exist_inside_the_workspace(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            parent = Path(raw)
            root = parent / "work"
            root.mkdir()
            missing = root / "nope"
            outside = parent / "out"
            outside.mkdir()
            with self.assertRaises(BoundaryError):
                Boundary.create(root, (missing,))
            with self.assertRaises(BoundaryError):
                Boundary.create(root, (outside,))

    def test_runtime_package_is_protected_when_it_sits_in_the_workspace(self) -> None:
        package = Path(__file__).resolve().parents[1] / "src" / "minion"
        source = package / "boundary.py"
        original = source.read_bytes()
        boundary = Boundary.create(package.parent.parent)
        with self.assertRaises(BoundaryError):
            boundary.resolve_write(str(source))
        self.assertEqual(source.read_bytes(), original)
        self.assertIn(package, boundary.protected)

    def test_package_read_stays_inside_the_package_root(self) -> None:
        self.assertEqual(resolve_package_read("boundary.py"), Path(boundary_module.__file__).resolve())
        with tempfile.TemporaryDirectory() as raw:
            parent = Path(raw)
            root = parent / "pkg"
            root.mkdir()
            inside = root / "loop.py"
            inside.write_text("def run(\n")
            outside = parent / "pyproject.toml"
            outside.write_text("[project]\n")
            link = root / "leak.toml"
            link.symlink_to(outside)
            self.assertEqual(resolve_package_read("loop.py", root), inside.resolve())
            self.assertEqual(resolve_package_read(str(inside), root), inside.resolve())
            self.assertEqual(resolve_package_read(".", root), root.resolve())
            with self.assertRaises(BoundaryError) as escaped:
                resolve_package_read("../" + outside.name, root)
            self.assertIn("outside the package", str(escaped.exception))
            with self.assertRaises(BoundaryError) as leaked:
                resolve_package_read("leak.toml", root)
            self.assertIn("outside the package", str(leaked.exception))
            self.assertNotIn("[project]", str(leaked.exception))


if __name__ == "__main__":
    unittest.main()
