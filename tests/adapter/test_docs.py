"""The pages for readers agree with the files they describe, and the example agent hands in valid answers.

    python -m unittest discover -s tests/adapter

The example agent needs harbor, numpy, pillow and opencv. No Docker, no network, no model.
"""

import asyncio
import csv
import importlib.util
import json
import pathlib
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import types
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tests/adapter"), str(ROOT / "src"), str(ROOT / "src/code_vision/specialists")]
PAGES = (
    [ROOT / p for p in ("README.md", "CONTRIBUTING.md", "adapter/README.md")]
    + sorted((ROOT / "docs").glob("*.md"))
    + sorted((ROOT / "results").glob("*.md"))
)
ROWS = {
    "Segmentation": "Segmentation",
    "Point tracking": "Point tracking",
    "Metric depth": "Depth",
    "Camera trajectory": "Camera path",
    "Moment retrieval": "Moment retrieval",
    "Repetition counting": "Repetition count",
    "Single-object tracking": "Single object",
    "Multi-object tracking": "Multiple objects",
    "Optical flow": "Optical flow",
}


def anchors(page):
    text = re.sub(r"```.*?```", "", page.read_text(encoding="utf-8"), flags=re.S)
    return {re.sub(r"[^\w\- ]", "", h.lower()).strip().replace(" ", "-") for h in re.findall(r"^#+ (.+)$", text, re.M)}


class Pages(unittest.TestCase):
    def test_links_lead_somewhere(self):
        for page in PAGES:
            text = page.read_text(encoding="utf-8")
            for link in re.findall(r"\]\(([^)\s]+)\)", text) + re.findall(r'(?:href|src|srcset)="([^"]+)"', text):
                if link.startswith(("http://", "https://", "mailto:")):
                    continue
                path, _, anchor = link.partition("#")
                target = (page.parent / path).resolve() if path else page
                with self.subTest(page=page.name, link=link):
                    self.assertTrue(target.exists())
                    if anchor and target.suffix == ".md":
                        self.assertIn(anchor, anchors(target))

    @staticmethod
    def published(name):
        with open(ROOT / f"results/tables/{name}.csv", encoding="utf-8") as stream:
            return {r["task"]: r for r in csv.DictReader(stream) if r["split"] == "All"}

    def test_table_of_the_readme_is_the_result_file(self):
        text, rows = (ROOT / "README.md").read_text(encoding="utf-8"), self.published("completed")
        shown = {
            m[0]: m[1:]
            for m in re.findall(r"^\| ([^|]+?) \| (\d+) \| [^|]*([↑↓]) \| ([\d.*]+) \| ([\d.*]+) \|", text, re.M)
        }
        self.assertEqual(set(shown), set(ROWS))
        for name, (inputs, arrow, agent, specialist) in shown.items():
            row = rows[ROWS[name]]
            a, s, up = float(row["agent"]), float(row["specialist"]), row["direction"] == "up"
            with self.subTest(task=name):
                self.assertEqual((inputs, arrow), (row["n"], "↑" if up else "↓"))
                self.assertEqual(
                    (agent, specialist), (f"**{a:.3f}**", f"{s:.3f}") if (a > s) == up else (f"{a:.3f}", f"**{s:.3f}**")
                )

    def test_first_attempts_are_the_result_file(self):
        """The README links to this table and says that the agent leads in the same tasks as in its own."""
        text, first, completed = (
            (ROOT / "results/RESULTS.md").read_text(encoding="utf-8"),
            self.published("first-attempts"),
            self.published("completed"),
        )
        section = text.split("\n## First attempts\n")[1].split("\n## ")[0]
        shown = {
            m[0]: m[1:]
            for m in re.findall(r"^\| ([^|]+?) \| (\d+) \| [^|]*([↑↓]) \| ([\d.]+) \| ([\d.]+) \|", section, re.M)
        }
        self.assertEqual(
            shown,
            {
                task: (
                    r["n"],
                    "↑" if r["direction"] == "up" else "↓",
                    f"{float(r['agent']):.4f}",
                    f"{float(r['specialist']):.4f}",
                )
                for task, r in first.items()
            },
        )
        leads = [
            {
                task
                for task, r in rows.items()
                if (float(r["agent"]) > float(r["specialist"])) == (r["direction"] == "up")
            }
            for rows in (first, completed)
        ]
        self.assertEqual(*leads)
        self.assertEqual(len(leads[0]), 5)

    def test_authors_have_one_order(self):
        cited = re.search(r"author = \{(.+)\}", (ROOT / "README.md").read_text(encoding="utf-8"))[1].split(" and ")
        file = re.findall(
            r'given-names: "(.+)"\n    family-names: "(.+)"', (ROOT / "CITATION.cff").read_text(encoding="utf-8")
        )
        self.assertEqual(cited, [f"{family}, {given}" for given, family in file])
        self.assertEqual(len(cited), 21)

    def test_commands_name_existing_files(self):
        for page in PAGES:
            text = page.read_text(encoding="utf-8")
            for name in re.findall(r"(?:\$CV|v1\.0/configs|-c configs)/(\w+\.yaml)", text):
                self.assertTrue((ROOT / "configs" / name).is_file(), (page.name, name))
            for tag, name in re.findall(
                r"raw\.githubusercontent\.com/hokindeng/code-vision-bench/([\w.]+)(?:/([\w./]+))?", text
            ):
                self.assertEqual(tag, "main", page.name)  # v1.0 has these files in other places
                self.assertTrue(not name or (ROOT / name).is_file(), (page.name, name))
            for name in re.findall(r"\$RAW/([\w./]+)", text):
                self.assertTrue((ROOT / name).is_file(), (page.name, name))
            for name in re.findall(r"\bpython3? (?:-B )?((?:adapter|examples|results|src|tests)/[\w./]+)", text):
                self.assertTrue((ROOT / name).exists(), (page.name, name))

    def test_specialists_are_the_ones_of_the_script(self):
        from prepare_specialist import SPECIALISTS

        text = (ROOT / "docs/specialists.md").read_text(encoding="utf-8")
        self.assertEqual(text.count("- **License**"), 9)
        for name, spec in SPECIALISTS.items():
            for value in (f"`{name}`", spec["repository"], spec["commit"], *spec["weights"]):
                self.assertIn(value, text, name)


class GeminiRelay(unittest.TestCase):
    def test_only_calls_to_a_model_pass(self):
        spec = importlib.util.spec_from_file_location("gemini_relay", ROOT / "examples/gemini_relay.py")
        relay = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(relay)
        for path in (
            "/v1beta/models",
            "/v1beta/models?key=a-b_C&pageSize=5",
            "/v1/models/gemini-x.1",
            "/v1beta/models/gemini-x:generateContent",
            "/v1beta/models/gemini-x:streamGenerateContent?alt=sse",
        ):
            self.assertTrue(relay.MODEL_CALL.fullmatch(path), path)
        for path in (
            "/",
            "/dm-tapnet/tapvid_davis.zip",
            "http://storage.googleapis.com/dm-tapnet/tapvid_davis.zip",
            "/v1beta/files",
            "/v1beta/models/../files",
            "//storage.googleapis.com/v1beta/models",
            "/v1beta/models/x:batchGenerateContent",
            "/v1beta/models?a=/x",
            "/v1beta/models\n",
            "/v1beta/models/a/b",
        ):
            self.assertFalse(relay.MODEL_CALL.fullmatch(path), path)


HAVE = all(importlib.util.find_spec(m) for m in ("harbor", "numpy", "PIL", "cv2"))


@unittest.skipUnless(HAVE, "needs harbor, numpy, pillow and opencv")
class ExampleAgent(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("my_agent", ROOT / "examples/my_agent.py")
        cls.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.module)
        cls.folder = pathlib.Path(tempfile.mkdtemp(prefix="cv-docs-"))
        cls.addClassCleanup(shutil.rmtree, cls.folder)

    def test_answers_of_the_offline_tasks_are_valid(self):
        import make_fixture
        from code_vision.bench.tasks import validate_prediction

        make_fixture.make(self.folder / "data")
        archives = [
            a for a in sorted((self.folder / "data/inputs").glob("*/*.tar")) if "object-tracking" not in a.parent.name
        ]
        self.assertEqual(len(archives), 7)
        for archive in archives:
            with self.subTest(task=archive.parent.name):
                task, work = self.folder / archive.parent.name / "task", self.folder / archive.parent.name / "work"
                work.mkdir(parents=True)
                with tarfile.open(archive) as tar:
                    tar.extractall(task, filter="data")
                code = self.module.BASELINE.replace('"/task/', f'"{task}/')
                subprocess.run([sys.executable, "-c", code], cwd=work, check=True)
                validate_prediction(json.loads((task / "input.json").read_text()), work)

    def run_agent(self, exit_codes):
        commands, codes = [], iter(exit_codes)

        async def execute(command, cwd=None):
            commands.append(command)
            return types.SimpleNamespace(stdout="out", stderr=None, return_code=next(codes))

        logs = pathlib.Path(tempfile.mkdtemp(dir=self.folder))
        context = types.SimpleNamespace()
        asyncio.run(self.module.MyAgent(logs_dir=logs).run("task", types.SimpleNamespace(exec=execute), context))
        self.assertEqual(len(json.loads((logs / "history.json").read_text())), len(commands))
        self.assertEqual(context.metadata, {"commands": len(commands)})
        return commands

    def test_loop(self):
        self.assertEqual(self.run_agent([0, 0, 0])[1:], ["avb validate", "avb submit"])
        self.assertEqual(len(self.run_agent([0, 1])), 2)  # stops after a failed command


if __name__ == "__main__":
    unittest.main()
