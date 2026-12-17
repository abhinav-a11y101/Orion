import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import orion_core as core
import orion_extras as extras


class CoreTests(unittest.TestCase):
    def test_skills(self):
        skills = core.load_skills()
        self.assertIn("/explain", skills)
        system, message, _, _, skill = core.build_request("/explain gravity", [], skills)
        self.assertEqual(message, "gravity")
        self.assertEqual(skill, "explain")
        self.assertIn("Active skill: explain", system)

    def test_british_aliases(self):
        skills = core.load_skills()
        for alias, expected in (("/summarise", "summarize"), ("/humanise", "humanize"), ("/analyse", "analyze")):
            with self.subTest(alias=alias):
                _, message, _, _, skill = core.build_request(f"{alias} example", [], skills)
                self.assertEqual(message, "example")
                self.assertEqual(skill, expected)

    def test_research(self):
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "notes.txt").write_text("The project uses solar panels.", encoding="utf-8")
            with patch.object(core, "RESEARCH_DIR", folder):
                result, status = core.research_lookup("solar panels")
            self.assertIn("solar panels", result)
            self.assertIn("notes.txt", result)

    def test_memory(self):
        with tempfile.TemporaryDirectory() as folder:
            with patch.object(extras, "MEMORY_FILE", str(Path(folder, "memory.json"))):
                extras.add_memory("Synthetic test fact")
                self.assertEqual(extras.load_memories(), ["Synthetic test fact"])
                extras.forget_memory("all")
                self.assertEqual(extras.load_memories(), [])

    def test_history_trim(self):
        history = [{"role": "user", "content": "a" * 9000}, {"role": "assistant", "content": "hi"}]
        self.assertEqual(core.trim_history(history), history[1:])


if __name__ == "__main__":
    unittest.main()
