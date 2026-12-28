"""--text-form: which model each layer runs on a book with or without line breaks."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tibetan_layer_detection import stage_args  # noqa: E402
from tibetan_layer_detection.layer_config import LAYERS, TEXT_FORMS, pick_repo, text_is_flat  # noqa: E402

FLAT = "བཀྲ་ཤིས། " * 500
LINES = "བཀྲ་ཤིས་བདེ་ལེགས།\n" * 500


class TextForm(unittest.TestCase):
    def test_text_is_flat(self):
        self.assertTrue(text_is_flat(FLAT))
        self.assertFalse(text_is_flat(LINES))
        self.assertTrue(text_is_flat(""))

    def test_line_form_never_changes_a_repo(self):
        for cfg in LAYERS.values():
            self.assertEqual(pick_repo(cfg, FLAT, "line"), cfg.repo)
            self.assertEqual(pick_repo(cfg, LINES, "line"), cfg.repo)

    def test_flat_form_uses_flat_repo_where_there_is_one(self):
        for cfg in LAYERS.values():
            expected = cfg.flat_repo or cfg.repo
            self.assertEqual(pick_repo(cfg, FLAT, "flat"), expected)
            self.assertEqual(pick_repo(cfg, LINES, "flat"), expected)

    def test_auto_uses_flat_tsawa_and_quotation_on_any_text(self):
        for layer in ("tsawa", "quotation"):
            cfg = LAYERS[layer]
            self.assertEqual(pick_repo(cfg, FLAT, "auto"), cfg.flat_repo)
            self.assertEqual(pick_repo(cfg, LINES, "auto"), cfg.flat_repo)

    def test_auto_keeps_bdrc_sabche_and_chapter_on_line_broken_text(self):
        for layer in ("sabche", "chapter"):
            cfg = LAYERS[layer]
            self.assertEqual(pick_repo(cfg, FLAT, "auto"), cfg.flat_repo)
            self.assertEqual(pick_repo(cfg, LINES, "auto"), cfg.repo)

    def test_layers_without_a_flat_model_are_untouched(self):
        for name in ("yigchung", "title", "author"):
            self.assertIsNone(LAYERS[name].flat_repo)
            self.assertEqual(pick_repo(LAYERS[name], FLAT, "auto"), LAYERS[name].repo)

    def test_unknown_form_is_an_error(self):
        with self.assertRaises(ValueError):
            pick_repo(LAYERS["tsawa"], FLAT, "spaces")

    def test_stage_args_passes_text_form_only_when_not_default(self):
        self.assertNotIn("--text-form", stage_args.infer_args("in", "out", layers=["tsawa"]))
        argv = stage_args.infer_args("in", "out", layers=["tsawa"], text_form="auto")
        self.assertEqual(argv[argv.index("--text-form") + 1], "auto")
        self.assertEqual(set(TEXT_FORMS), {"line", "auto", "flat"})


if __name__ == "__main__":
    unittest.main()
