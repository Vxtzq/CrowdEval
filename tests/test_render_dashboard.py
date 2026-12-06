import json
import re
import tempfile
import unittest
from pathlib import Path

from render_dashboard import archived_datasets, native_datasets, render, training_log


RESULTS = Path(__file__).resolve().parents[1] / "results"


class DashboardTest(unittest.TestCase):
    def test_existing_milestones_form_one_series(self):
        milestones = next(dataset for dataset in native_datasets(RESULTS)
                          if any(run["source"] == "step_0360_ebf5e1ac.json" for run in dataset["runs"]))
        self.assertTrue({280, 300, 320, 340, 360} <= {run["x"] for run in milestones["runs"]})
        scores = next(run["scores"] for run in milestones["runs"] if run["source"] == "step_0360_ebf5e1ac.json")
        self.assertEqual((scores["mmlu"]["shots"], scores["mmlu"]["n"]), (5, 14042))
        self.assertEqual((scores["arc_easy"]["metric"], scores["arc_easy"]["shots"]), ("acc_norm", 0))

    def test_qroze_comparison_retains_measurement_protocol(self):
        run = next(run for archive in archived_datasets(RESULTS) for run in archive["runs"]
                   if run["source"] == "comparisons/CSCTH4051QFB.json")
        scores = run["scores"]
        self.assertEqual(scores["arc_easy"]["metric"], "acc")
        self.assertEqual(len(scores["arc_easy"]["references"]), 3)
        lambada = scores["lambada_openai"]
        self.assertEqual((lambada["value"], lambada["shots"], lambada["n"]), (1 / 5153, 0, 5153))

    def test_project_rounds_are_read_from_a_pinned_snapshot(self):
        snapshot = training_log(RESULTS / "training.json")
        rounds = snapshot["rounds"]
        self.assertEqual(len(rounds), 77)
        self.assertEqual(sum(row["tokens"] for row in rounds), 24_027_316_224)
        self.assertIn("/blob/d24736d22019b697b43378fd715a76e821d0b743/", snapshot["source"])

    def test_zero_scores_and_text_in_an_older_lm_eval_file(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            name = "</script><script>unexpected()</script>"
            data = {"step": 0, "model": name, "limit": 8, "results": {"mmlu": {"acc": 0}}}
            (path / "step_0000_test.json").write_text(json.dumps(data), encoding="utf-8")
            html = render(path)
            embedded = re.search(r'<script type="application/json" id="report-data">(.*?)</script>', html)
            run = json.loads(embedded[1])["datasets"][0]["runs"][0]
            self.assertEqual(run["scores"]["mmlu"]["value"], 0)
            self.assertIsNone(run["scores"]["mmlu"]["shots"])
            self.assertNotIn("piqa", run["scores"])
            self.assertNotIn(name, html)


if __name__ == "__main__":
    unittest.main()
