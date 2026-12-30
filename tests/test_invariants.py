import json
import math
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BUDGET = 0.30


def f2(tp, fp, fn):
    denom = 5 * tp + 4 * fn + fp
    return 5 * tp / denom if denom else 0.0


class TestSubmissionInvariants(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.validation = pd.read_csv(ROOT / "validation.csv")
        cls.predictions = pd.read_csv(ROOT / "predictions.csv")
        cls.policy = json.loads((ROOT / "policy.json").read_text())
        cls.roster = pd.read_csv(ROOT / "roster.csv")
        cls.outcomes = pd.read_csv(ROOT / "outcomes.csv")
        cls.messages = pd.read_csv(ROOT / "messages.csv")
        cls.roster["start_utc"] = pd.to_datetime(cls.roster["timestamp_local"], utc=True)
        cls.roster["airport_norm"] = cls.roster["airport"].str.strip().str.upper()
        cls.outcomes["delayed"] = cls.outcomes["delayed"].astype(int)

    def _assert_budget(self, frame):
        summary = frame.groupby("month").agg(n=("case_id", "size"), alerts=("alert", "sum"))
        expected = (BUDGET * summary["n"]).map(math.floor).astype(int)
        self.assertTrue((summary["alerts"] == expected).all(), summary)
        self.assertTrue((summary["alerts"] / summary["n"] <= BUDGET).all(), summary)

    def test_rows_are_one_per_airport_hour(self):
        for frame in (self.validation, self.predictions):
            self.assertTrue(frame["case_id"].is_unique)
            key = frame["airport"] + "|" + frame["timestamp_local"]
            self.assertTrue(key.is_unique)
            self.assertTrue(set(frame["airport"]).issubset({"JFK", "EWR", "LGA"}))
            self.assertFalse(frame.isna().any().any())

    def test_validation_and_live_are_separate(self):
        self.assertEqual(set(self.validation["month"]), {5, 6, 7, 8, 9, 10})
        self.assertEqual(set(self.predictions["month"]), {11, 12})
        self.assertEqual(len(self.validation), 9214)
        self.assertEqual(len(self.predictions), 3002)
        self.assertFalse(set(self.validation["case_id"]) & set(self.predictions["case_id"]))
        self.assertTrue(set(self.predictions["case_id"]).issubset(set(self.roster.loc[self.roster["partition"].eq("live"), "case_id"])))
        self.assertTrue(set(self.validation["delayed"]).issubset({0, 1}))
        self.assertTrue(set(self.validation["alert"]).issubset({0, 1}))
        self.assertTrue(set(self.predictions["alert"]).issubset({0, 1}))
        self.assertTrue(self.validation["risk_score"].between(0, 1).all())
        self.assertTrue(self.predictions["risk_score"].between(0, 1).all())

    def test_labels_in_validation_match_outcomes(self):
        merged = self.validation[["case_id", "delayed"]].merge(
            self.outcomes, on="case_id", how="left", suffixes=("_submitted", "_truth"), validate="one_to_one"
        )
        self.assertTrue(merged["delayed_truth"].notna().all())
        self.assertTrue((merged["delayed_submitted"] == merged["delayed_truth"]).all())

    def test_budget_is_never_exceeded(self):
        self._assert_budget(self.validation)
        self._assert_budget(self.predictions)

    def test_reported_f2_matches_validation_file(self):
        tp = int(((self.validation["delayed"] == 1) & (self.validation["alert"] == 1)).sum())
        fp = int(((self.validation["delayed"] == 0) & (self.validation["alert"] == 1)).sum())
        fn = int(((self.validation["delayed"] == 1) & (self.validation["alert"] == 0)).sum())
        expected = f2(tp, fp, fn)
        self.assertAlmostEqual(expected, self.policy["validation"]["pooled"]["f2"], places=12)
        self.assertAlmostEqual(expected, 0.6898268729891222, places=12)
        self.assertLessEqual(self.validation.groupby("month")["alert"].mean().max(), BUDGET)

    def test_snapshot_clocks_are_strictly_before_case_start(self):
        frames = []
        for name, frame in (("validation", self.validation), ("predictions", self.predictions)):
            sub = frame[["case_id", "airport", "timestamp_local", "issued_utc", "received_utc"]].copy()
            sub["source"] = name
            frames.append(sub)
        combined = pd.concat(frames, ignore_index=True)
        combined["start_utc"] = pd.to_datetime(combined["timestamp_local"], utc=True)
        combined["issued_utc"] = pd.to_datetime(combined["issued_utc"], utc=True)
        combined["received_utc"] = pd.to_datetime(combined["received_utc"], utc=True)
        self.assertTrue((combined["issued_utc"] < combined["start_utc"]).all())
        self.assertTrue((combined["received_utc"] < combined["start_utc"]).all())

        lookup = self.roster[["case_id", "start_utc"]].drop_duplicates()
        selected = combined.merge(lookup, on="case_id", how="left", suffixes=("", "_roster"), validate="many_to_one")
        self.assertTrue((selected["start_utc"] == selected["start_utc_roster"]).all())

        msgs = self.messages.drop_duplicates().copy()
        msgs["issued_utc"] = pd.to_datetime(msgs["issued"], utc=True)
        msgs["received_utc"] = pd.to_datetime(msgs["received"], utc=True)
        cand = msgs[["case_id", "issued_utc", "received_utc"]].merge(
            lookup, on="case_id", how="inner", validate="many_to_one"
        )
        cand = cand[(cand["issued_utc"] < cand["start_utc"]) & (cand["received_utc"] < cand["start_utc"])]
        latest = (
            cand.sort_values(["case_id", "issued_utc", "received_utc"], kind="mergesort")
            .groupby("case_id", as_index=False).tail(1)
            .set_index("case_id")
        )
        check = combined.set_index("case_id")[["issued_utc", "received_utc"]]
        expected = latest.loc[check.index, ["issued_utc", "received_utc"]]
        self.assertTrue((check["issued_utc"].to_numpy() == expected["issued_utc"].to_numpy()).all())
        self.assertTrue((check["received_utc"].to_numpy() == expected["received_utc"].to_numpy()).all())

    def test_policy_declares_budget_and_causal_rule(self):
        self.assertEqual(self.policy["budget"]["fraction_per_validation_period"], BUDGET)
        self.assertFalse(self.policy["budget"]["decision_uses_labels"])
        self.assertEqual(self.policy["data"]["train_partition"], "archive")
        self.assertEqual(self.policy["data"]["train_months"], list(range(1, 11)))
        self.assertEqual(self.policy["data"]["live_months"], [11, 12])


if __name__ == "__main__":
    unittest.main()
