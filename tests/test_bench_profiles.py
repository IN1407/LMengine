"""Exercise the opt-in decision with exact thresholds and incomplete trials."""

import unittest

from tools.bench_profiles import summarize


def trial(profile, pair, **overrides):
    row = dict(
        backend="cpu",
        model="tiny",
        case="repeat",
        profile=profile,
        pair=pair,
        ttft_ms=10,
        peak_mib=50,
        prefill_tps=200,
        decode_tps=100,
        digest=str(pair),
        drafted=0,
        accepted=0,
    )
    return {**row, **overrides}


class ProfileGateTests(unittest.TestCase):
    def setUp(self):
        self.base = [trial("off", i) for i in range(5)]
        self.fast = [trial("repeat", i, decode_tps=110, ttft_ms=10.5) for i in reversed(range(5))]

    def check(self, runs):
        return summarize(self.base + runs)[-1]

    def test_exact_thresholds_and_pair_matching(self):
        self.assertEqual(self.check(self.fast)["gate"], "pass")
        self.assertEqual(self.check([trial("memory", i, peak_mib=45) for i in range(5)])["gate"], "pass")
        self.assertEqual(self.check([trial("prefill", i, prefill_tps=219) for i in range(5)])["gate"], "fail")
        self.assertEqual(self.check(self.fast[:-1])["gate"], "fail")
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.check(self.fast + self.fast[:1])

    def test_fail_closed_on_missing_values_or_divergent_tokens(self):
        for field, value in (
            ("digest", "other"),
            ("digest", None),
            ("peak_mib", None),
            ("ttft_ms", float("nan")),
        ):
            runs = [dict(self.fast[0], **{field: value}), *self.fast[1:]]
            self.assertEqual(self.check(runs)["gate"], "fail", field)
        for field, value in (("peak_mib", 53), ("ttft_ms", 10.6), ("prefill_tps", 189)):
            runs = [dict(row, **{field: value}) for row in self.fast]
            self.assertIn(field + " regression", self.check(runs)["issues"])

    def test_gate_uses_median_of_paired_ratios(self):
        # Median throughput is 20% higher, yet only two matched trials improved.
        for i, value in enumerate([50, 80, 100, 150, 200]):
            self.base[i]["decode_tps"] = value
        runs = [trial("repeat", i, decode_tps=value) for i, value in enumerate([50, 120, 100, 180, 200])]
        report = self.check(runs)
        self.assertEqual(report["change_pct"]["decode_tps"], 0)
        self.assertEqual(report["gate"], "fail")
