import unittest

import numpy as np
import pandas as pd

from features_v2 import FEATURE_NAMES, FEATURE_SCHEMA_VERSION, extract_features
from retrain_models import (
    choose_threshold_at_fpr,
    combined_model_score,
    make_group_splits,
    normalize_domain,
    registrable_group,
    runtime_block_scores,
)


class TestVigitraRetraining(unittest.TestCase):
    def test_normalize_domain_urls_idn_and_invalid_hosts(self):
        self.assertEqual(normalize_domain("https://Example.COM/login"), "example.com")
        self.assertEqual(normalize_domain("sub.example.com:8443/path"), "sub.example.com")
        self.assertEqual(normalize_domain("https://bücher.de"), "xn--bcher-kva.de")
        self.assertIsNone(normalize_domain("127.0.0.1"))
        self.assertIsNone(normalize_domain("not a hostname"))
        self.assertIsNone(normalize_domain("http://[invalid"))

    def test_registrable_group_keeps_sibling_hosts_together(self):
        self.assertEqual(registrable_group("mail.example.co.uk"), "example.co.uk")
        self.assertEqual(registrable_group("a.b.example.com"), "example.com")

    def test_group_splits_have_no_registrable_domain_leakage(self):
        rows = []
        for i in range(120):
            rows.append({
                "domain": f"safe{i:03d}site.com", "label": 0,
                "source": "tranco", "family": "legit",
                "group": f"safe{i:03d}site.com", "is_synthetic": False,
            })
            rows.append({
                "domain": f"malware{i:03d}host.xyz", "label": 1,
                "source": "urlhaus", "family": "malware",
                "group": f"malware{i:03d}host.xyz", "is_synthetic": False,
            })
        for i in range(20):
            rows.append({
                "domain": f"madeup{i:03d}evil.test", "label": 1,
                "source": "synthetic_tunnel", "family": "tunnel",
                "group": f"madeup{i:03d}evil.test", "is_synthetic": True,
            })
        train, calibration, test, details = make_group_splits(pd.DataFrame(rows))
        train_groups = set(train["group"])
        cal_groups = set(calibration["group"])
        test_groups = set(test["group"])
        self.assertFalse(train_groups & cal_groups)
        self.assertFalse(train_groups & test_groups)
        self.assertFalse(cal_groups & test_groups)
        self.assertEqual(int(calibration["is_synthetic"].sum()), 0)
        self.assertEqual(int(test["is_synthetic"].sum()), 0)
        self.assertGreater(int(train["is_synthetic"].sum()), 0)
        self.assertFalse(details["group_overlap"])

    def test_threshold_meets_benign_false_positive_target(self):
        y = np.array([0] * 100 + [1] * 100)
        scores = np.array([0.1] * 98 + [0.7, 0.8] + [0.2] * 10 + [0.6] * 90)
        threshold = choose_threshold_at_fpr(y, scores, target_fpr=0.01)
        self.assertLessEqual(float((scores[y == 0] >= threshold).mean()), 0.01)

    def test_schema_v2_has_17_finite_features(self):
        vector = extract_features("https://bücher.de/login")
        malformed = extract_features("http://[invalid")
        self.assertEqual(FEATURE_SCHEMA_VERSION, 2)
        self.assertEqual(len(FEATURE_NAMES), 17)
        self.assertEqual(len(vector), 17)
        self.assertEqual(len(malformed), 17)
        self.assertTrue(np.isfinite(vector).all())
        self.assertTrue(np.isfinite(malformed).all())

    def test_subdomain_count_and_brand_lookalike_are_detected(self):
        root = extract_features("example.com")
        with_www = extract_features("www.example.com")
        deep = extract_features("q7x9m2v8k4p6n1b3.evil.example.com")
        lookalike = extract_features("www.paypa1.com")
        genuine_brand = extract_features("www.paypal.com")
        brand_in_subdomain = extract_features("paypal.example.net")
        self.assertEqual(root[1], 0.0)
        self.assertGreater(with_www[1], root[1])
        self.assertGreater(deep[1], with_www[1])
        self.assertGreater(lookalike[11], 0.0)
        self.assertEqual(genuine_brand[11], 0.0)
        self.assertEqual(brand_in_subdomain[11], 1.0)

    def test_combined_model_score_uses_one_joint_threshold(self):
        rf = np.array([0.2, 0.8, 0.5])
        iso = np.array([-0.1, 0.2, 0.4])
        joint = combined_model_score(
            rf, iso, rf_threshold=0.5, iso_threshold=0.1, iso_scale=0.2
        )
        self.assertEqual(joint.shape, (3,))
        self.assertGreater(joint[1], joint[0])
        self.assertTrue(np.isfinite(joint).all())

    def test_combined_model_score_fuses_both_model_outputs(self):
        rf = np.array([0.1, 0.9, 0.2])
        iso = np.array([0.1, 0.1, 0.8])
        joint = combined_model_score(
            rf, iso, rf_threshold=0.5, iso_threshold=0.2, iso_scale=0.2
        )
        self.assertEqual(joint.shape, (3,))
        self.assertGreater(joint[1], joint[0])
        self.assertGreater(joint[2], joint[0])
        self.assertTrue(np.isfinite(joint).all())

    def test_runtime_block_score_matches_joint_calibration(self):
        domains = ["example.com", "malicious-example.xyz"]
        matrix = np.asarray([extract_features(domain) for domain in domains])
        rf_scores = np.asarray([0.10, 0.96])
        iso_scores = np.asarray([0.0, 0.0])
        scores = runtime_block_scores(
            domains, matrix, rf_scores, iso_scores,
            rf_threshold=0.95, iso_threshold=0.50, iso_scale=0.20,
            combined_threshold=1.0,
        )
        self.assertLess(int(scores[0]), 60)
        self.assertGreaterEqual(int(scores[1]), 60)


if __name__ == "__main__":
    unittest.main()
