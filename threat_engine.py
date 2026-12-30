import warnings
warnings.filterwarnings("ignore")

import numpy as np
import joblib
import os
import socket
import time
import json
import hashlib
import sklearn
from collections import defaultdict
from functools import lru_cache
from features import extract_features, BRANDS, PHISH_KEYWORDS, HIGH_RISK_TLDS
from features_v2 import (
    extract_features as extract_features_v2,
    FEATURE_NAMES as FEATURE_NAMES_V2,
    FEATURE_SCHEMA_VERSION as FEATURE_SCHEMA_VERSION_V2,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_FEATURE_NAMES = FEATURE_NAMES_V2

def _sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


# DNS Shadowing detector
subdomain_tracker = defaultdict(set)


def check_dns_shadowing(domain: str) -> bool:
    parts = domain.split(".")
    if len(parts) < 3:
        return False
    base = ".".join(parts[-2:])
    subdomain = parts[0]
    subdomain_tracker[base].add(subdomain)
    # If one base domain generates 50+ unique subdomains = shadowing
    return len(subdomain_tracker[base]) > 50


# Fast Flux detector
ip_tracker = defaultdict(set)


def check_fast_flux(domain: str) -> bool:
    try:
        results = socket.getaddrinfo(domain, None)
        ips = set(r[4][0] for r in results)
        ip_tracker[domain].update(ips)
        # Multiple IPs = fast flux botnet infrastructure
        return len(ip_tracker[domain]) > 3
    except:
        return False


class ThreatEngine:
    def __init__(self):
        self.dga_model_path = os.path.join(BASE_DIR, "models", "dga_rf_model.pkl")
        self.tunnel_model_path = os.path.join(BASE_DIR, "models", "tunneling_iso_model.pkl")
        self.dga_model = joblib.load(self.dga_model_path)
        self.tunnel_model = joblib.load(self.tunnel_model_path)

        # Backward-compatible defaults for older model files.
        self.dga_threshold = 0.55
        self.iso_anomaly_threshold = 0.10
        self.iso_score_scale = 1.0
        self.combined_threshold = 1.0
        self.calibrated_models = False
        # Existing model files without metadata use the legacy extractor.
        # Newly promoted schema-v2 models switch to the v2 extractor below.
        self.feature_extractor = extract_features
        self._load_model_metadata()

        self.upstream_cache = {}  # For future threat intelligence
        self.static_blocklist = set()
        self.whitelist = set()
        self.refresh_blocklist()
        print("[ThreatEngine] Models loaded successfully")

    def _load_model_metadata(self):
        """Load calibrated thresholds and reject mismatched model/metadata pairs."""
        metadata_path = os.path.join(BASE_DIR, "models", "model_metadata.json")
        if not os.path.exists(metadata_path):
            print("[ThreatEngine] No calibration metadata found; using legacy thresholds.")
            return

        with open(metadata_path, "r", encoding="utf-8") as file:
            metadata = json.load(file)

        expected_features = len(extract_features_v2("example.com"))
        if (
            metadata.get("feature_schema_version") != FEATURE_SCHEMA_VERSION_V2
            or metadata.get("feature_count") != expected_features
            or metadata.get("feature_names") != MODEL_FEATURE_NAMES
            or expected_features != len(MODEL_FEATURE_NAMES)
        ):
            raise RuntimeError(
                "Model metadata feature schema/version does not match features_v2.py. "
                "Retrain and promote the calibrated models before starting Vigitra."
            )
        self.feature_extractor = extract_features_v2
        trained_sklearn = metadata.get("scikit_learn_version")
        if trained_sklearn != sklearn.__version__:
            raise RuntimeError(
                f"Model was trained with scikit-learn {trained_sklearn}, but runtime "
                f"has {sklearn.__version__}. Install the pinned project requirements "
                "or retrain the candidate models in this environment."
            )

        expected_hashes = {
            "rf_model_sha256": self.dga_model_path,
            "iso_model_sha256": self.tunnel_model_path,
        }
        for key, path in expected_hashes.items():
            if metadata.get(key) != _sha256_file(path):
                raise RuntimeError(
                    f"{os.path.basename(path)} does not match model_metadata.json. "
                    "The model files may have been partially replaced or retrained "
                    "with an older script. Run retrain_models.py --promote again."
                )

        self.dga_threshold = float(metadata["rf_threshold"])
        self.iso_anomaly_threshold = float(metadata["iso_anomaly_threshold"])
        self.iso_score_scale = max(float(metadata["iso_score_scale"]), 1e-6)
        self.combined_threshold = float(metadata["combined_threshold"])
        self.calibrated_models = True
        print(
            "[ThreatEngine] Loaded calibrated thresholds "
            f"(RF={self.dga_threshold:.4f}, anomaly={self.iso_anomaly_threshold:.4f})."
        )

    def refresh_blocklist(self):
        """Loads static blocklisted domains and whitelist into O(1) in-memory lookup sets."""
        try:
            import sqlite3

            conn = sqlite3.connect("dns_filter.db", timeout=10)
            conn.execute("PRAGMA journal_mode=WAL;")
            c = conn.cursor()
            try:
                c.execute("SELECT domain FROM static_blocklist")
                self.static_blocklist = {row[0].lower() for row in c.fetchall()}
                print(
                    f"[ThreatEngine] Loaded {len(self.static_blocklist)} domains into fast blocklist."
                )
            except sqlite3.OperationalError:
                pass  # Table might not exist yet
            try:
                c.execute("SELECT domain FROM whitelist")
                self.whitelist = {row[0].lower() for row in c.fetchall()}
                core_safe = {
                    "google.com",
                    "github.com",
                    "microsoft.com",
                    "microsoftonline.com",
                    "apple.com",
                    "amazon.com",
                    "wikipedia.org",
                    "stackoverflow.com",
                    "cloudflare.com",
                    "mozilla.org",
                    "python.org",
                    "npmjs.com",
                }
                self.whitelist.update(core_safe)
                print(
                    f"[ThreatEngine] Loaded {len(self.whitelist)} domains into whitelist."
                )
            except sqlite3.OperationalError:
                pass
            conn.close()
        except Exception as e:
            print(f"[ThreatEngine] Failed to load lists: {e}")

    def is_whitelisted(self, domain_lower: str) -> bool:
        if domain_lower in self.whitelist:
            return True
        parts = domain_lower.split(".")
        for i in range(1, len(parts)):
            parent = ".".join(parts[i:])
            if parent in self.whitelist:
                return True
        return False

    def feed_upstream_response(self, domain: str, ips: list, ttl: int):
        """Store upstream DNS response data for threat intelligence."""
        self.upstream_cache[domain] = {"ips": ips, "ttl": ttl, "time": time.time()}

    @lru_cache(maxsize=8192)
    def analyze(
        self, domain: str, client_ip: str = "0.0.0.0", is_https: bool = True
    ) -> dict:
        t0 = time.perf_counter()
        try:
            domain_lower = domain.lower()
            if self.is_whitelisted(domain_lower):
                latency_ms = round((time.perf_counter() - t0) * 1000, 2)
                return {
                    "original_input": domain,
                    "analyzed_domain": domain,
                    "score": 0,
                    "threat_type": "CLEAN",
                    "reason": "Whitelisted domain",
                    "blocked": False,
                    "dga_prob": 0.0,
                    "tunnel_score": 0.0,
                    "entropy": 0.0,
                    "in_static_blocklist": False,
                    "lookalike": None,
                    "lookalike_similarity": 0,
                    "tld_risk": 0.0,
                    "latency_ms": latency_ms,
                    "contributions": {
                        "dga_probability": 0.0,
                        "anomaly_score": 0.0,
                        "entropy_score": 0.0,
                        "lookalike_score": 0.0,
                        "whitelist": 0.0,
                    },
                }

            if domain_lower in self.static_blocklist:
                latency_ms = round((time.perf_counter() - t0) * 1000, 2)
                return {
                    "original_input": domain,
                    "analyzed_domain": domain,
                    "score": 100,
                    "threat_type": "THREAT_INTEL",
                    "reason": "Matched known malicious OSINT blocklist",
                    "blocked": True,
                    "dga_prob": 1.0,
                    "tunnel_score": 1.0,
                    "entropy": 0,
                    "in_static_blocklist": True,
                    "lookalike": None,
                    "lookalike_similarity": 0,
                    "tld_risk": 1.0,
                    "latency_ms": latency_ms,
                    "contributions": {
                        "dga_probability": 0.0,
                        "anomaly_score": 0.0,
                        "entropy_score": 0.0,
                        "lookalike_score": 0.0,
                        "threat_intel": 100.0,
                    },
                }

            features = self.feature_extractor(domain)
            f = np.array([features])

            probabilities = self.dga_model.predict_proba(f)[0]
            positive_index = list(self.dga_model.classes_).index(1)
            dga_prob = float(probabilities[positive_index])
            tunnel_raw = float(self.tunnel_model.decision_function(f)[0])
            # Compute RF alert before either calibrated or legacy decision path.
            dga_detected = dga_prob >= self.dga_threshold

            if self.calibrated_models:
                # Calibration maps a held-out benign false-positive target to a
                # stable threshold. Higher negated scores mean more anomalous.
                anomaly_score = -tunnel_raw
                tunnel_prob = max(
                    0.0,
                    min(1.0, (anomaly_score - self.iso_anomaly_threshold) / self.iso_score_scale),
                )
                tunnel_detected = anomaly_score >= self.iso_anomaly_threshold
                rf_component = dga_prob / max(self.dga_threshold, 1e-6)
                iso_component = 1.0 + (
                    anomaly_score - self.iso_anomaly_threshold
                ) / self.iso_score_scale
                combined_model_score = max(rf_component, iso_component)
                combined_detected = combined_model_score >= self.combined_threshold
            else:
                tunnel_prob = max(0, min(1, (-tunnel_raw + 0.5)))
                tunnel_detected = tunnel_prob > 0.6
                rf_component = dga_prob
                iso_component = tunnel_prob
                combined_model_score = max(dga_prob, tunnel_prob)
                combined_detected = dga_detected or tunnel_detected

            # weighted threat score
            score = (
                dga_prob * 45
                + tunnel_prob * 20
                + features[6] * 15  # entropy
                + features[11] * 10  # lookalike
                + features[9] * 10  # tld_risk
                + features[15] * 5  # jaro_winkler
            )
            if features[11] > 0.5:
                score += 15
            if dga_prob > max(0.70, self.dga_threshold + 0.15):
                score += 15
            elif dga_detected:
                score += 10

            # keyword boost
            domain_lower = domain.lower()
            kw_hits = sum(1 for kw in PHISH_KEYWORDS if kw in domain_lower)
            if kw_hits > 0:
                score += min(kw_hits * 8, 20)

            # brand in domain boost
            from features import levenshtein

            parts = domain_lower.split(".")
            sld = parts[0] if parts else domain_lower
            min_lev = min((levenshtein(sld, b) for b in BRANDS), default=99)
            if 0 < min_lev <= 2:
                score += 15

            threat_override = None
            if check_dns_shadowing(domain):
                score += 30
                threat_override = "DNS_SHADOWING"

            if check_fast_flux(domain):
                score += 25
                threat_override = "FAST_FLUX"

            # In calibrated mode, the two thresholds define the deployed
            # OR decision. Promote either calibrated model alert into the
            # existing block-score range; holdout FPR evaluates this exact OR.
            if self.calibrated_models and combined_detected:
                score = max(score, 60)

            score = min(int(score), 100)

            # determine threat type
            if threat_override:
                threat_type = threat_override
            elif self.calibrated_models and combined_detected:
                threat_type = (
                    "MALICIOUS_DOMAIN"
                    if rf_component >= iso_component
                    else "DOMAIN_ANOMALY"
                )
            elif not self.calibrated_models and score < 30:
                threat_type = "CLEAN"
            elif not self.calibrated_models and dga_detected:
                threat_type = "DGA"
            elif not self.calibrated_models and tunnel_detected:
                threat_type = "TUNNELING"
            elif score < 30:
                threat_type = "CLEAN"
            elif min_lev <= 2 or features[11] > 0.5:
                threat_type = "PHISHING"
            else:
                threat_type = "SUSPICIOUS"

            # build reason string
            reasons = []
            if threat_override == "DNS_SHADOWING":
                reasons.append("DNS Shadowing detected")
            if threat_override == "FAST_FLUX":
                reasons.append("Fast Flux botnet infrastructure detected")
            if self.calibrated_models and combined_detected:
                reasons.append(
                    f"Combined calibrated model score {combined_model_score:.3f} "
                    f"(threshold {self.combined_threshold:.3f})"
                )
                if rf_component >= iso_component:
                    reasons.append(
                        f"Random Forest malicious-domain score {dga_prob:.0%}"
                    )
                else:
                    reasons.append("Isolation Forest lexical-domain anomaly signal")
            elif not self.calibrated_models and dga_detected:
                reasons.append(f"DGA probability {dga_prob:.0%}")
            if features[6] > 0.75:
                reasons.append(f"High entropy ({features[6] * 4:.1f})")
            if features[11] > 0.5:
                reasons.append(f"Brand lookalike detected")
            if kw_hits > 0:
                reasons.append(f"Phishing keywords found")
            if features[9] > 0.7:
                reasons.append(f"High-risk TLD")
            if not reasons:
                reasons.append("No threats detected")

            latency_ms = round((time.perf_counter() - t0) * 1000, 2)
            contributions = {
                "dga_probability": round(dga_prob * 40, 2),
                "anomaly_score": round(tunnel_prob * 20, 2),
                "entropy_score": round(features[6] * 15, 2),
                "lookalike_score": round(features[11] * 10, 2),
                "tld_risk": round(features[9] * 10, 2),
            }

            return {
                "original_input": domain,
                "analyzed_domain": domain,
                "score": score,
                "threat_type": threat_type,
                "dga_prob": round(dga_prob, 3),  # legacy API field name
                "rf_malicious_score": round(dga_prob, 3),
                "tunnel_score": round(tunnel_prob, 3),  # normalized anomaly strength, not a probability
                "domain_anomaly_strength": round(tunnel_prob, 3),
                "combined_model_score": round(combined_model_score, 3),
                "combined_model_threshold": round(self.combined_threshold, 3) if self.calibrated_models else None,
                "reason": " | ".join(reasons),
                "blocked": score >= 60,
                "entropy": features[6] * 4,
                "in_static_blocklist": False,
                "lookalike": "Yes" if features[11] > 0.5 else None,
                "lookalike_similarity": features[11],
                "tld_risk": features[9],
                "latency_ms": latency_ms,
                "contributions": contributions,
            }

        except Exception as e:
            latency_ms = round((time.perf_counter() - t0) * 1000, 2) if "t0" in locals() else 0.0
            return {
                "original_input": domain,
                "analyzed_domain": domain,
                "score": 0,
                "threat_type": "ERROR",
                "reason": str(e),
                "blocked": False,
                "dga_prob": 0,
                "entropy": 0,
                "in_static_blocklist": False,
                "lookalike": None,
                "lookalike_similarity": 0,
                "tld_risk": 0,
                "latency_ms": latency_ms,
                "contributions": {},
            }


def get_engine():
    global _engine
    if "_engine" not in globals():
        _engine = ThreatEngine()
    return _engine


def feed_upstream_response(domain: str, ips: list, ttl: int):
    """Store upstream DNS response data (for future threat intelligence)."""
    # Placeholder for logging/enrichment - can be expanded later
    pass


engine = get_engine()
