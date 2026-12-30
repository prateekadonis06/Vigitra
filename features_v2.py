"""
Versioned 17-feature domain representation for Vigitra (schema v2).

This is a lexical hostname feature extractor. It can help rank suspicious
domains, but it does not inspect DNS packets or traffic over time.
"""
import ipaddress
import math
from collections import Counter
from urllib.parse import urlsplit

HIGH_RISK_TLDS = {
    "tk": 0.95, "ml": 0.95, "cf": 0.95, "ga": 0.95, "gq": 0.95,
    "xyz": 0.85, "top": 0.85, "click": 0.80, "loan": 0.90, "work": 0.75,
    "online": 0.70, "site": 0.70, "live": 0.65, "club": 0.60, "info": 0.50,
    "ink": 0.60, "cc": 0.65, "pw": 0.70, "su": 0.65, "biz": 0.50,
}
BRANDS = [
    "google", "paypal", "amazon", "apple", "microsoft", "facebook",
    "instagram", "twitter", "netflix", "hdfc", "sbi", "icici", "paytm",
    "flipkart", "whatsapp", "youtube", "linkedin", "dropbox", "adobe",
    "chase", "bankofamerica", "wellsfargo", "citibank", "yahoo",
    "outlook", "office365", "icloud", "ebay", "walmart", "coinbase", "binance",
]
PHISH_KEYWORDS = [
    "login", "secure", "account", "update", "verify", "confirm", "bank",
    "payment", "invoice", "alert", "suspended", "unusual", "access",
    "recover", "support", "helpdesk", "auth", "signin", "password", "reset",
    "validate", "unlock", "limited", "urgent", "immediate", "click", "free",
]
IMPOSSIBLE_BIGRAMS = {
    "qx", "qz", "qj", "zx", "zj", "vx", "vq", "wx", "wq",
    "bx", "cx", "dx", "fx", "gx", "hx", "jx", "kx", "lx",
    "mx", "nx", "px", "rx", "sx", "tx",
}
COMMON_BIGRAMS = {
    "th", "he", "in", "er", "an", "re", "on", "en", "at", "es",
    "st", "or", "te", "of", "ed", "is", "it", "al", "ar", "to",
}
COMMON_SUBDOMAINS = {
    "www", "www2", "www3", "m", "mobile", "amp", "api", "cdn",
    "static", "assets", "img", "images", "mail", "webmail", "smtp",
    "imap", "pop", "ftp", "ns1", "ns2", "ns3", "dns", "autodiscover",
    "vpn", "portal",
}
COMPOUND_SUFFIXES = {
    "ac.in", "co.in", "com.in", "edu.in", "firm.in", "gen.in", "gov.in",
    "ind.in", "mil.in", "net.in", "org.in", "res.in",
    "ac.uk", "co.uk", "gov.uk", "ltd.uk", "me.uk", "net.uk", "org.uk",
    "plc.uk", "sch.uk", "asn.au", "com.au", "edu.au", "gov.au", "id.au",
    "net.au", "org.au", "co.jp", "ac.jp", "go.jp", "ne.jp", "or.jp",
    "com.br", "net.br", "org.br", "gov.br", "co.nz", "ac.nz", "govt.nz",
    "net.nz", "org.nz", "com.cn", "net.cn", "org.cn", "gov.cn",
    "com.sg", "net.sg", "org.sg", "gov.sg", "com.mx", "com.tr", "com.tw",
    "com.hk", "com.ar", "com.pl",
}
FEATURE_SCHEMA_VERSION = 2
FEATURE_NAMES = [
    "length", "num_subdomains", "vowel_ratio", "consonant_ratio",
    "digit_ratio", "special_char_count", "entropy", "ngram_randomness",
    "repeated_char_score", "tld_risk", "suspicious_keyword_score",
    "lookalike_score", "max_consecutive_consonants", "unique_char_ratio",
    "hex_char_ratio", "jaro_winkler_score", "char_continuity_score",
]


def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, char_a in enumerate(a):
        current = [i + 1]
        for j, char_b in enumerate(b):
            current.append(min(
                previous[j + 1] + 1,
                current[j] + 1,
                previous[j] + (char_a != char_b),
            ))
        previous = current
    return previous[-1]


def jaro_winkler(s1: str, s2: str) -> float:
    if s1 == s2:
        return 1.0
    len1, len2 = len(s1), len(s2)
    if not len1 or not len2:
        return 0.0
    match_distance = max(len1, len2) // 2 - 1
    match_distance = max(match_distance, 0)
    s1_matches = [False] * len1
    s2_matches = [False] * len2
    matches = 0
    for i in range(len1):
        for j in range(max(0, i - match_distance), min(i + match_distance + 1, len2)):
            if s2_matches[j] or s1[i] != s2[j]:
                continue
            s1_matches[i] = s2_matches[j] = True
            matches += 1
            break
    if matches == 0:
        return 0.0
    k = 0
    transpositions = 0
    for i in range(len1):
        if not s1_matches[i]:
            continue
        while not s2_matches[k]:
            k += 1
        if s1[i] != s2[k]:
            transpositions += 1
        k += 1
    jaro = (
        matches / len1
        + matches / len2
        + (matches - transpositions / 2) / matches
    ) / 3
    prefix = sum(1 for i in range(min(4, len1, len2)) if s1[i] == s2[i])
    return jaro + prefix * 0.1 * (1 - jaro)


def normalize_hostname(value: str) -> str:
    raw = str(value).strip()
    if not raw:
        return ""
    candidate = raw if "://" in raw or raw.startswith("//") else "//" + raw
    try:
        host = (urlsplit(candidate).hostname or "").rstrip(".").lower()
        host = host.encode("idna").decode("ascii")
    except (ValueError, UnicodeError, TypeError):
        return ""
    if not host:
        return ""
    try:
        ipaddress.ip_address(host)
        return ""
    except ValueError:
        pass
    if "." not in host or len(host) > 253:
        return ""
    labels = host.split(".")
    if any(
        not label or len(label) > 63 or label.startswith("-") or label.endswith("-")
        or not all(char.isalnum() or char == "-" for char in label)
        for label in labels
    ):
        return ""
    return host


def _entropy(value: str) -> float:
    if not value:
        return 0.0
    counts = Counter(value)
    return -sum(
        (count / len(value)) * math.log2(count / len(value))
        for count in counts.values()
    )


def _registrable_index(labels: list[str]) -> int:
    if len(labels) >= 3 and ".".join(labels[-2:]) in COMPOUND_SUFFIXES:
        return len(labels) - 3
    return max(0, len(labels) - 2)


def extract_features(domain: str) -> list[float]:
    """Return the fixed-order v2 feature vector (always 17 values)."""
    hostname = normalize_hostname(domain)
    if not hostname:
        return [0.0] * len(FEATURE_NAMES)

    parts = hostname.split(".")
    if not parts:
        return [0.0] * len(FEATURE_NAMES)

    tld = parts[-1]
    registrable_index = _registrable_index(parts)
    host_labels = parts[:registrable_index + 1]
    non_generic_labels = [
        label for label in host_labels if label not in COMMON_SUBDOMAINS
    ]
    if not non_generic_labels:
        non_generic_labels = [parts[registrable_index]]

    # Use the most random non-generic label for lexical randomness signals.
    sld = max(non_generic_labels, key=lambda label: (_entropy(label), len(label)))
    entropy = _entropy(sld)
    bigrams = [sld[i:i + 2] for i in range(len(sld) - 1)]
    ngram_randomness = 1 - (
        sum(1 for bigram in bigrams if bigram in COMMON_BIGRAMS)
        / max(len(bigrams), 1)
    )
    char_continuity = (
        sum(1 for bigram in bigrams if bigram in IMPOSSIBLE_BIGRAMS)
        / max(len(bigrams), 1)
    )
    repeated = sum(1 for i in range(1, len(sld)) if sld[i] == sld[i - 1])
    repeated_score = repeated / max(len(sld), 1)

    vowels = set("aeiou")
    hex_chars = set("0123456789abcdef")
    max_consonants = current_consonants = 0
    for char in sld:
        if char.isalpha() and char not in vowels:
            current_consonants += 1
            max_consonants = max(max_consonants, current_consonants)
        else:
            current_consonants = 0

    tld_risk = HIGH_RISK_TLDS.get(tld, 0.1)
    keyword_score = (
        sum(1 for keyword in PHISH_KEYWORDS if keyword in hostname)
        / len(PHISH_KEYWORDS)
    )

    candidate_labels = [
        label for label in host_labels
        if label not in COMMON_SUBDOMAINS and label not in BRANDS
    ]
    if candidate_labels:
        min_distance = min(
            levenshtein(label, brand)
            for label in candidate_labels for brand in BRANDS
        )
        best_jaro = max(
            jaro_winkler(label, brand)
            for label in candidate_labels for brand in BRANDS
        )
    else:
        min_distance, best_jaro = 99, 0.0

    # A brand token in a subdomain over a different registrable domain is
    # suspicious, while the genuine brand's own registrable label is not.
    brand_in_unrelated_subdomain = any(
        brand in label
        for label in parts[:registrable_index]
        for brand in BRANDS
    )
    lookalike_score = (
        1.0 if brand_in_unrelated_subdomain or 0 < min_distance <= 2
        else (0.5 if min_distance <= 4 else 0.0)
    )
    jaro_score = best_jaro if best_jaro > 0.85 else 0.0
    num_subdomains = registrable_index

    return [
        min(len(hostname) / 253, 1.0),
        min(num_subdomains / 5, 1.0),
        sum(char in vowels for char in sld) / max(len(sld), 1),
        sum(char.isalpha() and char not in vowels for char in sld) / max(len(sld), 1),
        sum(char.isdigit() for char in sld) / max(len(sld), 1),
        min(sum(not char.isalnum() for char in sld) / 10, 1.0),
        min(entropy / 4, 1.0),
        ngram_randomness,
        repeated_score,
        tld_risk,
        keyword_score,
        lookalike_score,
        min(max_consonants / 8, 1.0),
        len(set(sld)) / max(len(sld), 1),
        sum(1 for char in sld if char in hex_chars) / max(len(sld), 1),
        jaro_score,
        char_continuity,
    ]
