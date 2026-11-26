"""Tests for the offline chain-coverage checker.

Builds small throwaway PKIs in memory (Ed25519, so it is fast) and exercises
both the service layer and the HTTP API.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ed25519
from cryptography.x509.oid import NameOID
from fastapi.testclient import TestClient

from app.main import app
from app.service import build_chains, coverage_segments, parse_cert

UTC = timezone.utc


def dt(month: int, day: int, year: int = 2026) -> datetime:
    return datetime(year, month, day, tzinfo=UTC)


def _cn(value: str) -> x509.Name:
    return x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, value)])


def _key() -> ed25519.Ed25519PrivateKey:
    return ed25519.Ed25519PrivateKey.generate()


def _cert(subject_cn, issuer, issuer_key, subject_key, nb, na, ca) -> x509.Certificate:
    return (
        x509.CertificateBuilder()
        .subject_name(_cn(subject_cn))
        .issuer_name(issuer)
        .public_key(subject_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(nb)
        .not_valid_after(na)
        .add_extension(x509.BasicConstraints(ca=ca, path_length=None), critical=True)
        .sign(issuer_key, algorithm=None)
    )


def make_root(cn: str, nb: datetime, na: datetime):
    key = _key()
    return key, _cert(cn, _cn(cn), key, key, nb, na, ca=True)


def make_child(cn, issuer_cert, issuer_key, nb, na, ca, key=None):
    key = key or _key()
    return key, _cert(cn, issuer_cert.subject, issuer_key, key, nb, na, ca)


def pem(cert: x509.Certificate) -> str:
    return cert.public_bytes(serialization.Encoding.PEM).decode("utf-8")


def wrap(cert, name="c"):
    return parse_cert(pem(cert), name, "test")


@pytest.fixture()
def pki():
    """root -> ica -> {leaf1, leaf2}; leaf2 takes over when leaf1 expires."""
    root_key, root = make_root("root-a", dt(1, 1, 2020), dt(1, 1, 2030))
    ica_key, ica = make_child("ica-a", root, root_key, dt(1, 1, 2025), dt(1, 6, 2028), ca=True)
    _, leaf1 = make_child("gw-1", ica, ica_key, dt(1, 1), dt(6, 1), ca=False)
    _, leaf2 = make_child("gw-2", ica, ica_key, dt(5, 1), dt(12, 1), ca=False)
    return {
        "root": (root_key, root),
        "ica": (ica_key, ica),
        "leaf1": leaf1,
        "leaf2": leaf2,
    }


WINDOW = (dt(1, 1), dt(12, 1))


def _chains(pki, leaves, roots=None, window=WINDOW):
    roots = roots if roots is not None else [wrap(pki["root"][1], "root-a")]
    return build_chains(
        [wrap(c, "leaf") for c in leaves],
        [wrap(pki["ica"][1], "ica-a")],
        roots,
        window[0],
        window[1],
    )


def test_chain_interval_is_intersection_of_validities(pki):
    chains = _chains(pki, [pki["leaf1"]])
    assert len(chains) == 1
    ch = chains[0]
    assert [c.subject for c in ch.certs] == ["CN=gw-1", "CN=ica-a", "CN=root-a"]
    assert ch.valid_from == dt(1, 1)  # max of notBefore, clipped to window
    assert ch.valid_until == dt(6, 1)  # leaf expires first


def test_handover_between_chains_covers_window(pki):
    chains = _chains(pki, [pki["leaf1"], pki["leaf2"]])
    segments = coverage_segments(chains, *WINDOW)
    assert [(s.start, s.end, s.chain_ids) for s in segments] == [
        (dt(1, 1), dt(5, 1), (0,)),
        (dt(5, 1), dt(6, 1), (0, 1)),
        (dt(6, 1), dt(12, 1), (1,)),
    ]


def test_gap_is_reported_with_exact_bounds(pki):
    ica_key, ica = pki["ica"]
    _, leaf3 = make_child("gw-3", ica, ica_key, dt(8, 1), dt(12, 1), ca=False)
    chains = _chains(pki, [pki["leaf1"], leaf3])
    segments = coverage_segments(chains, *WINDOW)
    gaps = [(s.start, s.end) for s in segments if not s.chain_ids]
    assert gaps == [(dt(6, 1), dt(8, 1))]


def test_non_ca_intermediate_is_rejected(pki):
    root_key, root = pki["root"]
    bad_key, bad_ica = make_child("ica-bad", root, root_key, dt(1, 1, 2025), dt(1, 1, 2029), ca=False)
    _, leaf = make_child("gw-x", bad_ica, bad_key, dt(1, 1), dt(12, 1), ca=False)
    chains = build_chains([wrap(leaf)], [wrap(bad_ica)], [wrap(root)], *WINDOW)
    assert chains == []


def test_issuer_name_match_without_valid_signature_is_rejected(pki):
    # ica claims issuer "root-a" but was actually signed by an impostor key.
    impostor_key, _ = make_root("root-a", dt(1, 1, 2020), dt(1, 1, 2030))
    ica_key, forged = make_child("ica-a", pki["root"][1], impostor_key, dt(1, 1, 2025), dt(1, 1, 2029), ca=True)
    _, leaf = make_child("gw-y", forged, ica_key, dt(1, 1), dt(12, 1), ca=False)
    chains = build_chains([wrap(leaf)], [wrap(forged)], [wrap(pki["root"][1])], *WINDOW)
    assert chains == []


def test_chain_must_end_at_the_clusters_own_root(pki):
    other_key, other_root = make_root("root-b", dt(1, 1, 2020), dt(1, 1, 2030))
    chains = _chains(pki, [pki["leaf1"]], roots=[wrap(other_root, "root-b")])
    assert chains == []


def test_expiring_root_truncates_chain(pki):
    root_key, short_root = make_root("root-s", dt(1, 1, 2020), dt(3, 1))
    ica_key, ica = make_child("ica-s", short_root, root_key, dt(1, 1, 2025), dt(1, 1, 2029), ca=True)
    _, leaf = make_child("gw-s", ica, ica_key, dt(1, 1), dt(12, 1), ca=False)
    chains = build_chains([wrap(leaf)], [wrap(ica)], [wrap(short_root)], *WINDOW)
    assert len(chains) == 1
    assert chains[0].valid_until == dt(3, 1)
    segments = coverage_segments(chains, *WINDOW)
    gaps = [(s.start, s.end) for s in segments if not s.chain_ids]
    assert gaps == [(dt(3, 1), dt(12, 1))]


def test_abutting_chains_leave_no_gap(pki):
    ica_key, ica = pki["ica"]
    _, leaf_a = make_child("gw-a", ica, ica_key, dt(1, 1), dt(6, 1), ca=False)
    _, leaf_b = make_child("gw-b", ica, ica_key, dt(6, 1), dt(12, 1), ca=False)
    chains = _chains(pki, [leaf_a, leaf_b])
    segments = coverage_segments(chains, *WINDOW)
    assert all(s.chain_ids for s in segments)


# ---------------------------------------------------------------------------
# Deep chains and repeated certificates
# ---------------------------------------------------------------------------


def _linear_chain(depth: int, nb=dt(1, 1, 2020), na=dt(1, 1, 2035), leaf_nb=dt(1, 1), leaf_na=dt(12, 1)):
    """root -> ica-0 .. ica-{depth-1} -> leaf (depth + 2 certificates)."""
    root_key, root = make_root("root-deep", nb, na)
    inters = []
    prev_key, prev = root_key, root
    for i in range(depth):
        key, cert_ = make_child(f"ica-{i}", prev, prev_key, nb, na, ca=True)
        inters.append(cert_)
        prev_key, prev = key, cert_
    _, leaf = make_child("gw-deep", prev, prev_key, leaf_nb, leaf_na, ca=False)
    return root, inters, leaf


@pytest.mark.parametrize("depth", [0, 1, 10, 11, 40])
def test_chain_length_is_not_capped(depth):
    root, inters, leaf = _linear_chain(depth)
    chains = build_chains(
        [wrap(leaf)], [wrap(c) for c in inters], [wrap(root)], *WINDOW
    )
    assert len(chains) == 1
    assert len(chains[0].certs) == depth + 2
    assert chains[0].valid_from == dt(1, 1)
    assert chains[0].valid_until == dt(12, 1)
    segments = coverage_segments(chains, *WINDOW)
    assert [s.chain_ids for s in segments] == [(0,)]


def test_deep_chain_coverage_uses_common_validity():
    # Every certificate has a different start/end; coverage is their intersection.
    root_key, root = make_root("root-deep", dt(1, 1, 2020), dt(1, 1, 2035))
    k1, ica1 = make_child("ica-1", root, root_key, dt(2, 1), dt(11, 1), ca=True)
    k2, ica2 = make_child("ica-2", ica1, k1, dt(3, 1), dt(10, 1), ca=True)
    k3, ica3 = make_child("ica-3", ica2, k2, dt(4, 1), dt(9, 1), ca=True)
    _, leaf = make_child("gw-deep", ica3, k3, dt(1, 1), dt(12, 1), ca=False)
    chains = build_chains(
        [wrap(leaf)], [wrap(c) for c in (ica1, ica2, ica3)], [wrap(root)], *WINDOW
    )
    assert len(chains) == 1
    assert chains[0].valid_from == dt(4, 1)  # last notBefore among certs, in window
    assert chains[0].valid_until == dt(9, 1)  # first notAfter among certs
    assert len(chains[0].certs) == 5


def test_cert_listed_as_root_and_intermediate_yields_no_duplicate_fingerprints(pki):
    root_key, root = pki["root"]
    ica_key, ica = pki["ica"]
    root_wrap = wrap(root, "root-a")
    ica_wrap = wrap(ica, "ica-a")
    # The same root object is submitted both as trusted root and as an
    # intermediate (cross-signing setups do this routinely).
    chains = build_chains(
        [wrap(pki["leaf1"])], [ica_wrap, root_wrap], [root_wrap], *WINDOW
    )
    assert chains
    for ch in chains:
        fps = [c.fingerprint for c in ch.certs]
        assert len(fps) == len(set(fps))
        assert fps[-1] == root_wrap.fingerprint
    # Exactly one canonical leaf->ica->root chain, not a duplicated variant.
    assert {tuple(c.subject for c in ch.certs) for ch in chains} == {
        ("CN=gw-1", "CN=ica-a", "CN=root-a")
    }


def test_root_used_as_intermediate_can_reach_another_trusted_root():
    # X is self-signed (cluster trusts it directly) and is also cross-signed by
    # root-b; leaf-y chains through X to root-b.
    x_key, x_self = make_root("X", dt(1, 1, 2020), dt(1, 1, 2035))
    b_key, root_b = make_root("root-b", dt(1, 1, 2020), dt(1, 1, 2035))
    _, x_cross = make_child(
        "X", root_b, b_key, dt(1, 1, 2020), dt(1, 1, 2035), ca=True, key=x_key
    )
    _, leaf = make_child("gw-y", x_cross, x_key, dt(1, 1), dt(12, 1), ca=False)
    chains = build_chains(
        [wrap(leaf)],
        [wrap(x_self, "X-self"), wrap(x_cross, "X-cross")],
        [wrap(x_self, "X"), wrap(root_b, "root-b")],
        *WINDOW,
    )
    subjects = [tuple(c.subject for c in ch.certs) for ch in chains]
    # Direct trust path: leaf -> X (self-signed trusted root).
    assert ("CN=gw-y", "CN=X") in subjects
    # Cross-signed path: leaf -> X (cross-signed) -> root-b.
    assert ("CN=gw-y", "CN=X", "CN=root-b") in subjects
    # Both distinct X certificates (same subject/key) are usable as the hop.
    assert ("CN=gw-y", "CN=X", "CN=X", "CN=root-b") in subjects
    # Every path reaching root-b has that trusted root last.
    for ch in chains:
        if ch.certs[-1].subject == "CN=root-b":
            assert ch.certs[-1].fingerprint == wrap(root_b).fingerprint
    for ch in chains:
        fps = [c.fingerprint for c in ch.certs]
        assert len(fps) == len(set(fps))


def test_same_cert_submitted_twice_is_not_duplicated(pki):
    root_key, root = pki["root"]
    ica_key, ica = pki["ica"]
    chains = build_chains(
        [wrap(pki["leaf1"]), wrap(pki["leaf1"])],
        [wrap(ica, "a"), wrap(ica, "b")],
        [wrap(root, "r1"), wrap(root, "r2")],
        *WINDOW,
    )
    assert len(chains) == 1
    assert len(chains[0].certs) == 3


def test_leaf_that_is_the_trusted_root_is_a_single_cert_chain():
    root_key, root = make_root("root-pin", dt(1, 1, 2020), dt(1, 1, 2035))
    chains = build_chains([wrap(root, "pinned")], [], [wrap(root, "root-pin")], *WINDOW)
    assert len(chains) == 1
    assert [c.subject for c in chains[0].certs] == ["CN=root-pin"]
    assert chains[0].valid_from == dt(1, 1)  # clipped to window
    assert chains[0].valid_until == dt(12, 1)


def test_chain_numbering_is_deterministic():
    root, inters, leaf = _linear_chain(3)
    args = ([wrap(leaf)], [wrap(c) for c in inters], [wrap(root)], *WINDOW)
    first = [[c.fingerprint for c in ch.certs] for ch in build_chains(*args)]
    for _ in range(5):
        assert [[c.fingerprint for c in ch.certs] for ch in build_chains(*args)] == first


# ---------------------------------------------------------------------------
# API level
# ---------------------------------------------------------------------------


def _request(pki, window=None, roots=None, clusters=None):
    roots = roots if roots is not None else [pki["root"][1]]
    window = window or {"start": "2026-01-01T00:00:00Z", "end": "2026-12-01T00:00:00Z"}
    if clusters is None:
        clusters = [
            {
                "name": "cluster-east",
                "trusted_roots": [{"name": "root-a", "pem": pem(r)} for r in roots],
            }
        ]
    return {
        "window": window,
        "leaf_certificates": [
            {"name": "gw-1", "pem": pem(pki["leaf1"])},
            {"name": "gw-2", "pem": pem(pki["leaf2"])},
        ],
        "intermediate_certificates": [{"name": "ica-a", "pem": pem(pki["ica"][1])}],
        "clusters": clusters,
    }


def test_api_full_coverage_with_handover(pki):
    client = TestClient(app)
    resp = client.post("/check", json=_request(pki))
    assert resp.status_code == 200, resp.text
    body = resp.json()
    cluster = body["clusters"][0]
    assert cluster["name"] == "cluster-east"
    assert cluster["full_coverage"] is True
    assert cluster["gaps"] == []
    assert [(s["start"], s["end"], [c["id"] for c in s["chains"]]) for s in cluster["timeline"]] == [
        ("2026-01-01T00:00:00Z", "2026-05-01T00:00:00Z", ["chain-1"]),
        ("2026-05-01T00:00:00Z", "2026-06-01T00:00:00Z", ["chain-1", "chain-2"]),
        ("2026-06-01T00:00:00Z", "2026-12-01T00:00:00Z", ["chain-2"]),
    ]
    chain1 = cluster["chains"][0]
    assert chain1["names"] == ["gw-1", "ica-a", "root-a"]
    assert len(chain1["fingerprints"]) == 3
    assert chain1["valid_from"] == "2026-01-01T00:00:00Z"
    assert chain1["valid_until"] == "2026-06-01T00:00:00Z"


def test_api_per_cluster_results(pki):
    _, other_root = make_root("root-b", dt(1, 1, 2020), dt(1, 1, 2030))
    clusters = [
        {"name": "east", "trusted_roots": [{"pem": pem(pki["root"][1])}]},
        {"name": "west", "trusted_roots": [{"pem": pem(other_root)}]},
    ]
    client = TestClient(app)
    resp = client.post("/check", json=_request(pki, clusters=clusters))
    assert resp.status_code == 200
    east, west = resp.json()["clusters"]
    assert east["full_coverage"] is True
    assert west["full_coverage"] is False
    assert west["chains"] == []
    assert west["gaps"] == [{"start": "2026-01-01T00:00:00Z", "end": "2026-12-01T00:00:00Z"}]


def test_api_deep_chain_and_cross_signed_root(pki):
    """End-to-end: a long chain covers fully and no chain repeats a fingerprint."""
    root, inters, leaf = _linear_chain(12)
    x_key, x_self = make_root("X", dt(1, 1, 2020), dt(1, 1, 2035))
    b_key, root_b = make_root("root-b", dt(1, 1, 2020), dt(1, 1, 2035))
    _, x_cross = make_child("X", root_b, b_key, dt(1, 1, 2020), dt(1, 1, 2035), ca=True, key=x_key)
    _, leaf_y = make_child("gw-y", x_cross, x_key, dt(1, 1), dt(12, 1), ca=False)

    payload = {
        "window": {"start": "2026-01-01T00:00:00Z", "end": "2026-12-01T00:00:00Z"},
        "leaf_certificates": [
            {"name": "gw-deep", "pem": pem(leaf)},
            {"name": "gw-y", "pem": pem(leaf_y)},
        ],
        "intermediate_certificates": [
            {"name": f"ica-{i}", "pem": pem(c)} for i, c in enumerate(inters)
        ]
        + [
            {"name": "X-self", "pem": pem(x_self)},
            {"name": "X-cross", "pem": pem(x_cross)},
        ],
        "clusters": [
            {"name": "deep", "trusted_roots": [{"name": "root-deep", "pem": pem(root)}]},
            {
                "name": "cross",
                "trusted_roots": [
                    {"name": "X", "pem": pem(x_self)},
                    {"name": "root-b", "pem": pem(root_b)},
                ],
            },
        ],
    }
    client = TestClient(app)
    resp = client.post("/check", json=payload)
    assert resp.status_code == 200, resp.text
    deep, cross = resp.json()["clusters"]

    assert deep["full_coverage"] is True
    assert deep["gaps"] == []
    assert [len(ch["fingerprints"]) for ch in deep["chains"]] == [14]  # leaf + 12 + root
    assert [ch["id"] for ch in deep["chains"]] == ["chain-1"]

    assert cross["full_coverage"] is True
    chain_lengths = sorted(len(ch["fingerprints"]) for ch in cross["chains"])
    # gw-y->X ; gw-y->X->root-b ; and -- since both X certs share a key --
    # gw-y->X-self->X-cross->root-b, also a genuine hop-by-hop valid path.
    assert chain_lengths == [2, 3, 4]
    roots_reached = {ch["subjects"][-1] for ch in cross["chains"]}
    assert roots_reached == {"CN=X", "CN=root-b"}
    for ch in cross["chains"]:
        assert len(ch["fingerprints"]) == len(set(ch["fingerprints"]))
        for seg_ref in [
            ref for seg in cross["timeline"] for ref in seg["chains"] if ref["id"] == ch["id"]
        ]:
            assert seg_ref["fingerprints"] == ch["fingerprints"]
    # Chain ids are numbered in sorted chain order, starting at chain-1.
    assert [ch["id"] for ch in cross["chains"]] == ["chain-1", "chain-2", "chain-3"]


def test_api_rejects_bad_pem(pki):
    payload = _request(pki)
    payload["leaf_certificates"][0]["pem"] = "-----BEGIN CERTIFICATE-----\\nbm90\\n-----END CERTIFICATE-----"
    client = TestClient(app)
    resp = client.post("/check", json=payload)
    assert resp.status_code == 422


def test_api_rejects_inverted_window(pki):
    client = TestClient(app)
    resp = client.post(
        "/check",
        json=_request(pki, window={"start": "2026-12-01T00:00:00Z", "end": "2026-01-01T00:00:00Z"}),
    )
    assert resp.status_code == 422


def test_api_window_with_offset_is_normalized(pki):
    client = TestClient(app)
    resp = client.post(
        "/check",
        json=_request(
            pki,
            window={"start": "2026-01-01T08:00:00+08:00", "end": "2026-12-01T08:00:00+08:00"},
        ),
    )
    assert resp.status_code == 200
    assert resp.json()["window"] == {
        "start": "2026-01-01T00:00:00Z",
        "end": "2026-12-01T00:00:00Z",
    }
