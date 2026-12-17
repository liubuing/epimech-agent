from __future__ import annotations

import io
import json
import urllib.error
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

from epifoundation.agent.connectors import (
    DEFAULT_ALLOWED_DOMAINS,
    OPTIONAL_CONNECTOR_NAMES,
    ConnectorConfigurationError,
    ConnectorRegistry,
    HTTPFetchError,
    LocalConnector,
    SecureHttpClient,
    build_quality_report,
    sha256_bytes,
    sha256_file,
)
from epifoundation.agent.evidence import EvidenceStore
from epifoundation.agent.memory import MemoryStore
from epifoundation.agent.schemas import DataQualityReport, EvidenceRecord, ModelRecord


class FakeResponse:
    def __init__(self, body: bytes, *, status: int = 200, headers: dict[str, str] | None = None, url: str = "https://example.com/data"):
        self.body = body
        self.status = status
        self.headers = headers or {}
        self.url = url
        self._stream = io.BytesIO(body)

    def read(self, size: int = -1) -> bytes:
        return self._stream.read(size)

    def getcode(self) -> int:
        return self.status

    def geturl(self) -> str:
        return self.url

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self._stream.close()


class FakeOpener:
    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []

    def open(self, request, timeout=None):
        self.requests.append((request, timeout))
        if not self.responses:
            raise AssertionError("Unexpected HTTP request")
        response = self.responses.pop(0)
        if isinstance(response, BaseException):
            raise response
        return response


def _write_pickle_marker(path: str) -> None:
    Path(path).write_text("executed", encoding="utf-8")


class _PicklePayload:
    def __init__(self, marker: str):
        self.marker = marker

    def __reduce__(self):
        return _write_pickle_marker, (self.marker,)


def test_default_registry_is_offline_and_optional_sources_require_opt_in(tmp_path):
    registry = ConnectorRegistry(tmp_path / "cache")
    registry.register_defaults()

    assert set(OPTIONAL_CONNECTOR_NAMES).issubset(registry.names())
    assert {"local", "synthetic", "owid", "huggingface", "nasa_power"}.issubset(registry.names())
    assert "promed" not in registry.names()
    assert "fao" not in registry.names()
    assert all(not registry.get(name).enabled for name in OPTIONAL_CONNECTOR_NAMES)
    assert all(not registry.status(name)["configured"] for name in ("eppo", "cdc_socrata"))

    with pytest.raises(ConnectorConfigurationError):
        registry.sync("who_gho", indicator_code="NCD_CCS_10")
    with pytest.raises(KeyError):
        registry.get("promed")
    with pytest.raises(ValueError):
        registry.register(registry.get("local"))

    registry.configure("who_gho", enabled=True)
    assert registry.status("who_gho")["enabled"] is True
    registry.configure("eppo", enabled=True)
    assert registry.status("eppo")["enabled"] is True
    assert registry.status("eppo")["configured"] is False


@pytest.mark.parametrize(
    ("filename", "payload", "expected_rows"),
    [
        ("data.csv", b"date,value,note\n2026-12-17,1.0,ok\n2026-12-18,,missing\n", 2),
        ("data.json", b'{"date":"2026-12-18","value":1,"missing":null}', 1),
        ("data.npz", None, 3),
    ],
)
def test_local_connector_supports_safe_formats_and_hashes(tmp_path, filename, payload, expected_rows):
    path = tmp_path / filename
    if payload is None:
        np.savez(path, values=np.array([1.0, np.nan, 3.0]), labels=np.array(["a", "b", "c"]))
    else:
        path.write_bytes(payload)

    result = LocalConnector(tmp_path / "cache").sync(path=str(path), license="CC0")
    assert result.path == str(path.resolve())
    assert result.content_hash == sha256_file(path)
    assert result.version == result.content_hash[:16]
    assert result.row_count == expected_rows
    assert result.license == "CC0"
    assert 0.0 <= result.quality.completeness <= 1.0
    assert 0.0 <= result.quality.validity <= 1.0
    assert result.quality.source_lag_hours is not None
    assert result.metadata["provenance"]["content_hash"] == result.content_hash


def test_local_npz_never_unpickles_object_arrays(tmp_path):
    marker = tmp_path / "executed.txt"
    path = tmp_path / "unsafe.npz"
    np.savez(path, payload=np.array([_PicklePayload(str(marker))], dtype=object))

    result = LocalConnector(tmp_path / "cache").sync(path=str(path))
    assert not marker.exists()
    assert any("without unpickling" in warning for warning in result.warnings)
    assert result.metadata["inspection"]["skipped_arrays"] == ["payload"]


def test_synthetic_connector_is_deterministic_cacheable_and_pickle_free(tmp_path):
    from epifoundation.agent.connectors import SyntheticConnector

    synthetic = SyntheticConnector(tmp_path / "cache")
    path = tmp_path / "synthetic.npz"
    first = synthetic.sync(n_samples=2, n_regions=3, history_len=4, horizon=2, seed=9, output_path=path)
    second = synthetic.sync(n_samples=2, n_regions=3, history_len=4, horizon=2, seed=9, output_path=path)

    assert first.version == second.version
    assert first.content_hash == second.content_hash
    assert first.cache_hit is False
    assert second.cache_hit is True
    assert first.quality.completeness == 1.0
    assert first.quality.validity == 1.0
    with np.load(path, allow_pickle=False) as arrays:
        assert arrays["history"].shape == (2, 4, 3, 8)
        assert arrays["intervention_names"].dtype.kind == "U"


def test_http_client_retries_caches_and_revalidates_with_etag(tmp_path):
    body = b'{"date":"2026-12-18","value":1}'
    opener = FakeOpener(
        [
            urllib.error.HTTPError("https://example.com/data", 500, "server error", {}, io.BytesIO(b"")),
            FakeResponse(body, headers={"ETag": '"v1"', "Last-Modified": "Wed, 18 Dec 2026 00:00:00 GMT"}),
            urllib.error.HTTPError("https://example.com/data", 304, "not modified", {}, io.BytesIO(b"")),
        ]
    )
    client = SecureHttpClient(tmp_path / "http", allowed_domains={"example.com"}, retries=1, backoff_seconds=0, opener=opener)

    first = client.get("https://example.com/data", source="unit-test", license="CC0")
    second = client.get("https://example.com/data")
    third = client.get("https://example.com/data", force=True)

    assert first.content_hash == sha256_bytes(body)
    assert first.cache_hit is False
    assert second.cache_hit is True
    assert third.revalidated is True
    assert len(opener.requests) == 3
    assert opener.requests[2][0].get_header("If-none-match") == '"v1"'
    metadata = client.cache_metadata("https://example.com/data")
    assert metadata["source"] == "unit-test"
    assert metadata["license"] == "CC0"
    assert metadata["etag"] == '"v1"'
    assert metadata["content_hash"] == sha256_bytes(body)


def test_http_client_rejects_unlisted_hosts_credentials_http_and_bad_redirects(tmp_path):
    client = SecureHttpClient(tmp_path / "http", allowed_domains={"example.com"})
    for url in (
        "https://evil.example/data",
        "http://example.com/data",
        "https://user:pass@example.com/data",
        "https://example.com:8443/data",
        "https://example.com.evil.test/data",
    ):
        with pytest.raises(ValueError):
            client.get(url)

    opener = FakeOpener([FakeResponse(b"{}", url="https://evil.example/data")])
    client = SecureHttpClient(tmp_path / "http", allowed_domains={"example.com"}, opener=opener)
    with pytest.raises(ValueError, match="not allowlisted"):
        client.get("https://example.com/data")


def test_http_client_retries_timeouts_and_enforces_size_limit(tmp_path):
    opener = FakeOpener(
        [
            urllib.error.URLError("timeout"),
            FakeResponse(b"12345"),
        ]
    )
    client = SecureHttpClient(tmp_path / "http", allowed_domains={"example.com"}, retries=1, backoff_seconds=0, max_bytes=4, opener=opener)
    with pytest.raises(HTTPFetchError, match="exceeds"):
        client.get("https://example.com/data")
    assert len(opener.requests) == 2

    opener = FakeOpener([urllib.error.URLError("timeout"), FakeResponse(b"{}")])
    client = SecureHttpClient(tmp_path / "http", allowed_domains={"example.com"}, retries=1, backoff_seconds=0, opener=opener)
    assert client.get("https://example.com/data").body == b"{}"
    assert len(opener.requests) == 2


def test_remote_builtin_connectors_use_whitelisted_urls_and_record_as_of(tmp_path):
    csv_body = b"date,location,cases\n2026-12-17,A,2\n2026-12-18,A,3\n"
    opener = FakeOpener([FakeResponse(csv_body, headers={"ETag": '"owid-v1"'}, url="https://covid.ourworldindata.org/data/owid-covid-data.csv")])
    client = SecureHttpClient(tmp_path / "http", allowed_domains=DEFAULT_ALLOWED_DOMAINS, opener=opener)
    registry = ConnectorRegistry(tmp_path / "cache", http_client=client)
    registry.register_defaults()

    result = registry.sync("owid")
    assert result.source == "owid"
    assert result.data_as_of == "2026-12-18T00:00:00+00:00"
    assert result.etag == '"owid-v1"'
    assert result.row_count == 2
    assert result.metadata["http"]["url"].startswith("https://covid.ourworldindata.org/")
    assert client.cache_metadata("https://covid.ourworldindata.org/data/owid-covid-data.csv")["license"] == "CC BY 4.0"


def test_hugging_face_and_nasa_power_connectors_build_safe_requests(tmp_path):
    hf_body = b"date,cases\n2026-12-18,1\n"
    hf_opener = FakeOpener([FakeResponse(hf_body, url="https://huggingface.co/datasets/EPI-Eval/owid-covid/resolve/main/owid-covid.csv")])
    hf_client = SecureHttpClient(tmp_path / "hf-http", allowed_domains=DEFAULT_ALLOWED_DOMAINS, opener=hf_opener)
    registry = ConnectorRegistry(tmp_path / "cache", http_client=hf_client)
    registry.register_defaults()
    hf = registry.sync("huggingface", repo_id="EPI-Eval/owid-covid", revision="main", filename="owid-covid.csv")
    assert hf.version == "EPI-Eval/owid-covid@main"
    assert hf_opener.requests[0][0].full_url == "https://huggingface.co/datasets/EPI-Eval/owid-covid/resolve/main/owid-covid.csv"
    with pytest.raises(ValueError):
        registry.sync("huggingface", repo_id="../escape", revision="main", filename="x.csv")

    nasa_body = json.dumps({"properties": {"parameter": {"T2M": {"20261217": 1.0, "20261218": 2.0}}}}).encode("utf-8")
    nasa_opener = FakeOpener([FakeResponse(nasa_body, url="https://power.larc.nasa.gov/api/temporal/daily/point")])
    nasa_client = SecureHttpClient(tmp_path / "nasa-http", allowed_domains=DEFAULT_ALLOWED_DOMAINS, opener=nasa_opener)
    registry = ConnectorRegistry(tmp_path / "cache", http_client=nasa_client)
    registry.register_defaults()
    nasa = registry.sync("nasa_power", latitude=39.9, longitude=116.4, start="2026-12-17", end="2026-12-18")
    assert nasa.data_as_of == "2026-12-18"
    assert "latitude=39.9" in nasa_opener.requests[0][0].full_url
    assert "start=20261217" in nasa_opener.requests[0][0].full_url
    with pytest.raises(ValueError):
        registry.sync("nasa_power", latitude=91, longitude=0, start="2026-12-17", end="2026-12-18")


def test_quality_report_metrics_are_bounded_and_explain_unknown_as_of():
    as_of = (datetime.now(timezone.utc) - timedelta(days=10)).isoformat()
    report = build_quality_report(
        source="test",
        version="v1",
        content_hash="a" * 64,
        data_as_of=as_of,
        license="CC0",
        completeness=0.8,
        validity=0.9,
        revision_rate=0.25,
        max_age_days=30,
    )
    assert report.freshness == pytest.approx(2 / 3, abs=0.01)
    assert report.source_lag_hours == pytest.approx(240, abs=1)
    assert report.completeness == 0.8
    assert report.validity == 0.9
    assert report.revision_rate == 0.25
    assert report.warnings

    unknown = build_quality_report(source="test", version="v2", content_hash=None)
    assert unknown.freshness == 0.0
    assert unknown.source_lag_hours is None
    assert any("data_as_of" in warning for warning in unknown.warnings)


def test_evidence_store_hash_search_and_filters(tmp_path):
    db_path = tmp_path / "agent.sqlite"
    with EvidenceStore(db_path) as store:
        first = EvidenceRecord(
            evidence_id="ev-1",
            source_type="dataset",
            source_locator="https://example.com/data.csv",
            version="v1",
            quote="Influenza surveillance snapshot",
            supports=["rising cases"],
            confidence=0.9,
            metadata={"region": "north"},
        )
        stored = store.add(first)
        assert stored.content_hash == store.hash_record(first)
        assert store.verify("ev-1")
        store.add(EvidenceRecord(evidence_id="ev-2", source_type="paper", source_locator="local.pdf", quote="Influenza review", confidence=0.6))
        store.add(EvidenceRecord(evidence_id="ev-3", source_type="dataset", source_locator="local.csv", quote="Dengue data", confidence=0.75))
        store.add(stored)
        assert store.count() == 3

        results = store.search("influenza", limit=10, source_type="dataset", min_confidence=0.8)
        assert [record.evidence_id for record in results] == ["ev-1"]
        assert [record.evidence_id for record in store.search("", source_type="paper")] == ["ev-2"]
        assert store.search("' OR 1=1 --") == []
        assert store.get("missing") is None

        with store._lock, store._connection:
            store._connection.execute("UPDATE evidence SET quote = ? WHERE evidence_id = ?", ("tampered", "ev-1"))
        assert not store.verify("ev-1")
        assert store.delete("ev-3") is True

    with EvidenceStore(db_path) as reopened:
        assert reopened.get("ev-1").quote == "tampered"
        assert reopened.get("ev-3") is None


def test_evidence_store_rejects_invalid_confidence():
    with EvidenceStore() as store:
        with pytest.raises(ValueError):
            store.add(EvidenceRecord(evidence_id="bad", source_type="dataset", source_locator="x", confidence=1.1))


def test_memory_store_crud_and_all_audit_tables(tmp_path):
    db_path = tmp_path / "memory.sqlite"
    artifact = tmp_path / "result.json"
    artifact.write_text('{"ok": true}', encoding="utf-8")
    with MemoryStore(db_path) as memory:
        task = memory.create_task("task-1", "forecast influenza", domain="human", intent="forecast", metadata={"horizon": 2})
        assert task["status"] == "pending"
        assert memory.get_task("task-1", include_steps=True)["steps"] == []

        step = memory.record_step("task-1", "s1", "data.sync", result={"rows": 2}, depends_on=["s0"])
        memory.record_step("task-1", "s1", "data.sync", status="success", result={"rows": 3})
        assert len(memory.list_steps("task-1")) == 1
        assert memory.list_steps("task-1")[0]["result"] == {"rows": 3}
        assert step["depends_on"] == ["s0"]

        call = memory.record_tool_call("task-1", "evidence.search", {"query": "influenza"}, {"ids": ["ev-1"]}, duration_ms=1.5)
        assert call["status"] == "success"
        assert memory.list_tool_calls("task-1")[0]["arguments"] == {"query": "influenza"}

        saved_artifact = memory.add_artifact("task-1", artifact, artifact_type="metrics", metadata={"run": 1})
        assert saved_artifact["content_hash"] == sha256_file(artifact)
        assert len(memory.list_artifacts("task-1")) == 1

        feedback = memory.add_feedback("task-1", 5, "useful")
        assert feedback["rating"] == 5
        assert memory.list_feedbacks("task-1")[0]["comment"] == "useful"
        with pytest.raises(ValueError):
            memory.add_feedback("task-1", 6)

        model = memory.register_model(
            ModelRecord(
                model_id="epimech",
                version="v1",
                checkpoint="model.pt",
                schema_id="weekly-v1",
                target_unit="cases",
                data_version="data-v1",
                metrics={"wape": 0.2},
            )
        )
        assert model["metrics"] == {"wape": 0.2}
        assert memory.get_model("epimech", "v1")["status"] == "candidate"
        assert len(memory.list_models(status="candidate")) == 1

        version = memory.register_data_version(
            "owid",
            "data-v1",
            task_id="task-1",
            content_hash="b" * 64,
            data_as_of="2026-12-18",
            license="CC BY 4.0",
            quality=DataQualityReport(source="owid", version="data-v1", completeness=1.0, validity=1.0),
            metadata={"rows": 10},
        )
        assert version["quality"]["completeness"] == 1.0
        assert len(memory.list_data_versions(source="owid")) == 1

        assert memory.update_task("task-1", status="completed", result={"ok": True})["result"] == {"ok": True}
        assert memory.list_tasks(status="completed")[0]["task_id"] == "task-1"
        tables = {row[0] for row in memory._connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        assert {"tasks", "task_steps", "tool_calls", "artifacts", "feedbacks", "model_registry", "data_versions"}.issubset(tables)

    with MemoryStore(db_path) as reopened:
        assert reopened.get_task("task-1")["status"] == "completed"
        assert reopened.delete_task("task-1") is True
        assert reopened.list_steps("task-1") == []
        assert reopened.list_tool_calls("task-1") == []
        assert reopened.list_artifacts("task-1") == []
        assert reopened.list_feedbacks("task-1") == []
        assert reopened.get_data_version("owid", "data-v1")["task_id"] is None


def test_memory_and_evidence_can_share_one_sqlite_database(tmp_path):
    db_path = tmp_path / "shared.sqlite"
    memory = MemoryStore(db_path)
    evidence = EvidenceStore(db_path)
    try:
        memory.create_task("shared-task", "inspect data")
        evidence.add(EvidenceRecord(evidence_id="shared-ev", source_type="dataset", source_locator="data.csv", quote="cases"))
        assert memory.get_task("shared-task")["text"] == "inspect data"
        assert evidence.get("shared-ev").quote == "cases"
    finally:
        evidence.close()
        memory.close()
