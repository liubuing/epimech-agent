"""Safe, versioned data connectors for the EpiMech agent.

The module deliberately treats every downloaded document as untrusted data.  It
never imports, evaluates, or executes remote content.  NPZ files are inspected
with ``allow_pickle=False`` and object arrays are skipped rather than unpickled.
Remote requests are restricted to an exact host allowlist, including redirects.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field, is_dataclass
from datetime import date, datetime, timezone
from email.utils import parsedate_to_datetime
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

import numpy as np

from .schemas import DataQualityReport, utc_now


DEFAULT_ALLOWED_DOMAINS = frozenset(
    {
        "covid.ourworldindata.org",
        "huggingface.co",
        "cdn-lfs.huggingface.co",
        "cas-bridge.xethub.hf.co",
        "power.larc.nasa.gov",
        "ghoapi.azureedge.net",
        "api.gbif.org",
        "gd.eppo.int",
        "data.cdc.gov",
    }
)

# These sources are intentionally not registered.  Adding either requires an
# explicit future connector with terms-of-use review and tests.
UNREGISTERED_RESTRICTED_SOURCES = frozenset({"promed", "fao"})
OPTIONAL_CONNECTOR_NAMES = ("who_gho", "gbif", "eppo", "cdc_socrata")

_OWID_URL = "https://covid.ourworldindata.org/data/owid-covid-data.csv"
_HF_DEFAULT_REPO = "EPI-Eval/owid-covid"
_HF_DEFAULT_REVISION = "main"
_HF_DEFAULT_FILENAME = "owid-covid.csv"
_NASA_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"
_DATE_KEYS = {"date", "observation_date", "report_date", "updated_date", "timestamp", "time", "datetime"}
_MISSING_STRINGS = {"", "na", "n/a", "nan", "null", "none", "..", "-"}
_CONTROL_CHARS = re.compile(r"[\x00-\x20\x7f]")


class ConnectorError(RuntimeError):
    """Base class for connector failures."""


class ConnectorConfigurationError(ConnectorError):
    """A connector is disabled or lacks required configuration."""


class HTTPFetchError(ConnectorError):
    """A whitelisted HTTP request failed."""


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _json_default(value: Any) -> Any:
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, (set, frozenset, tuple)):
        return list(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)


def _json_dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=_json_default, allow_nan=False)


def _atomic_write_bytes(path: str | Path, payload: bytes) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{destination.name}.", dir=str(destination.parent))
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def _atomic_write_json(path: str | Path, value: Any) -> None:
    _atomic_write_bytes(path, (_json_dumps(value) + "\n").encode("utf-8"))


def _load_json_file(path: str | Path) -> Any:
    def reject_constant(value: str) -> None:
        raise ValueError(f"Non-finite JSON number is not allowed: {value}")

    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle, parse_constant=reject_constant)


def _parse_timestamp(value: Any) -> datetime | None:
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, date):
        parsed = datetime(value.year, value.month, value.day)
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        try:
            parsed = datetime.fromtimestamp(float(value), tz=timezone.utc)
        except (OverflowError, OSError, ValueError):
            return None
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        if re.fullmatch(r"\d{8}", text):
            try:
                parsed = datetime.strptime(text, "%Y%m%d")
            except ValueError:
                return None
        else:
            try:
                parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
            except ValueError:
                try:
                    parsed = parsedate_to_datetime(text)
                except (TypeError, ValueError, OverflowError):
                    return None
    else:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, (float, np.floating)) and math.isnan(float(value)):
        return True
    if isinstance(value, str) and value.strip().lower() in _MISSING_STRINGS:
        return True
    return False


def _clamp_score(value: float) -> float:
    return float(min(1.0, max(0.0, value)))


def build_quality_report(
    *,
    source: str,
    version: str,
    content_hash: str | None,
    data_as_of: str | None = None,
    license: str | None = None,
    completeness: float = 0.0,
    validity: float = 0.0,
    revision_rate: float = 0.0,
    warnings: Iterable[str] | None = None,
    max_age_days: float = 30.0,
    retrieved_at: str | None = None,
) -> DataQualityReport:
    """Build a normalized quality report with explicit, bounded metrics."""

    if max_age_days <= 0:
        raise ValueError("max_age_days must be positive")
    retrieved = retrieved_at or utc_now()
    retrieved_dt = _parse_timestamp(retrieved) or datetime.now(timezone.utc)
    as_of_dt = _parse_timestamp(data_as_of)
    messages = list(dict.fromkeys(str(item) for item in (warnings or []) if str(item)))
    source_lag: float | None = None
    freshness = 0.0
    if as_of_dt is None:
        messages.append("data_as_of is unknown; freshness cannot be established from source publication time.")
    else:
        source_lag = (retrieved_dt - as_of_dt).total_seconds() / 3600.0
        if source_lag < 0:
            messages.append("data_as_of is in the future relative to retrieval; check source clocks and date parsing.")
            source_lag = 0.0
        age_days = source_lag / 24.0
        freshness = _clamp_score(1.0 - age_days / float(max_age_days))
        if freshness < 0.5:
            messages.append(f"Data is older than the {max_age_days:g}-day freshness window.")

    completeness = _clamp_score(float(completeness))
    validity = _clamp_score(float(validity))
    revision_rate = _clamp_score(float(revision_rate))
    if completeness < 0.9:
        messages.append(f"Completeness is low ({completeness:.3f}).")
    if validity < 0.9:
        messages.append(f"Validity is low ({validity:.3f}).")
    return DataQualityReport(
        source=source,
        version=version,
        retrieved_at=retrieved,
        data_as_of=data_as_of,
        freshness=freshness,
        completeness=completeness,
        validity=validity,
        revision_rate=revision_rate,
        source_lag_hours=source_lag,
        content_hash=content_hash,
        license=license,
        warnings=messages,
    )


def _inspect_csv(path: Path, max_rows: int | None = None) -> dict[str, Any]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        sample = handle.read(8192)
        handle.seek(0)
        if not sample:
            raise ValueError("CSV file is empty")
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
        except csv.Error:
            dialect = csv.excel
        reader = csv.reader(handle, dialect)
        try:
            columns = [item.strip() for item in next(reader)]
        except StopIteration as exc:
            raise ValueError("CSV file has no header") from exc
        if not columns or any(not column for column in columns):
            raise ValueError("CSV header contains an empty column name")
        if len(set(columns)) != len(columns):
            raise ValueError("CSV header contains duplicate column names")

        row_count = 0
        missing_cells = 0
        numeric_counts = [0] * len(columns)
        nonnumeric_counts = [0] * len(columns)
        nonfinite_cells = 0
        malformed_rows = 0
        latest: datetime | None = None
        date_indexes = [index for index, name in enumerate(columns) if name.lower() in _DATE_KEYS]
        sampled = False

        for row in reader:
            if max_rows is not None and row_count >= max_rows:
                sampled = True
                break
            row_count += 1
            if len(row) != len(columns):
                malformed_rows += 1
            cells = (row + [""] * len(columns))[: len(columns)]
            for index, raw_value in enumerate(cells):
                value = raw_value.strip()
                if _is_missing(value):
                    missing_cells += 1
                    continue
                try:
                    number = float(value)
                except ValueError:
                    nonnumeric_counts[index] += 1
                else:
                    numeric_counts[index] += 1
                    if not math.isfinite(number):
                        nonfinite_cells += 1
            for index in date_indexes:
                parsed = _parse_timestamp(cells[index])
                if parsed is not None and (latest is None or parsed > latest):
                    latest = parsed

    total_cells = row_count * len(columns)
    mostly_numeric = [numeric > 0 and numeric >= nonnumeric for numeric, nonnumeric in zip(numeric_counts, nonnumeric_counts)]
    invalid_numeric = sum(nonnumeric for index, nonnumeric in enumerate(nonnumeric_counts) if mostly_numeric[index])
    invalid_cells = invalid_numeric + nonfinite_cells + malformed_rows
    completeness = 1.0 - missing_cells / total_cells if total_cells else 0.0
    validity = 1.0 - invalid_cells / total_cells if total_cells else 0.0
    warnings = []
    if sampled:
        warnings.append(f"CSV quality metrics use the first {max_rows} rows; data_as_of may be approximate.")
    if malformed_rows:
        warnings.append(f"{malformed_rows} CSV rows did not match the header width.")
    return {
        "completeness": _clamp_score(completeness),
        "validity": _clamp_score(validity),
        "row_count": row_count,
        "column_count": len(columns),
        "columns": columns,
        "data_as_of": latest.isoformat() if latest else None,
        "warnings": warnings,
    }


def _inspect_json(path: Path, max_nodes: int = 1_000_000) -> dict[str, Any]:
    payload = _load_json_file(path)
    stack: list[Any] = [payload]
    nodes = 0
    leaf_nodes = 0
    missing = 0
    invalid = 0
    latest: datetime | None = None
    truncated = False
    while stack:
        value = stack.pop()
        nodes += 1
        if nodes > max_nodes:
            truncated = True
            break
        if isinstance(value, dict):
            if not value:
                leaf_nodes += 1
            for key, item in value.items():
                if str(key).lower() in _DATE_KEYS:
                    parsed = _parse_timestamp(item)
                    if parsed is not None and (latest is None or parsed > latest):
                        latest = parsed
                stack.append(item)
        elif isinstance(value, list):
            if not value:
                leaf_nodes += 1
            stack.extend(value)
        else:
            leaf_nodes += 1
            if _is_missing(value):
                missing += 1
            elif isinstance(value, float) and not math.isfinite(value):
                invalid += 1
            elif not isinstance(value, (str, int, float, bool)):
                invalid += 1

    total = max(leaf_nodes, 1)
    warnings = []
    if truncated:
        warnings.append(f"JSON quality metrics stopped after {max_nodes} nodes.")
    return {
        "completeness": _clamp_score(1.0 - missing / total),
        "validity": _clamp_score(1.0 - invalid / total),
        "row_count": len(payload) if isinstance(payload, list) else 1,
        "column_count": len(payload) if isinstance(payload, dict) else None,
        "data_as_of": latest.isoformat() if latest else None,
        "warnings": warnings,
    }


def _inspect_npz(path: Path, max_expanded_bytes: int) -> dict[str, Any]:
    with zipfile.ZipFile(path) as archive:
        infos = archive.infolist()
        if len(infos) > 10_000:
            raise ValueError("NPZ archive contains too many members")
        expanded = sum(item.file_size for item in infos)
        if expanded > max_expanded_bytes:
            raise ValueError("NPZ archive exceeds the allowed expanded size")

    total_values = 0
    missing_values = 0
    invalid_values = 0
    skipped_arrays: list[str] = []
    row_count: int | None = None
    with np.load(path, allow_pickle=False) as data:
        for key in data.files:
            try:
                array = data[key]
            except ValueError as exc:
                if "Object arrays cannot be loaded" in str(exc):
                    skipped_arrays.append(key)
                    continue
                raise
            if row_count is None and array.ndim > 0:
                row_count = int(array.shape[0])
            if array.dtype.kind in "biufc":
                values = int(array.size)
                total_values += values
                if array.dtype.kind == "f":
                    missing_values += int(np.isnan(array).sum())
                    invalid_values += int(np.isinf(array).sum())
                elif array.dtype.kind == "c":
                    missing_values += int(np.isnan(array).sum())
                    invalid_values += int(np.isinf(array).sum())
            elif array.dtype.kind in "US":
                values = int(array.size)
                total_values += values
                if array.dtype.kind == "U":
                    missing_values += int(np.sum(np.char.str_len(array) == 0))
                else:
                    missing_values += int(np.sum(np.char.str_len(array) == 0))
            elif array.dtype.kind in "Mm":
                values = int(array.size)
                total_values += values
                missing_values += int(np.isnat(array).sum())
            else:
                skipped_arrays.append(key)

    warnings = []
    if skipped_arrays:
        warnings.append("Skipped NPZ object or unsupported arrays without unpickling: " + ", ".join(sorted(skipped_arrays)))
    return {
        "completeness": _clamp_score(1.0 - missing_values / total_values) if total_values else 0.0,
        "validity": _clamp_score(1.0 - invalid_values / total_values) if total_values else 0.0,
        "row_count": row_count,
        "column_count": None,
        "data_as_of": None,
        "warnings": warnings,
        "skipped_arrays": skipped_arrays,
    }


def inspect_data_file(path: str | Path, *, max_rows: int | None = None, max_bytes: int = 512 * 1024 * 1024) -> dict[str, Any]:
    """Inspect a local CSV, TSV, JSON, or NPZ file without executing content."""

    source = Path(path)
    suffix = source.suffix.lower()
    if suffix in {".csv", ".tsv"}:
        return _inspect_csv(source, max_rows=max_rows)
    if suffix == ".json":
        return _inspect_json(source)
    if suffix == ".npz":
        return _inspect_npz(source, max_expanded_bytes=max_bytes * 4)
    raise ValueError(f"Unsupported local data format: {suffix or '<none>'}")


class _WhitelistRedirectHandler(urllib.request.HTTPRedirectHandler):
    def __init__(self, validator: Callable[[str], None]):
        super().__init__()
        self._validator = validator
        self.max_redirections = 5
        self.max_repeats = 2

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: ANN001
        self._validator(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


@dataclass
class HTTPResult:
    body: bytes
    url: str
    final_url: str
    status: int
    headers: dict[str, str]
    retrieved_at: str
    cache_hit: bool
    revalidated: bool
    content_hash: str
    manifest_path: Path
    manifest: dict[str, Any]

    @property
    def etag(self) -> str | None:
        return self.headers.get("etag") or self.manifest.get("etag")

    @property
    def last_modified(self) -> str | None:
        return self.headers.get("last-modified") or self.manifest.get("last_modified")

    def to_dict(self) -> dict[str, Any]:
        return {
            "url": self.url,
            "final_url": self.final_url,
            "status": self.status,
            "headers": dict(self.headers),
            "retrieved_at": self.retrieved_at,
            "last_checked": self.manifest.get("last_checked"),
            "cache_hit": self.cache_hit,
            "revalidated": self.revalidated,
            "content_hash": self.content_hash,
            "etag": self.etag,
            "last_modified": self.last_modified,
            "manifest_path": str(self.manifest_path),
        }


class SecureHttpClient:
    """Small urllib client with host allowlisting, caching, and validators."""

    def __init__(
        self,
        cache_dir: str | Path | None = None,
        *,
        allowed_domains: Iterable[str] = DEFAULT_ALLOWED_DOMAINS,
        timeout: float = 30.0,
        retries: int = 2,
        backoff_seconds: float = 0.1,
        cache_ttl_seconds: float = 24 * 3600.0,
        max_bytes: int = 512 * 1024 * 1024,
        allow_http: bool = False,
        opener: Any | None = None,
    ):
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        if retries < 0:
            raise ValueError("retries must be non-negative")
        if cache_ttl_seconds < 0:
            raise ValueError("cache_ttl_seconds must be non-negative")
        if max_bytes <= 0:
            raise ValueError("max_bytes must be positive")
        self.cache_dir = Path(cache_dir) if cache_dir is not None else Path.home() / ".cache" / "epifoundation" / "http"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.allowed_domains = frozenset(str(item).strip().lower().rstrip(".") for item in allowed_domains if str(item).strip())
        self.timeout = float(timeout)
        self.retries = int(retries)
        self.backoff_seconds = float(backoff_seconds)
        self.cache_ttl_seconds = float(cache_ttl_seconds)
        self.max_bytes = int(max_bytes)
        self.allow_http = bool(allow_http)
        if opener is None:
            opener = urllib.request.build_opener(_WhitelistRedirectHandler(self.validate_url))
        self._opener = opener

    @staticmethod
    def _domain_matches(hostname: str, pattern: str) -> bool:
        if pattern.startswith("."):
            return hostname.endswith(pattern) and hostname != pattern[1:]
        return hostname == pattern

    def validate_url(self, url: str, domains: Iterable[str] | None = None) -> str:
        """Validate a URL and return it without a fragment.

        The default is HTTPS-only.  ``allow_http=True`` is intended solely for
        explicit local testing and still requires an exact allowlisted host.
        """

        if not isinstance(url, str) or not url or _CONTROL_CHARS.search(url):
            raise ValueError("URL must be a non-empty string without control characters or whitespace")
        parsed = urllib.parse.urlsplit(url)
        scheme = parsed.scheme.lower()
        if scheme != "https" and not (self.allow_http and scheme == "http"):
            raise ValueError("Only HTTPS URLs are allowed" if not self.allow_http else "Only HTTP(S) URLs are allowed")
        if parsed.username is not None or parsed.password is not None:
            raise ValueError("URLs containing credentials are not allowed")
        hostname = (parsed.hostname or "").lower().rstrip(".")
        if not hostname:
            raise ValueError("URL has no hostname")
        try:
            port = parsed.port
        except ValueError as exc:
            raise ValueError("URL has an invalid port") from exc
        allowed_port = port is None or (scheme == "https" and port == 443) or (scheme == "http" and port == 80)
        if not allowed_port:
            raise ValueError("Only default HTTP(S) ports are allowed")
        patterns = self.allowed_domains if domains is None else frozenset(str(item).strip().lower().rstrip(".") for item in domains)
        if not any(self._domain_matches(hostname, pattern) for pattern in patterns):
            raise ValueError(f"HTTP domain is not allowlisted: {hostname}")
        return urllib.parse.urldefrag(url)[0]

    def _cache_paths(self, url: str) -> tuple[Path, Path]:
        key = sha256_bytes(("GET\0" + url).encode("utf-8"))
        base = self.cache_dir / key
        return base.with_suffix(".body"), base.with_suffix(".meta.json")

    def _load_cache(self, url: str) -> tuple[bytes, dict[str, Any]] | None:
        body_path, manifest_path = self._cache_paths(url)
        try:
            manifest = _load_json_file(manifest_path)
            payload = body_path.read_bytes()
            if len(payload) > self.max_bytes:
                return None
            if not isinstance(manifest, dict) or manifest.get("content_hash") != sha256_bytes(payload):
                return None
            return payload, manifest
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            return None

    def _write_cache(self, url: str, payload: bytes, manifest: dict[str, Any]) -> Path:
        body_path, manifest_path = self._cache_paths(url)
        _atomic_write_bytes(body_path, payload)
        _atomic_write_json(manifest_path, manifest)
        return manifest_path

    def cache_metadata(self, url: str) -> dict[str, Any] | None:
        validated = self.validate_url(url)
        cached = self._load_cache(validated)
        return dict(cached[1]) if cached else None

    def update_metadata(self, url: str, **values: Any) -> dict[str, Any] | None:
        validated = self.validate_url(url)
        cached = self._load_cache(validated)
        if cached is None:
            return None
        manifest = cached[1]
        manifest.update({key: value for key, value in values.items() if value is not None})
        _atomic_write_json(self._cache_paths(validated)[1], manifest)
        return dict(manifest)

    @staticmethod
    def _response_headers(headers: Any) -> dict[str, str]:
        if hasattr(headers, "items"):
            return {str(key).lower(): str(value) for key, value in headers.items()}
        return {}

    @staticmethod
    def _read_limited(response: Any, limit: int) -> bytes:
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = response.read(min(64 * 1024, limit - total + 1))
            if not chunk:
                break
            total += len(chunk)
            if total > limit:
                raise HTTPFetchError(f"HTTP response exceeds the {limit}-byte limit")
            chunks.append(chunk)
        return b"".join(chunks)

    def _not_modified(self, url: str, cached: tuple[bytes, dict[str, Any]], status: int) -> HTTPResult:
        payload, old_manifest = cached
        now = utc_now()
        manifest = dict(old_manifest)
        manifest.update({"last_checked": now, "revalidated": True, "status": status})
        manifest_path = self._write_cache(url, payload, manifest)
        return HTTPResult(
            body=payload,
            url=url,
            final_url=str(manifest.get("final_url") or url),
            status=status,
            headers={key: manifest.get(key, "") for key in ("etag", "last-modified", "content-type") if manifest.get(key)},
            retrieved_at=str(manifest.get("retrieved_at") or now),
            cache_hit=True,
            revalidated=True,
            content_hash=sha256_bytes(payload),
            manifest_path=manifest_path,
            manifest=manifest,
        )

    def get(
        self,
        url: str,
        *,
        headers: Mapping[str, str] | None = None,
        force: bool = False,
        source: str | None = None,
        license: str | None = None,
        version: str | None = None,
        data_as_of: str | None = None,
        max_bytes: int | None = None,
    ) -> HTTPResult:
        url = self.validate_url(url)
        limit = int(max_bytes or self.max_bytes)
        if limit <= 0:
            raise ValueError("max_bytes must be positive")
        cached = self._load_cache(url)
        request_headers = {str(key): str(value) for key, value in (headers or {}).items() if str(key).lower() not in {"host", "content-length"}}
        request_headers.setdefault("User-Agent", "EpiMech-Agent-DataConnector/0.1")
        request_headers.setdefault("Accept", "application/json, text/csv, application/octet-stream;q=0.9, */*;q=0.1")
        request_headers.setdefault("Accept-Encoding", "identity")

        if cached is not None:
            manifest = cached[1]
            checked_at = _parse_timestamp(manifest.get("last_checked") or manifest.get("retrieved_at"))
            age = (datetime.now(timezone.utc) - checked_at).total_seconds() if checked_at else float("inf")
            if not force and age <= self.cache_ttl_seconds:
                _, manifest_path = self._cache_paths(url)
                return HTTPResult(
                    body=cached[0],
                    url=url,
                    final_url=str(manifest.get("final_url") or url),
                    status=int(manifest.get("status") or 200),
                    headers={key: str(manifest[key]) for key in ("etag", "last-modified", "content-type", "content-length") if manifest.get(key)},
                    retrieved_at=str(manifest.get("retrieved_at") or utc_now()),
                    cache_hit=True,
                    revalidated=False,
                    content_hash=sha256_bytes(cached[0]),
                    manifest_path=manifest_path,
                    manifest=dict(manifest),
                )
            if manifest.get("etag"):
                request_headers["If-None-Match"] = str(manifest["etag"])
            elif manifest.get("last_modified"):
                request_headers["If-Modified-Since"] = str(manifest["last_modified"])

        last_error: BaseException | None = None
        for attempt in range(self.retries + 1):
            request = urllib.request.Request(url, headers=request_headers, method="GET")
            try:
                with self._opener.open(request, timeout=self.timeout) as response:
                    status = int(getattr(response, "status", None) or response.getcode())
                    if status == 304 and cached is not None:
                        return self._not_modified(url, cached, status)
                    if not 200 <= status < 300:
                        raise HTTPFetchError(f"HTTP {status} for {url}")
                    response_headers = self._response_headers(response.headers)
                    content_length = response_headers.get("content-length")
                    if content_length is not None:
                        try:
                            if int(content_length) > limit:
                                raise HTTPFetchError(f"HTTP response exceeds the {limit}-byte limit")
                        except ValueError as exc:
                            raise HTTPFetchError("Invalid Content-Length header") from exc
                    if response_headers.get("content-encoding", "identity").lower() not in {"", "identity"}:
                        raise HTTPFetchError("Compressed HTTP responses are not accepted")
                    payload = self._read_limited(response, limit)
                    final_url = str(response.geturl() or url)
                    # A custom opener may not enforce redirects; validate the final URL too.
                    self.validate_url(final_url)
                digest = sha256_bytes(payload)
                now = utc_now()
                provenance = {
                    "url": url,
                    "final_url": final_url,
                    "method": "GET",
                    "status": status,
                    "retrieved_at": now,
                    "last_checked": now,
                    "revalidated": False,
                    "content_hash": digest,
                    "size_bytes": len(payload),
                    "etag": response_headers.get("etag"),
                    "last_modified": response_headers.get("last-modified"),
                    "content_type": response_headers.get("content-type"),
                    "source": source,
                    "license": license,
                    "version": version,
                    "data_as_of": data_as_of,
                }
                manifest_path = self._write_cache(url, payload, provenance)
                return HTTPResult(
                    body=payload,
                    url=url,
                    final_url=final_url,
                    status=status,
                    headers=response_headers,
                    retrieved_at=now,
                    cache_hit=False,
                    revalidated=False,
                    content_hash=digest,
                    manifest_path=manifest_path,
                    manifest=provenance,
                )
            except urllib.error.HTTPError as exc:
                if exc.code == 304 and cached is not None:
                    return self._not_modified(url, cached, 304)
                last_error = exc
                retry_after = 0.0
                if exc.headers is not None:
                    try:
                        retry_after = min(5.0, max(0.0, float(exc.headers.get("Retry-After", 0))))
                    except (TypeError, ValueError):
                        retry_after = 0.0
                if exc.code not in {408, 429} and not 500 <= exc.code <= 599:
                    raise HTTPFetchError(f"HTTP {exc.code} for {url}") from exc
                if attempt < self.retries:
                    time.sleep(max(retry_after, self.backoff_seconds * (2**attempt)))
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last_error = exc
                if attempt < self.retries:
                    time.sleep(self.backoff_seconds * (2**attempt))
        raise HTTPFetchError(f"HTTP request failed after {self.retries + 1} attempts: {last_error}") from last_error


@dataclass
class ConnectorResult:
    source: str
    source_type: str
    path: str
    source_url: str
    version: str
    content_hash: str
    data_as_of: str | None
    retrieved_at: str
    license: str | None
    quality: DataQualityReport
    size_bytes: int
    row_count: int | None = None
    cache_hit: bool = False
    etag: str | None = None
    last_modified: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def warnings(self) -> list[str]:
        return list(self.quality.warnings)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "source_type": self.source_type,
            "path": self.path,
            "source_url": self.source_url,
            "version": self.version,
            "content_hash": self.content_hash,
            "data_as_of": self.data_as_of,
            "retrieved_at": self.retrieved_at,
            "license": self.license,
            "size_bytes": self.size_bytes,
            "row_count": self.row_count,
            "cache_hit": self.cache_hit,
            "etag": self.etag,
            "last_modified": self.last_modified,
            "quality": self.quality.to_dict(),
            "warnings": self.warnings,
            "metadata": self.metadata,
        }

    def __getitem__(self, key: str) -> Any:
        return self.to_dict()[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self.to_dict().get(key, default)


class Connector(ABC):
    """Interface implemented by every data source."""

    name = "connector"
    source_type = "dataset"
    description = "Generic data connector"
    license: str | None = None
    enabled = True

    @abstractmethod
    def fetch(self, **kwargs: Any) -> ConnectorResult:
        """Fetch or read data and return a versioned result."""

    def sync(self, **kwargs: Any) -> ConnectorResult:
        return self.fetch(**kwargs)

    def status(self) -> dict[str, Any]:
        return {"name": self.name, "enabled": bool(self.enabled), "configured": True, "description": self.description}


class LocalConnector(Connector):
    name = "local"
    source_type = "local_file"
    description = "Read a local CSV, TSV, JSON, or non-pickle NPZ file"
    license = "unknown"

    def __init__(self, cache_dir: str | Path | None = None, *, max_bytes: int = 512 * 1024 * 1024):
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.max_bytes = int(max_bytes)

    def _manifest_path(self, path: Path) -> Path | None:
        if self.cache_dir is None:
            return None
        key = sha256_bytes(str(path).encode("utf-8"))
        return self.cache_dir / "local" / f"{key}.json"

    def fetch(
        self,
        path: str | Path | None = None,
        *,
        data_path: str | Path | None = None,
        force: bool = False,
        data_as_of: str | None = None,
        license: str | None = None,
        version: str | None = None,
        max_age_days: float = 30.0,
        **_: Any,
    ) -> ConnectorResult:
        selected = path or data_path
        if selected is None:
            raise ConnectorConfigurationError("LocalConnector requires path or data_path")
        source = Path(selected).expanduser()
        if not source.exists():
            raise FileNotFoundError(f"Local data file not found: {source}")
        if not source.is_file():
            raise ValueError(f"Local data path is not a file: {source}")
        source = source.resolve()
        size = source.stat().st_size
        if size > self.max_bytes:
            raise ValueError(f"Local data file exceeds the {self.max_bytes}-byte limit")
        digest = sha256_file(source)
        stats = inspect_data_file(source, max_bytes=self.max_bytes)
        retrieved = utc_now()
        modified = datetime.fromtimestamp(source.stat().st_mtime, tz=timezone.utc)
        as_of = data_as_of or stats.get("data_as_of") or modified.isoformat()
        warnings = list(stats.get("warnings", []))
        if data_as_of is None and stats.get("data_as_of") is None:
            warnings.append("Local file freshness is based on modification time, not source publication time.")
        manifest_path = self._manifest_path(source)
        previous_hash = None
        if manifest_path is not None and manifest_path.exists():
            try:
                previous_hash = _load_json_file(manifest_path).get("content_hash")
            except (OSError, ValueError, TypeError, json.JSONDecodeError):
                previous_hash = None
        revision_rate = 0.0 if previous_hash is None or previous_hash == digest else 1.0
        resolved_version = version or digest[:16]
        quality = build_quality_report(
            source=self.name,
            version=resolved_version,
            content_hash=digest,
            data_as_of=as_of,
            license=license or self.license,
            completeness=stats["completeness"],
            validity=stats["validity"],
            revision_rate=revision_rate,
            warnings=warnings,
            max_age_days=max_age_days,
            retrieved_at=retrieved,
        )
        record = {
            "source": self.name,
            "source_url": source.as_uri(),
            "path": str(source),
            "version": resolved_version,
            "content_hash": digest,
            "data_as_of": as_of,
            "license": license or self.license,
            "retrieved_at": retrieved,
            "quality": quality.to_dict(),
        }
        if manifest_path is not None:
            _atomic_write_json(manifest_path, record)
        return ConnectorResult(
            source=self.name,
            source_type=self.source_type,
            path=str(source),
            source_url=source.as_uri(),
            version=resolved_version,
            content_hash=digest,
            data_as_of=as_of,
            retrieved_at=retrieved,
            license=license or self.license,
            quality=quality,
            size_bytes=size,
            row_count=stats.get("row_count"),
            metadata={"file_mtime": modified.isoformat(), "inspection": stats, "provenance": record},
        )

    def status(self) -> dict[str, Any]:
        return {**super().status(), "configured": False, "requires": ["path"]}


class SyntheticConnector(Connector):
    name = "synthetic"
    source_type = "synthetic"
    description = "Generate deterministic synthetic epidemic data locally"
    license = "MIT"

    def __init__(self, cache_dir: str | Path | None = None):
        self.cache_dir = Path(cache_dir) if cache_dir is not None else Path.home() / ".cache" / "epifoundation" / "synthetic"

    @staticmethod
    def _config_values(
        n_samples: int,
        n_regions: int,
        history_len: int,
        horizon: int,
        seed: int,
        counterfactual_scale: float,
    ) -> dict[str, Any]:
        values = {
            "n_samples": int(n_samples),
            "n_regions": int(n_regions),
            "history_len": int(history_len),
            "horizon": int(horizon),
            "seed": int(seed),
            "counterfactual_scale": float(counterfactual_scale),
        }
        if not 1 <= values["n_samples"] <= 10_000:
            raise ValueError("n_samples must be between 1 and 10000")
        if not 3 <= values["n_regions"] <= 512:
            raise ValueError("n_regions must be between 3 and 512")
        if not 1 <= values["history_len"] <= 1000:
            raise ValueError("history_len must be between 1 and 1000")
        if not 1 <= values["horizon"] <= 365:
            raise ValueError("horizon must be between 1 and 365")
        if not 0.0 <= values["counterfactual_scale"] <= 10.0:
            raise ValueError("counterfactual_scale must be between 0 and 10")
        return values

    def fetch(
        self,
        *,
        n_samples: int = 16,
        n_regions: int = 12,
        history_len: int = 52,
        horizon: int = 8,
        seed: int = 42,
        counterfactual_scale: float = 1.6,
        output_path: str | Path | None = None,
        data_path: str | Path | None = None,
        force: bool = False,
        **_: Any,
    ) -> ConnectorResult:
        from ..data.synthetic import SyntheticConfig, generate_synthetic_dataset

        config_values = self._config_values(n_samples, n_regions, history_len, horizon, seed, counterfactual_scale)
        config_hash = sha256_bytes(_json_dumps({"generator": "epifoundation.synthetic.v1", **config_values}).encode("utf-8"))
        destination = Path(output_path or data_path) if output_path or data_path else self.cache_dir / f"synthetic-{config_hash[:16]}.npz"
        destination = destination.expanduser()
        if destination.suffix.lower() != ".npz":
            raise ValueError("Synthetic output_path must end in .npz")
        destination.parent.mkdir(parents=True, exist_ok=True)
        manifest_path = destination.with_suffix(destination.suffix + ".manifest.json")
        cache_hit = False
        previous_digest = None
        if destination.exists():
            try:
                manifest = _load_json_file(manifest_path)
                if manifest.get("config_hash") == config_hash:
                    previous_digest = manifest.get("content_hash")
                    cache_hit = not force and previous_digest == sha256_file(destination)
            except (OSError, ValueError, TypeError, json.JSONDecodeError):
                previous_digest = None
                cache_hit = False
        if not cache_hit:
            config = SyntheticConfig(**config_values)
            # Generate in an isolated temporary directory.  The project
            # generator uses object arrays internally; only the sanitized copy
            # is ever placed at the requested destination.
            with tempfile.TemporaryDirectory(prefix=".epifoundation-synthetic-", dir=str(destination.parent)) as temporary_dir:
                arrays = generate_synthetic_dataset(config, Path(temporary_dir) / "generated.npz")
            safe_arrays = {key: np.asarray(value, dtype=str) if value.dtype.kind == "O" else value for key, value in arrays.items()}
            descriptor, temporary = tempfile.mkstemp(prefix=f".{destination.name}.", dir=str(destination.parent))
            try:
                with os.fdopen(descriptor, "wb") as handle:
                    np.savez_compressed(handle, **safe_arrays)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(temporary, destination)
            except BaseException:
                try:
                    os.unlink(temporary)
                except FileNotFoundError:
                    pass
                raise
        digest = sha256_file(destination)
        stats = inspect_data_file(destination)
        retrieved = utc_now()
        version = f"synthetic-v1-{config_hash[:16]}"
        quality = build_quality_report(
            source=self.name,
            version=version,
            content_hash=digest,
            data_as_of=retrieved,
            license=self.license,
            completeness=stats["completeness"],
            validity=stats["validity"],
            revision_rate=0.0 if previous_digest is None or previous_digest == digest else 1.0,
            warnings=stats.get("warnings", []),
            retrieved_at=retrieved,
        )
        record = {
            "source": self.name,
            "source_type": self.source_type,
            "source_url": "synthetic://epifoundation/v1",
            "path": str(destination.resolve()),
            "version": version,
            "config_hash": config_hash,
            "content_hash": digest,
            "data_as_of": retrieved,
            "license": self.license,
            "retrieved_at": retrieved,
            "config": config_values,
            "quality": quality.to_dict(),
        }
        _atomic_write_json(manifest_path, record)
        return ConnectorResult(
            source=self.name,
            source_type=self.source_type,
            path=str(destination.resolve()),
            source_url="synthetic://epifoundation/v1",
            version=version,
            content_hash=digest,
            data_as_of=retrieved,
            retrieved_at=retrieved,
            license=self.license,
            quality=quality,
            size_bytes=destination.stat().st_size,
            row_count=stats.get("row_count"),
            cache_hit=cache_hit,
            metadata={"config": config_values, "config_hash": config_hash, "inspection": stats, "provenance": record},
        )


class HTTPConnector(Connector, ABC):
    """Base class for remote JSON/CSV connectors."""

    default_url: str | None = None
    default_enabled = True
    suffix = ".json"

    def __init__(
        self,
        cache_dir: str | Path | None = None,
        *,
        http_client: SecureHttpClient | None = None,
        enabled: bool | None = None,
        **config: Any,
    ):
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.config = dict(config)
        self.enabled = bool(self.config.get("enabled", self.default_enabled) if enabled is None else enabled)
        self.http = http_client or SecureHttpClient(
            (self.cache_dir or Path.home() / ".cache" / "epifoundation") / "http",
            allowed_domains=self.allowed_domains,
            timeout=float(self.config.get("timeout", 30.0)),
            retries=int(self.config.get("retries", 2)),
            cache_ttl_seconds=float(self.config.get("cache_ttl_seconds", 24 * 3600.0)),
            max_bytes=int(self.config.get("max_bytes", 512 * 1024 * 1024)),
        )

    @property
    def allowed_domains(self) -> frozenset[str]:
        return frozenset()

    def configure(self, **values: Any) -> None:
        self.config.update(values)
        if "enabled" in values:
            self.enabled = bool(values["enabled"])

    def is_configured(self) -> bool:
        return True

    def _require_ready(self) -> None:
        if not self.enabled:
            raise ConnectorConfigurationError(f"{self.name} is disabled; explicit configuration and enablement are required")
        if not self.is_configured():
            raise ConnectorConfigurationError(f"{self.name} requires additional configuration")

    def _validate_url(self, url: str) -> str:
        return self.http.validate_url(url, domains=self.allowed_domains)

    def status(self) -> dict[str, Any]:
        cached = None
        if self.default_url:
            try:
                cached = self.http.cache_metadata(self._validate_url(self.default_url))
            except (ValueError, ConnectorError):
                cached = None
        return {
            **super().status(),
            "configured": self.is_configured(),
            "default_url": self.default_url,
            "cache": cached,
        }

    def _fetch(
        self,
        url: str,
        *,
        source: str | None = None,
        license: str | None = None,
        version: str | None = None,
        data_as_of: str | None = None,
        output_path: str | Path | None = None,
        data_path: str | Path | None = None,
        force: bool = False,
        max_age_days: float = 30.0,
        max_rows: int | None = 50_000,
        as_of_extractor: Callable[[bytes], str | None] | None = None,
        extra_metadata: Mapping[str, Any] | None = None,
    ) -> ConnectorResult:
        self._require_ready()
        url = self._validate_url(url)
        previous = self.http.cache_metadata(url)
        result = self.http.get(
            url,
            force=force,
            source=source or self.name,
            license=license or self.license,
            version=version,
            data_as_of=data_as_of,
        )
        destination = Path(output_path or data_path) if output_path or data_path else (self.cache_dir or Path.home() / ".cache" / "epifoundation") / self.name / f"{result.content_hash[:16]}{self.suffix}"
        destination = destination.expanduser()
        _atomic_write_bytes(destination, result.body)
        stats = inspect_data_file(destination, max_rows=max_rows)
        resolved_as_of = data_as_of or (as_of_extractor(result.body) if as_of_extractor else None) or stats.get("data_as_of")
        resolved_version = version or result.content_hash[:16]
        revision_rate = 0.0 if not previous or previous.get("content_hash") == result.content_hash else 1.0
        warnings = list(stats.get("warnings", []))
        if previous and previous.get("content_hash") != result.content_hash:
            warnings.append("Content differs from the previous cached version; revision_rate is a binary change indicator, not a field-level revision estimate.")
        quality = build_quality_report(
            source=source or self.name,
            version=resolved_version,
            content_hash=result.content_hash,
            data_as_of=resolved_as_of,
            license=license or self.license,
            completeness=stats["completeness"],
            validity=stats["validity"],
            revision_rate=revision_rate,
            warnings=warnings,
            max_age_days=max_age_days,
            retrieved_at=result.retrieved_at,
        )
        provenance = result.to_dict()
        provenance.update(
            {
                "source": source or self.name,
                "source_type": self.source_type,
                "license": license or self.license,
                "version": resolved_version,
                "data_as_of": resolved_as_of,
                "path": str(destination.resolve()),
                "quality": quality.to_dict(),
            }
        )
        self.http.update_metadata(
            url,
            source=source or self.name,
            source_type=self.source_type,
            license=license or self.license,
            version=resolved_version,
            data_as_of=resolved_as_of,
            path=str(destination.resolve()),
            quality=quality.to_dict(),
        )
        metadata = {"http": result.to_dict(), "inspection": stats, "provenance": provenance}
        if extra_metadata:
            metadata.update(dict(extra_metadata))
        return ConnectorResult(
            source=source or self.name,
            source_type=self.source_type,
            path=str(destination.resolve()),
            source_url=str(result.final_url),
            version=resolved_version,
            content_hash=result.content_hash,
            data_as_of=resolved_as_of,
            retrieved_at=result.retrieved_at,
            license=license or self.license,
            quality=quality,
            size_bytes=len(result.body),
            row_count=stats.get("row_count"),
            cache_hit=result.cache_hit,
            etag=result.etag,
            last_modified=result.last_modified,
            metadata=metadata,
        )


class OWIDConnector(HTTPConnector):
    name = "owid"
    source_type = "dataset"
    description = "Our World in Data COVID-19 CSV"
    license = "CC BY 4.0"
    default_url = _OWID_URL
    suffix = ".csv"

    @property
    def allowed_domains(self) -> frozenset[str]:
        return frozenset({"covid.ourworldindata.org"})

    def fetch(self, *, url: str | None = None, **kwargs: Any) -> ConnectorResult:
        return self._fetch(url or self.config.get("url") or self.default_url or _OWID_URL, **kwargs)


class HuggingFaceConnector(HTTPConnector):
    name = "huggingface"
    source_type = "dataset"
    description = "Hugging Face dataset file over the HTTPS resolve endpoint"
    license = "CC BY 4.0"
    suffix = ".csv"

    @property
    def allowed_domains(self) -> frozenset[str]:
        return frozenset({"huggingface.co", "cdn-lfs.huggingface.co", "cas-bridge.xethub.hf.co"})

    @staticmethod
    def _url(repo_id: str, revision: str, filename: str) -> str:
        if not re.fullmatch(r"[A-Za-z0-9._-]+/[A-Za-z0-9._-]+", repo_id):
            raise ValueError("Hugging Face repo_id must have the form owner/repository")
        owner, repository = repo_id.split("/", 1)
        if owner in {".", ".."} or repository in {".", ".."} or owner.startswith(".") or repository.startswith("."):
            raise ValueError("Hugging Face repo_id contains unsafe path segments")
        if not re.fullmatch(r"[A-Za-z0-9._-]+", revision):
            raise ValueError("Hugging Face revision contains unsafe characters")
        if not filename or filename.startswith(("/", "\\")) or ".." in Path(filename).parts or "?" in filename or "#" in filename or "\\" in filename:
            raise ValueError("Hugging Face filename is unsafe")
        quoted_repo = urllib.parse.quote(repo_id, safe="/")
        quoted_revision = urllib.parse.quote(revision, safe="")
        quoted_filename = urllib.parse.quote(filename, safe="/")
        return f"https://huggingface.co/datasets/{quoted_repo}/resolve/{quoted_revision}/{quoted_filename}"

    def fetch(
        self,
        *,
        repo_id: str | None = None,
        revision: str | None = None,
        filename: str | None = None,
        **kwargs: Any,
    ) -> ConnectorResult:
        selected_repo = repo_id or self.config.get("repo_id", _HF_DEFAULT_REPO)
        selected_revision = revision or self.config.get("revision", _HF_DEFAULT_REVISION)
        selected_filename = filename or self.config.get("filename", _HF_DEFAULT_FILENAME)
        url = self._url(selected_repo, selected_revision, selected_filename)
        version = f"{selected_repo}@{selected_revision}"
        return self._fetch(url, version=version, extra_metadata={"repo_id": selected_repo, "revision": selected_revision, "filename": selected_filename}, **kwargs)


class NASAPowerConnector(HTTPConnector):
    name = "nasa_power"
    source_type = "weather"
    description = "NASA POWER daily point meteorology"
    license = "NASA POWER terms of use"
    default_url = _NASA_URL
    suffix = ".json"

    @property
    def allowed_domains(self) -> frozenset[str]:
        return frozenset({"power.larc.nasa.gov"})

    @staticmethod
    def _extract_latest_date(payload: bytes) -> str | None:
        document = json.loads(payload.decode("utf-8"))
        parameters = document.get("properties", {}).get("parameter", {})
        dates = []
        for values in parameters.values():
            if isinstance(values, dict):
                dates.extend(key for key in values if re.fullmatch(r"\d{8}", str(key)))
        if not dates:
            return None
        return datetime.strptime(max(dates), "%Y%m%d").date().isoformat()

    def fetch(
        self,
        *,
        latitude: float,
        longitude: float,
        start: str,
        end: str,
        **kwargs: Any,
    ) -> ConnectorResult:
        latitude = float(latitude)
        longitude = float(longitude)
        if not math.isfinite(latitude) or not -90.0 <= latitude <= 90.0:
            raise ValueError("latitude must be finite and between -90 and 90")
        if not math.isfinite(longitude) or not -180.0 <= longitude <= 180.0:
            raise ValueError("longitude must be finite and between -180 and 180")
        try:
            start_date = date.fromisoformat(start)
            end_date = date.fromisoformat(end)
        except (TypeError, ValueError) as exc:
            raise ValueError("start and end must use YYYY-MM-DD") from exc
        if start_date > end_date:
            raise ValueError("start must not be after end")
        query = urllib.parse.urlencode(
            {
                "parameters": "T2M,RH2M,PRECTOTCORR",
                "community": "AG",
                "longitude": longitude,
                "latitude": latitude,
                "start": start_date.strftime("%Y%m%d"),
                "end": end_date.strftime("%Y%m%d"),
                "format": "JSON",
            }
        )
        return self._fetch(
            f"{self.default_url or _NASA_URL}?{query}",
            as_of_extractor=self._extract_latest_date,
            extra_metadata={"latitude": latitude, "longitude": longitude, "start": start_date.isoformat(), "end": end_date.isoformat()},
            **kwargs,
        )


class WHOGHOConnector(HTTPConnector):
    name = "who_gho"
    source_type = "indicator"
    description = "WHO Global Health Observatory OData skeleton (opt-in)"
    default_enabled = False
    default_url = "https://ghoapi.azureedge.net/api"

    @property
    def allowed_domains(self) -> frozenset[str]:
        return frozenset({"ghoapi.azureedge.net"})

    def is_configured(self) -> bool:
        return True

    def fetch(self, *, indicator_code: str, **kwargs: Any) -> ConnectorResult:
        if not re.fullmatch(r"[A-Za-z0-9_]+", indicator_code):
            raise ValueError("indicator_code contains unsafe characters")
        base = self.config.get("endpoint") or self.default_url or ""
        url = base.rstrip("/") + "/" + urllib.parse.quote(indicator_code, safe="")
        return self._fetch(url, **kwargs)


class GBIFConnector(HTTPConnector):
    name = "gbif"
    source_type = "occurrence"
    description = "GBIF occurrence search skeleton (opt-in)"
    default_enabled = False
    default_url = "https://api.gbif.org/v1/occurrence/search"

    @property
    def allowed_domains(self) -> frozenset[str]:
        return frozenset({"api.gbif.org"})

    def fetch(self, *, query: Mapping[str, Any] | None = None, **kwargs: Any) -> ConnectorResult:
        params = {str(key): value for key, value in (query or {}).items()}
        url = self.default_url or ""
        if params:
            url += "?" + urllib.parse.urlencode(params, doseq=True)
        return self._fetch(url, **kwargs)


class EPPOConnector(HTTPConnector):
    name = "eppo"
    source_type = "pest_record"
    description = "EPPO API skeleton; an approved endpoint must be configured (opt-in)"
    default_enabled = False

    @property
    def allowed_domains(self) -> frozenset[str]:
        return frozenset({"gd.eppo.int"})

    def is_configured(self) -> bool:
        return bool(self.config.get("endpoint") or self.config.get("url"))

    def fetch(self, *, endpoint: str | None = None, **kwargs: Any) -> ConnectorResult:
        url = endpoint or self.config.get("endpoint") or self.config.get("url")
        if not url:
            raise ConnectorConfigurationError("EPPOConnector requires an approved endpoint")
        return self._fetch(url, **kwargs)


class CDCSocrataConnector(HTTPConnector):
    name = "cdc_socrata"
    source_type = "dataset"
    description = "CDC Socrata dataset skeleton (opt-in)"
    default_enabled = False
    default_url = "https://data.cdc.gov/resource"

    @property
    def allowed_domains(self) -> frozenset[str]:
        return frozenset({"data.cdc.gov"})

    def is_configured(self) -> bool:
        return bool(self.config.get("dataset_id"))

    def fetch(
        self,
        *,
        dataset_id: str | None = None,
        query: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> ConnectorResult:
        selected = dataset_id or self.config.get("dataset_id")
        if not selected or not re.fullmatch(r"[A-Za-z0-9]{4}-[A-Za-z0-9]{4}", str(selected)):
            raise ConnectorConfigurationError("CDCSocrataConnector requires a dataset_id such as abcd-1234")
        url = f"{self.default_url}/{selected}.json"
        if query:
            url += "?" + urllib.parse.urlencode({str(key): value for key, value in query.items()}, doseq=True)
        return self._fetch(url, **kwargs)


class ConnectorRegistry:
    """Registry for enabled local connectors and opt-in remote skeletons."""

    def __init__(
        self,
        cache_dir: str | Path | None = None,
        *,
        http_client: SecureHttpClient | None = None,
        config: Mapping[str, Any] | None = None,
    ):
        self.cache_dir = Path(cache_dir) if cache_dir is not None else Path.home() / ".cache" / "epifoundation" / "connectors"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        http_config = dict((config or {}).get("http", {}))
        self.http = http_client or SecureHttpClient(self.cache_dir / "http", **http_config)
        self._connectors: dict[str, Connector] = {}

    def register(self, connector: Connector, *, replace: bool = False) -> Connector:
        if not isinstance(connector, Connector):
            raise TypeError("connector must implement Connector")
        name = connector.name.strip().lower()
        if not name:
            raise ValueError("connector name must not be empty")
        if name in UNREGISTERED_RESTRICTED_SOURCES:
            raise ValueError(f"Restricted source is not registered: {name}")
        if name in self._connectors and not replace:
            raise ValueError(f"Connector already registered: {name}")
        self._connectors[name] = connector
        return connector

    def get(self, name: str) -> Connector:
        normalized = str(name).strip().lower()
        if normalized not in self._connectors:
            raise KeyError(f"Unknown connector: {name}")
        return self._connectors[normalized]

    def list(self, *, enabled_only: bool = False) -> list[Connector]:
        connectors = sorted(self._connectors.values(), key=lambda item: item.name)
        return [item for item in connectors if not enabled_only or item.enabled]

    def names(self) -> list[str]:
        return [item.name for item in self.list()]

    def configure(self, name: str, **values: Any) -> Connector:
        connector = self.get(name)
        if not hasattr(connector, "configure"):
            raise TypeError(f"Connector is not configurable: {name}")
        connector.configure(**values)
        return connector

    def status(self, name: str) -> dict[str, Any]:
        return self.get(name).status()

    def sync(self, name: str, **kwargs: Any) -> ConnectorResult:
        return self.get(name).sync(**kwargs)

    def register_defaults(self, config: Mapping[str, Any] | None = None) -> None:
        """Register built-ins without performing any network requests.

        Optional WHO/GBIF/EPPO/CDC connectors remain disabled unless their
        per-connector mapping explicitly contains ``enabled: true``.
        """

        values = dict(config or {})
        nested = values.get("connectors", {})
        if isinstance(nested, Mapping):
            values = {**dict(nested), **{key: value for key, value in values.items() if key != "connectors"}}

        def options(name: str) -> dict[str, Any]:
            value = values.get(name, {})
            return dict(value) if isinstance(value, Mapping) else {}

        constructors: tuple[type[Connector], ...] = (
            LocalConnector,
            SyntheticConnector,
            OWIDConnector,
            HuggingFaceConnector,
            NASAPowerConnector,
            WHOGHOConnector,
            GBIFConnector,
            EPPOConnector,
            CDCSocrataConnector,
        )
        for constructor in constructors:
            name = constructor.name
            if name in self._connectors:
                continue
            if constructor in {LocalConnector, SyntheticConnector}:
                connector = constructor(self.cache_dir)
            else:
                connector = constructor(self.cache_dir, http_client=self.http, **options(name))  # type: ignore[call-arg]
            self.register(connector)


__all__ = [
    "CDCSocrataConnector",
    "Connector",
    "ConnectorError",
    "ConnectorConfigurationError",
    "ConnectorRegistry",
    "ConnectorResult",
    "DataQualityReport",
    "DEFAULT_ALLOWED_DOMAINS",
    "EPPOConnector",
    "GBIFConnector",
    "HTTPConnector",
    "HTTPFetchError",
    "HTTPResult",
    "HuggingFaceConnector",
    "LocalConnector",
    "NASAPowerConnector",
    "OPTIONAL_CONNECTOR_NAMES",
    "OWIDConnector",
    "SecureHttpClient",
    "SyntheticConnector",
    "UNREGISTERED_RESTRICTED_SOURCES",
    "WHOGHOConnector",
    "build_quality_report",
    "inspect_data_file",
    "sha256_bytes",
    "sha256_file",
]
