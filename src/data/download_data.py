"""Download official open datasets for Melbourne Living Intelligence.

Sources:
- Homes Victoria / DFFH Quarterly Rental Report (via DataVic CKAN API)
- Transport Victoria / PTV Public Transport Stops (GeoJSON)
- ABS 2021 Census General Community Profile (SAL, Victoria)
- Victorian School Locations (via DataVic)
- Australian Postcodes & Suburb Coordinates (GitHub community mirror)

Every downloaded artifact is recorded in data/raw/source_manifest.json with
its URL, download timestamp, file size, and SHA-256 checksum for traceability.
"""

from __future__ import annotations

import hashlib
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

from src.config import EXTERNAL_DIR, RAW_DIR, ensure_directories

HEADERS = {"User-Agent": "MelbourneLivingIntelligence/1.0 (Student Portfolio Project)"}
DATAVIC_CKAN = "https://discover.data.vic.gov.au/api/3/action/package_show"

# Only extract the ABS 2021 Census tables required by our schema to keep disk usage small
ABS_TARGET_TABLES = (
    "2021Census_G01_VIC_SAL.csv",   # Population, age bands, sex
    "2021Census_G02_VIC_SAL.csv",   # Median age, weekly incomes, rent, mortgage, household size
    "2021Census_G43_VIC_SAL.csv",   # Labour force status (unemployment/participation)
    "2021Census_G51_VIC_SAL.csv",   # Industry of employment (for diversity proxy)
)


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest for a local file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_file(url: str, dest: Path, timeout: int = 120) -> dict[str, Any]:
    """Stream a remote file to disk and return basic provenance metadata."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, headers=HEADERS, stream=True, timeout=timeout) as resp:
        resp.raise_for_status()
        with dest.open("wb") as fh:
            for chunk in resp.iter_content(chunk_size=1024 * 256):
                if chunk:
                    fh.write(chunk)

    return {
        "file": str(dest.relative_to(RAW_DIR.parent.parent)).replace("\\", "/"),
        "url": url,
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "size_bytes": dest.stat().st_size,
        "sha256": sha256_file(dest),
    }


def fetch_ckan_resource_url(package_id: str, keywords: list[str], formats: tuple[str, ...]) -> tuple[str, str]:
    """Find a matching resource URL inside a DataVic CKAN dataset package."""
    resp = requests.get(DATAVIC_CKAN, params={"id": package_id}, headers=HEADERS, timeout=30)
    resp.raise_for_status()
    payload = resp.json()
    resources = payload["result"]["resources"]

    # Score resources so we pick the most specific format/keyword match
    candidates = []
    for res in resources:
        name = (res.get("name") or "").lower()
        fmt = (res.get("format") or "").lower()
        url = res.get("url") or ""
        if not url:
            continue
        fmt_match = any(f in fmt or url.lower().endswith(f".{f}") for f in formats)
        if not fmt_match:
            continue
        kw_score = sum(1 for kw in keywords if kw in name or kw in url.lower())
        created = res.get("last_modified") or res.get("created") or ""
        candidates.append((kw_score, created, res.get("name") or package_id, url))

    if not candidates:
        available = [(r.get("name"), r.get("format")) for r in resources[:10]]
        raise RuntimeError(f"No matching resource in {package_id}. Sample resources: {available}")

    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    _, _, best_name, best_url = candidates[0]
    return best_name, best_url


def download_rental_report() -> dict[str, Any]:
    """Download the Moving Annual Median Rents by Suburb workbook from DataVic."""
    name, url = fetch_ckan_resource_url(
        "rental-report-quarterly-moving-annual-rents-by-suburb-and-town",
        keywords=["suburb", "moving", "annual"],
        formats=("xlsx", "xls"),
    )
    meta = download_file(url, RAW_DIR / "vic_rental_report.xlsx")
    meta.update({
        "dataset_name": name,
        "publisher": "Homes Victoria / DFFH (Residential Tenancies Bond Authority)",
        "licence": "Creative Commons Attribution 4.0 International (CC BY 4.0)",
        "geographic_level": "Suburb / Town (Victoria)",
    })
    return meta


def download_ptv_stops() -> dict[str, Any]:
    """Download Public Transport Victoria stops GeoJSON."""
    direct_url = (
        "https://opendata.transport.vic.gov.au/dataset/"
        "6d36dfd9-8693-4552-8a03-05eb29a391fd/resource/"
        "fd56de34-a366-4965-b625-1c14bd8c6cd6/download/public_transport_stops.geojson"
    )
    try:
        meta = download_file(direct_url, RAW_DIR / "ptv_stops.geojson", timeout=180)
        name = "Public Transport Stops (GeoJSON)"
    except requests.RequestException:
        name, fallback_url = fetch_ckan_resource_url(
            "public-transport-lines-and-stops",
            keywords=["stop"],
            formats=("geojson",),
        )
        meta = download_file(fallback_url, RAW_DIR / "ptv_stops.geojson", timeout=180)

    meta.update({
        "dataset_name": name,
        "publisher": "Department of Transport and Planning / Public Transport Victoria",
        "licence": "Creative Commons Attribution 4.0 International (CC BY 4.0)",
        "geographic_level": "Point locations (lat/lon, WGS84)",
    })
    return meta


def download_abs_census() -> dict[str, Any]:
    """Download ABS 2021 Census GCP (SAL, Victoria) and extract key tables."""
    url = "https://www.abs.gov.au/census/find-census-data/datapacks/download/2021_GCP_SAL_for_VIC_short-header.zip"
    zip_path = RAW_DIR / "2021_GCP_SAL_for_VIC_short-header.zip"
    meta = download_file(url, zip_path, timeout=180)

    extract_dir = RAW_DIR / "abs_2021_sal_vic"
    extract_dir.mkdir(parents=True, exist_ok=True)
    extracted = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.namelist():
            basename = Path(member).name
            if basename in ABS_TARGET_TABLES or "metadata" in basename.lower() and basename.endswith(".xlsx"):
                target = extract_dir / basename
                with zf.open(member) as src, target.open("wb") as dst:
                    dst.write(src.read())
                extracted.append(basename)

    # Remove the large archive after extracting selected tables to keep workspace lightweight
    zip_path.unlink(missing_ok=True)
    meta.update({
        "dataset_name": "ABS 2021 Census General Community Profile - SAL (Victoria)",
        "publisher": "Australian Bureau of Statistics (ABS)",
        "licence": "Creative Commons Attribution 4.0 International (CC BY 4.0)",
        "geographic_level": "Suburbs and Localities (SAL 2021)",
        "reference_period": "2021 Census",
        "extracted_files": sorted(extracted),
    })
    return meta


def download_school_locations() -> dict[str, Any]:
    """Download Victorian school locations CSV from DataVic."""
    candidates = [
        ("school-locations-2025", ["school", "location"]),
        ("school-locations-2024", ["school", "location"]),
        ("school-locations-2023", ["school", "location"]),
    ]
    last_err = None
    for pkg_id, kws in candidates:
        try:
            name, url = fetch_ckan_resource_url(pkg_id, keywords=kws, formats=("csv",))
            meta = download_file(url, RAW_DIR / "vic_schools.csv", timeout=60)
            meta.update({
                "dataset_name": name,
                "publisher": "Department of Education Victoria (via DataVic)",
                "licence": "Creative Commons Attribution 4.0 International (CC BY 4.0)",
                "geographic_level": "Point locations (lat/lon)",
            })
            return meta
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"Could not download Victorian school locations: {last_err}")


def download_suburb_coordinates() -> dict[str, Any]:
    """Download Australian suburb/postcode centroids CSV for spatial alignment."""
    url = (
        "https://raw.githubusercontent.com/matthewproctor/australianpostcodes/"
        "master/australian_postcodes.csv"
    )
    meta = download_file(url, EXTERNAL_DIR / "australian_postcodes.csv", timeout=60)
    meta.update({
        "dataset_name": "Australian Postcodes & Locality Centroids",
        "publisher": "matthewproctor/australianpostcodes (community open dataset)",
        "licence": "Community open data (verify upstream terms before redistribution)",
        "geographic_level": "Locality / Postcode centroid (lat/lon, WGS84)",
    })
    return meta


def main() -> None:
    """Download all public datasets and persist a provenance manifest."""
    ensure_directories()
    manifest: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "sources": {},
        "errors": {},
    }

    tasks = [
        ("rental_report", download_rental_report),
        ("ptv_stops", download_ptv_stops),
        ("abs_census_2021", download_abs_census),
        ("vic_schools", download_school_locations),
        ("suburb_coordinates", download_suburb_coordinates),
    ]

    for key, fn in tasks:
        print(f"[download] Fetching {key} ...")
        try:
            info = fn()
            manifest["sources"][key] = info
            print(f"  -> OK ({info['size_bytes']:,} bytes): {info['dataset_name']}")
        except Exception as exc:
            manifest["errors"][key] = str(exc)
            print(f"  -> FAILED: {exc}")

    manifest_path = RAW_DIR / "source_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[download] Manifest saved to {manifest_path}")


if __name__ == "__main__":
    main()
