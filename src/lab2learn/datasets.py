"""Resilient dataset discovery and pre-populated DuckDB / CSV / JSON loaders."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb
import polars as pl


def find_data_dir(explicit: Path | str | None = None) -> Path:
    """Locate the repository `data/` directory from cwd, package root, or parent dirs."""
    if explicit is not None:
        p = Path(explicit).resolve()
        if p.is_dir():
            return p
        raise FileNotFoundError(f"Explicit data directory not found: {p}")

    pkg_root = Path(__file__).resolve().parents[2]
    candidates = [
        Path.cwd() / "data",
        Path.cwd().parent / "data",
        Path.cwd().parent.parent / "data",
        pkg_root / "data",
    ]
    for candidate in candidates:
        if (candidate / "mobility").is_dir() and (candidate / "health_kg").is_dir():
            return candidate.resolve()
    raise FileNotFoundError(
        "Could not locate lab2learn `data/` directory. Run from repository root or pass data_dir."
    )


def data_path(*parts: str, data_dir: Path | str | None = None) -> Path:
    """Return an absolute path inside the curated `data/` directory."""
    root = find_data_dir(data_dir)
    target = root.joinpath(*parts)
    if not target.exists():
        raise FileNotFoundError(f"Dataset file not found: {target}")
    return target


def read_csv_rows(path: Path) -> tuple[tuple[str, ...], list[tuple[Any, ...]]]:
    """Read a CSV file into typed Python tuples (empty strings -> None, numbers coerced)."""
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        header = tuple(col.strip() for col in next(reader))
        rows: list[tuple[Any, ...]] = []
        for raw in reader:
            if not raw:
                continue
            parsed: list[Any] = []
            for cell in raw:
                val = cell.strip()
                if val == "":
                    parsed.append(None)
                else:
                    parsed.append(_coerce_scalar(val))
            rows.append(tuple(parsed))
    return header, rows


def _coerce_scalar(val: str) -> Any:
    try:
        if val.startswith("0") and len(val) > 1 and val.isdigit():
            return val
        return int(val)
    except ValueError:
        pass
    try:
        return float(val)
    except ValueError:
        return val


def connect_mobility_duckdb(data_dir: Path | str | None = None) -> duckdb.DuckDBPyConnection:
    """Create an in-memory DuckDB populated with Taxi ISA, Estradas, Bookmarks & Schedule."""
    root = find_data_dir(data_dir)
    con = duckdb.connect(":memory:")

    mob = root / "mobility"
    tables: dict[str, Path] = {
        "cliente": mob / "taxi" / "cliente.csv",
        "cliente_particular": mob / "taxi" / "cliente_particular.csv",
        "cliente_empresa": mob / "taxi" / "cliente_empresa.csv",
        "taxi": mob / "taxi" / "taxi.csv",
        "corrida": mob / "taxi" / "corrida.csv",
        "cidade": mob / "estradas" / "cidade.csv",
        "estrada": mob / "estradas" / "estrada.csv",
        "trajeto_a": mob / "estradas" / "trajeto_a.csv",
        "segmento_a": mob / "estradas" / "segmento_a.csv",
        "trajeto_b": mob / "estradas" / "trajeto_b.csv",
        "segmento_b": mob / "estradas" / "segmento_b.csv",
        "marcadores": mob / "bookmarks" / "marcadores.csv",
        "taxonomia": mob / "bookmarks" / "taxonomia.csv",
        "task": mob / "schedule" / "task.csv",
        "dependency": mob / "schedule" / "dependency.csv",
    }
    for name, csv_file in tables.items():
        con.execute(
            f"CREATE TABLE {name} AS SELECT * FROM read_csv_auto(?, header=true, nullstr='')",
            [str(csv_file)],
        )
    return con


def connect_nhanes_faers_duckdb(data_dir: Path | str | None = None) -> duckdb.DuckDBPyConnection:
    """Create an in-memory DuckDB with CDC NHANES (2013-14 + 2005-06) and FDA FAERS 2017."""
    root = find_data_dir(data_dir)
    con = duckdb.connect(":memory:")

    nh = root / "nhanes"
    fa = root / "faers"
    mapping = {
        "nhanes_person": nh / "demographic_person.csv",
        "nhanes_drug": nh / "medications_drug.csv",
        "nhanes_use": nh / "medications_use.csv",
        "nhanes_hematology": nh / "hematology_2005_2006.csv",
        "nhanes_ref_ranges": nh / "reference_ranges.csv",
        "nhanes_var_desc": nh / "variable_descriptions.csv",
        "faers_demo": fa / "demo.csv",
        "faers_drug": fa / "drug.csv",
        "faers_drug_use": fa / "drug_use.csv",
        "faers_indication": fa / "indication.csv",
        "faers_pathology": fa / "pathology.csv",
        "faers_sideeffect": fa / "sideeffect.csv",
    }
    for name, csv_file in mapping.items():
        con.execute(
            f"CREATE TABLE {name} AS SELECT * FROM read_csv_auto(?, header=true, nullstr='')",
            [str(csv_file)],
        )
    # Harmonize mixed legacy Portuguese/English FAERS headers into consistent snake_case views
    con.execute(
        """
        CREATE OR REPLACE TABLE faers_demo AS
        SELECT IdPessoa AS person_id, Idade AS age, Genero AS gender FROM faers_demo;
        CREATE OR REPLACE TABLE faers_drug_use AS
        SELECT idperson AS person_id, codepathology AS pathology_code, codedrug AS drug_code
        FROM faers_drug_use;
        CREATE OR REPLACE TABLE faers_indication AS
        SELECT IdPessoa AS person_id, IdPatologia AS pathology_code, CodigoMedicamento AS drug_code
        FROM faers_indication;
        CREATE OR REPLACE TABLE faers_sideeffect AS
        SELECT idPerson AS person_id, codePathology AS pathology_code
        FROM faers_sideeffect;
        """
    )
    return con


def connect_nutrition_duckdb(data_dir: Path | str | None = None) -> duckdb.DuckDBPyConnection:
    """Create an in-memory DuckDB with curated USDA WWEIA / FCID food intake tables."""
    root = find_data_dir(data_dir)
    con = duckdb.connect(":memory:")
    nut = root / "nutrition"
    for name, fname in [
        ("food_descriptions", "food_descriptions.csv"),
        ("cropgroups", "cropgroups.csv"),
        ("commodity_profile", "commodity_profile.csv"),
        ("recipes_cropped", "recipes_cropped.csv"),
    ]:
        con.execute(
            f"CREATE TABLE {name} AS SELECT * FROM read_csv_auto(?, header=true, nullstr='')",
            [str(nut / fname)],
        )
    return con


def load_cabot_cases(data_dir: Path | str | None = None) -> list[dict[str, Any]]:
    """Load the annotated Richard Cabot & emergency clinical case vignettes."""
    path = data_path("clinical_ml", "cabot_clinical_cases.json", data_dir=data_dir)
    return json.loads(path.read_text(encoding="utf-8"))


def load_heart_failure(data_dir: Path | str | None = None) -> pl.DataFrame:
    """Load the UCI Heart Failure Clinical Records dataset (Chicco & Jurman, 2020)."""
    path = data_path("clinical_ml", "heart_failure_clinical_records.csv", data_dir=data_dir)
    return pl.read_csv(path, infer_schema_length=10000)


def load_synthea_emergency(data_dir: Path | str | None = None) -> pl.DataFrame:
    """Load the Synthea cardiac emergency ML cohort."""
    path = data_path("clinical_ml", "synthea_emergency_ml.csv", data_dir=data_dir)
    return pl.read_csv(path, null_values=[""])


def load_zombie_missing(
    data_dir: Path | str | None = None,
) -> dict[str, pl.DataFrame]:
    """Load complete Zombie Survey plus MCAR, MAR, and MNAR missingness variants.

    Normalizes a legacy upstream unit mismatch where `zombies_missing_*.csv` stored
    `weight` in pounds (mean ~159.7 lb) while `zombies_survey.csv` stored kilograms (~72.4 kg).
    """
    root = find_data_dir(data_dir) / "clinical_ml"
    lb_to_kg = 1.0 / 2.20462262185
    out: dict[str, pl.DataFrame] = {
        "complete": pl.read_csv(root / "zombies_survey.csv", null_values=["", "NA", "?"]),
    }
    for key, fname in [
        ("mcar", "zombies_missing_mcar.csv"),
        ("mar", "zombies_missing_mar.csv"),
        ("mnar", "zombies_missing_mnar.csv"),
    ]:
        df = pl.read_csv(root / fname, null_values=["", "NA", "?"])
        out[key] = df.with_columns((pl.col("weight") * lb_to_kg).alias("weight"))
    return out


@dataclass(frozen=True)
class DatasetAudit:
    """Summary entry produced by `verify_all_datasets`."""

    domain: str
    file_count: int
    total_bytes: int


def verify_all_datasets(data_dir: Path | str | None = None) -> list[DatasetAudit]:
    """Verify every expected dataset domain exists and return file counts & byte sizes."""
    root = find_data_dir(data_dir)
    expected_domains = [
        "mobility",
        "nhanes",
        "faers",
        "semistructured",
        "networks",
        "health_kg",
        "clinical_ml",
        "nutrition",
    ]
    audits: list[DatasetAudit] = []
    for domain in expected_domains:
        d = root / domain
        if not d.is_dir():
            raise FileNotFoundError(f"Missing required dataset domain directory: {d}")
        files = [p for p in d.rglob("*") if p.is_file()]
        if not files:
            raise FileNotFoundError(f"Dataset domain directory is empty: {d}")
        audits.append(
            DatasetAudit(
                domain=domain,
                file_count=len(files),
                total_bytes=sum(p.stat().st_size for p in files),
            )
        )
    return audits
