"""PLINK 1/2 genotype input with FRAPOSA-compatible allele coding."""

from __future__ import annotations

import io
import logging
import os
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Collection, Iterator, Literal

import numpy as np
import pandas as pd
import pgenlib
import zstandard

GenotypeFormat = Literal["auto", "bed", "pgen"]

_READ_BLOCK_SIZE = 4096
_BIM_COLUMNS = ["chrom", "snp", "cm", "pos", "a1", "a2"]
_VARIANT_COLUMNS = ["chrom", "pos", "cm", "a1", "a2"]
_FAM_COLUMNS = ["fid", "iid", "father", "mother", "gender", "status"]


@dataclass(frozen=True)
class GenotypeFiles:
    """Paths for one complete PLINK fileset."""

    file_format: Literal["bed", "pgen"]
    genotype: Path
    variants: Path
    samples: Path


def detect_genotype_files(
    file_prefix: str | os.PathLike[str],
    file_format: GenotypeFormat = "auto",
) -> GenotypeFiles:
    """Resolve a PLINK prefix to one unambiguous, complete fileset."""
    if file_format not in {"auto", "bed", "pgen"}:
        raise ValueError(
            f"Unsupported genotype format {file_format!r}; expected auto, bed, or pgen"
        )

    prefix = Path(file_prefix)
    bed_paths = {
        "genotype": Path(f"{prefix}.bed"),
        "variants": Path(f"{prefix}.bim"),
        "samples": Path(f"{prefix}.fam"),
    }
    pgen_path = Path(f"{prefix}.pgen")
    psam_path = Path(f"{prefix}.psam")
    pvar_paths = [
        path
        for path in (Path(f"{prefix}.pvar"), Path(f"{prefix}.pvar.zst"))
        if path.is_file()
    ]

    bed_complete = all(path.is_file() for path in bed_paths.values())
    pgen_complete = (
        pgen_path.is_file() and psam_path.is_file() and len(pvar_paths) == 1
    )

    if file_format == "auto":
        if bed_complete and pgen_complete:
            raise ValueError(
                f"Both BED and PGEN filesets exist for prefix {prefix}; "
                "select one with --ref-format or --stu-format"
            )
        if bed_complete:
            return GenotypeFiles("bed", **bed_paths)
        if pgen_complete:
            return GenotypeFiles("pgen", pgen_path, pvar_paths[0], psam_path)
    elif file_format == "bed":
        if bed_complete:
            return GenotypeFiles("bed", **bed_paths)
    else:
        if len(pvar_paths) > 1:
            raise ValueError(
                f"Both {prefix}.pvar and {prefix}.pvar.zst exist; remove one "
                "before reading the PGEN fileset"
            )
        if pgen_complete:
            return GenotypeFiles("pgen", pgen_path, pvar_paths[0], psam_path)

    if file_format == "bed":
        missing = [str(path) for path in bed_paths.values() if not path.is_file()]
        raise FileNotFoundError(
            f"Incomplete BED fileset for prefix {prefix}; missing: "
            f"{', '.join(missing)}"
        )

    if file_format == "pgen":
        missing = [
            str(path) for path in (pgen_path, psam_path) if not path.is_file()
        ]
        if not pvar_paths:
            missing.append(f"{prefix}.pvar or {prefix}.pvar.zst")
        raise FileNotFoundError(
            f"Incomplete PGEN fileset for prefix {prefix}; missing: "
            f"{', '.join(missing)}"
        )

    bed_missing = [
        path.suffix for path in bed_paths.values() if not path.is_file()
    ]
    pgen_missing = [
        path.suffix for path in (pgen_path, psam_path) if not path.is_file()
    ]
    if not pvar_paths:
        pgen_missing.append(".pvar/.pvar.zst")
    elif len(pvar_paths) > 1:
        pgen_missing.append("unambiguous .pvar metadata")
    raise FileNotFoundError(
        f"No complete PLINK fileset for prefix {prefix}; "
        f"BED missing: {', '.join(bed_missing) or 'none'}; "
        f"PGEN missing: {', '.join(pgen_missing) or 'none'}"
    )


def _read_bim(path: Path) -> pd.DataFrame:
    bim = pd.read_csv(
        path,
        sep=r"\s+",
        header=None,
        names=_BIM_COLUMNS,
        dtype={"snp": str, "a1": str, "a2": str},
        keep_default_na=False,
    )
    if bim.isna().any(axis=None):
        raise ValueError(f"Malformed BIM file: {path}")
    return bim.set_index("snp")[_VARIANT_COLUMNS]


def _read_fam(path: Path) -> pd.DataFrame:
    fam = pd.read_csv(
        path,
        sep=r"\s+",
        header=None,
        names=_FAM_COLUMNS,
        dtype={"fid": str, "iid": str, "father": str, "mother": str},
        keep_default_na=False,
    )
    if fam.isna().any(axis=None):
        raise ValueError(f"Malformed FAM file: {path}")
    return fam


@contextmanager
def _open_text(path: Path) -> Iterator[io.TextIOBase]:
    if path.suffix == ".zst":
        with path.open("rb") as compressed:
            with zstandard.ZstdDecompressor().stream_reader(compressed) as reader:
                with io.TextIOWrapper(reader, encoding="utf-8") as text:
                    yield text
    else:
        with path.open("rt", encoding="utf-8") as text:
            yield text


def _parse_chrom(value: str) -> int | str:
    try:
        return int(value)
    except ValueError:
        return value


def _read_pvar(path: Path) -> pd.DataFrame:
    header: list[str] | None = None
    rows: list[dict[str, object]] = []

    with _open_text(path) as pvar:
        for line_number, line in enumerate(pvar, start=1):
            stripped = line.strip()
            if not stripped or stripped.startswith("##"):
                continue
            fields = stripped.split()
            if header is None:
                if not fields[0].startswith("#"):
                    raise ValueError(f"PVAR header is missing in {path}")
                header = [field.lstrip("#").upper() for field in fields]
                missing = {"CHROM", "POS", "ID", "REF", "ALT"} - set(header)
                if missing:
                    raise ValueError(
                        f"PVAR file {path} lacks required column(s): "
                        f"{', '.join(sorted(missing))}"
                    )
                continue

            if len(fields) != len(header):
                raise ValueError(f"Malformed PVAR row {line_number} in {path}")
            record = dict(zip(header, fields))
            alt = record["ALT"]
            if "," in alt:
                raise ValueError(
                    f"Multiallelic variant {record['ID']} in {path} is not supported"
                )
            try:
                pos = int(record["POS"])
            except ValueError as error:
                raise ValueError(
                    f"Invalid POS at PVAR row {line_number} in {path}"
                ) from error
            rows.append(
                {
                    "chrom": _parse_chrom(record["CHROM"]),
                    "snp": record["ID"],
                    "cm": 0,
                    "pos": pos,
                    "a1": alt,
                    "a2": record["REF"],
                }
            )

    if header is None:
        raise ValueError(f"PVAR file is empty: {path}")
    return pd.DataFrame(rows, columns=_BIM_COLUMNS).set_index("snp")[
        _VARIANT_COLUMNS
    ]


def _read_psam(path: Path) -> pd.DataFrame:
    header: list[str] | None = None
    rows: list[dict[str, object]] = []

    with path.open("rt", encoding="utf-8") as psam:
        for line_number, line in enumerate(psam, start=1):
            stripped = line.strip()
            if not stripped or stripped.startswith("##"):
                continue
            fields = stripped.split()
            if header is None:
                if not fields[0].startswith("#"):
                    raise ValueError(f"PSAM header is missing in {path}")
                header = [field.lstrip("#").upper() for field in fields]
                if "IID" not in header:
                    raise ValueError(f"PSAM file {path} lacks required IID column")
                continue

            if len(fields) != len(header):
                raise ValueError(f"Malformed PSAM row {line_number} in {path}")
            record = dict(zip(header, fields))
            rows.append(
                {
                    "fid": record.get("FID", "0"),
                    "iid": record["IID"],
                    "father": record.get("PAT", "0"),
                    "mother": record.get("MAT", "0"),
                    "gender": record.get("SEX", 0),
                    "status": record.get("PHENO1", -9),
                }
            )

    if header is None:
        raise ValueError(f"PSAM file is empty: {path}")
    return pd.DataFrame(rows, columns=_FAM_COLUMNS)


def _read_metadata(files: GenotypeFiles) -> tuple[pd.DataFrame, pd.DataFrame]:
    if files.file_format == "bed":
        return _read_bim(files.variants), _read_fam(files.samples)
    return _read_pvar(files.variants), _read_psam(files.samples)


def _sample_subset(
    samples: pd.DataFrame,
    filt_iid: Collection[tuple[str, str]] | None,
) -> tuple[pd.DataFrame, np.ndarray | None]:
    sample_ids = list(zip(samples["fid"], samples["iid"]))
    if len(set(sample_ids)) != len(sample_ids):
        raise ValueError(
            "Samples with duplicated FID + IID detected, please remove and retry"
        )

    if filt_iid is None:
        return samples, None

    requested = set(filt_iid)
    sample_mask = np.fromiter(
        (sample_id in requested for sample_id in sample_ids),
        dtype=np.bool_,
        count=len(sample_ids),
    )
    matched = int(sample_mask.sum())
    if matched == 0:
        raise ValueError(
            f"ERROR: 0 / {len(requested)} ids in filter list match the study dataset"
        )

    indexes = np.flatnonzero(sample_mask).astype(np.uint32)
    selected = samples.loc[sample_mask, :]
    if matched < len(requested):
        logging.warning(
            "Warning: only %d / %d ids in filter list match the study dataset",
            matched,
            len(requested),
        )
    else:
        logging.info("Extracted %d samples from study genotyping data", matched)
    return selected, indexes


def read_genotypes(
    file_prefix: str | os.PathLike[str],
    file_format: GenotypeFormat = "auto",
    dtype: np.dtype | type | None = None,
    filt_iid: Collection[tuple[str, str]] | None = None,
    dosage: bool = False,
) -> tuple[np.ndarray, pd.DataFrame, pd.DataFrame]:
    """Read a PLINK BED or PGEN fileset into FRAPOSA's variant-major matrix.

    FRAPOSA historically models the BIM A2 allele count. Pgenlib calls this
    allele 0 (REF), while its default reader output is allele 1 (ALT). Reading
    ``allele_idx=0`` therefore preserves existing BED numerics. In dosage
    mode, PGEN dosages are preferred and pgenlib falls back to hard calls when
    a dosage is absent. Missing values are translated from pgenlib's -9
    sentinel to FRAPOSA's sentinel value 3.
    """
    files = detect_genotype_files(file_prefix, file_format)
    if dosage and files.file_format != "pgen":
        raise ValueError("Dosage reading requires a PGEN fileset")

    if dtype is None:
        output_dtype = np.dtype(np.float32 if dosage else np.int8)
    else:
        output_dtype = np.dtype(dtype)
    if dosage and not np.issubdtype(output_dtype, np.floating):
        raise ValueError("Dosage reading requires a floating-point dtype")

    variants, samples = _read_metadata(files)
    selected_samples, sample_indexes = _sample_subset(samples, filt_iid)

    variant_count = len(variants)
    raw_sample_count = len(samples)
    sample_count = len(selected_samples)
    reader_kwargs: dict[str, object] = {}
    if files.file_format == "bed":
        reader_kwargs["raw_sample_ct"] = raw_sample_count

    with pgenlib.PgenReader(os.fsencode(files.genotype), **reader_kwargs) as reader:
        if reader.get_raw_sample_ct() != raw_sample_count:
            raise ValueError(
                f"Sample count mismatch: {files.genotype} contains "
                f"{reader.get_raw_sample_ct()} samples but {files.samples} contains "
                f"{raw_sample_count}"
            )
        if reader.get_variant_ct() != variant_count:
            raise ValueError(
                f"Variant count mismatch: {files.genotype} contains "
                f"{reader.get_variant_ct()} variants but {files.variants} contains "
                f"{variant_count}"
            )

        if sample_indexes is not None:
            reader.change_sample_subset(sample_indexes)

        output = np.empty(
            (variant_count, sample_count), dtype=output_dtype
        )
        reader_dtype = np.dtype(np.float32 if dosage else np.int8)
        read_directly = output.dtype == reader_dtype
        for start in range(0, variant_count, _READ_BLOCK_SIZE):
            end = min(start + _READ_BLOCK_SIZE, variant_count)
            if read_directly:
                block = output[start:end, :]
            else:
                block = np.empty(
                    (end - start, sample_count), dtype=reader_dtype
                )
            if dosage:
                reader.read_dosages_range(
                    start, end, block, allele_idx=0
                )
            else:
                reader.read_range(start, end, block, allele_idx=0)
            block[block == -9] = 3
            if not read_directly:
                output[start:end, :] = block

    return output, variants, selected_samples


def read_bed(
    bed_filepref: str | os.PathLike[str],
    dtype: np.dtype | type = np.int8,
    filt_iid: Collection[tuple[str, str]] | None = None,
) -> tuple[np.ndarray, pd.DataFrame, pd.DataFrame]:
    """Backward-compatible BED-only wrapper around :func:`read_genotypes`."""
    return read_genotypes(
        bed_filepref,
        file_format="bed",
        dtype=dtype,
        filt_iid=filt_iid,
    )
