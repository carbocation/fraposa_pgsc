import os
from pathlib import Path

import numpy as np
import pandas as pd
import pgenlib
import pytest
import zstandard

from fraposa_pgsc.fraposa import _load_mnsd, _load_pcs_ref, pca, pca_stu
from fraposa_pgsc.genotypes import detect_genotype_files, read_genotypes


VARIANTS = [
    (1, "rs-ref-alt", 0, 101, "C", "A"),
    (1, "rs-missing", 0, 202, "G", "T"),
    (2, "rs-reversed", 0, 303, "A", "G"),
    (2, "rs-four", 0, 404, "T", "C"),
]
SAMPLES = [
    ("F1", "I1"),
    ("F2", "I2"),
    ("F1", "I3"),
    ("F2", "I4"),
]
GENOTYPES = np.array(
    [
        [0, 1, 2, 3],
        [2, 3, 1, 0],
        [1, 2, 0, 1],
        [3, 0, 2, 1],
    ],
    dtype=np.int8,
)


def _write_bed(path: Path, ref_counts: np.ndarray) -> None:
    # PLINK BED stores two-bit ALT-count codes in sample bit positions. These
    # keys are FRAPOSA's REF counts, so REF 0 -> ALT 2 -> binary code 00, etc.
    bed_codes_by_ref_count = {0: 0b00, 1: 0b10, 2: 0b11, 3: 0b01}
    packed = bytearray(b"\x6c\x1b\x01")
    for variant in ref_counts:
        byte = 0
        bit_offset = 0
        for ref_count in variant:
            byte |= bed_codes_by_ref_count[int(ref_count)] << bit_offset
            bit_offset += 2
            if bit_offset == 8:
                packed.append(byte)
                byte = 0
                bit_offset = 0
        if bit_offset:
            packed.append(byte)
    path.write_bytes(packed)


def _write_metadata(
    prefix: Path,
    file_format: str,
    variants: list[tuple],
    samples: list[tuple[str, str]],
    compressed_pvar: bool = False,
) -> None:
    if file_format == "bed":
        with Path(f"{prefix}.bim").open("wt", encoding="utf-8") as bim:
            for variant in variants:
                bim.write("\t".join(map(str, variant)) + "\n")
        with Path(f"{prefix}.fam").open("wt", encoding="utf-8") as fam:
            for fid, iid in samples:
                fam.write(f"{fid}\t{iid}\t0\t0\t0\t-9\n")
        return

    pvar_text = "#CHROM\tPOS\tID\tREF\tALT\n" + "".join(
        f"{chrom}\t{pos}\t{snp}\t{a2}\t{a1}\n"
        for chrom, snp, _cm, pos, a1, a2 in variants
    )
    if compressed_pvar:
        compressed = zstandard.ZstdCompressor().compress(pvar_text.encode())
        Path(f"{prefix}.pvar.zst").write_bytes(compressed)
    else:
        Path(f"{prefix}.pvar").write_text(pvar_text, encoding="utf-8")

    with Path(f"{prefix}.psam").open("wt", encoding="utf-8") as psam:
        psam.write("#FID\tIID\tPAT\tMAT\tSEX\tPHENO1\n")
        for fid, iid in samples:
            psam.write(f"{fid}\t{iid}\t0\t0\t0\t-9\n")


def _write_fileset(
    prefix: Path,
    file_format: str,
    genotypes: np.ndarray = GENOTYPES,
    variants: list[tuple] = VARIANTS,
    samples: list[tuple[str, str]] = SAMPLES,
    compressed_pvar: bool = False,
    dosages: np.ndarray | None = None,
) -> None:
    _write_metadata(prefix, file_format, variants, samples, compressed_pvar)
    if file_format == "bed":
        if dosages is not None:
            raise ValueError("BED test files cannot store dosages")
        _write_bed(Path(f"{prefix}.bed"), genotypes)
        return

    if dosages is not None:
        alt_dosages = np.where(dosages == 3, -9, 2 - dosages).astype(
            np.float32
        )
        with pgenlib.PgenWriter(
            os.fsencode(f"{prefix}.pgen"),
            len(samples),
            variant_ct=len(variants),
            nonref_flags=False,
            dosage_present=True,
        ) as writer:
            writer.append_dosages_batch(alt_dosages)
        return

    alt_counts = np.where(genotypes == 3, -9, 2 - genotypes).astype(np.int8)
    with pgenlib.PgenWriter(
        os.fsencode(f"{prefix}.pgen"),
        len(samples),
        variant_ct=len(variants),
        nonref_flags=False,
    ) as writer:
        writer.append_biallelic_batch(alt_counts)


@pytest.fixture
def paired_filesets(tmp_path):
    bed_prefix = tmp_path / "tiny_bed"
    pgen_prefix = tmp_path / "tiny_pgen"
    _write_fileset(bed_prefix, "bed")
    _write_fileset(pgen_prefix, "pgen")
    return bed_prefix, pgen_prefix


def test_bed_and_pgen_read_identically(paired_filesets):
    bed_prefix, pgen_prefix = paired_filesets
    bed, bim, fam = read_genotypes(bed_prefix)
    pgen, pvar, psam = read_genotypes(pgen_prefix)

    np.testing.assert_array_equal(bed, GENOTYPES)
    np.testing.assert_array_equal(pgen, GENOTYPES)
    pd.testing.assert_frame_equal(bim, pvar)
    pd.testing.assert_frame_equal(
        fam[["fid", "iid"]], psam[["fid", "iid"]], check_dtype=False
    )


def test_pgen_dosages_preserve_ref_counts_missing_and_sample_order(tmp_path):
    prefix = tmp_path / "dosages"
    dosages = np.array(
        [
            [0.0, 0.3333, 1.2345, 3.0],
            [2.0, 1.75, 1.0, 0.49],
            [0.125, 1.5, 1.875, 0.625],
            [1.1, 0.0, 2.0, 0.9],
        ],
        dtype=np.float32,
    )
    _write_fileset(prefix, "pgen", dosages=dosages)

    observed, _variants, samples = read_genotypes(prefix, dosage=True)

    assert observed.dtype == np.float32
    assert list(zip(samples["fid"], samples["iid"])) == SAMPLES
    np.testing.assert_allclose(observed, dosages, atol=1 / 16384)
    assert observed[0, 3] == 3.0

    selected, _variants, selected_samples = read_genotypes(
        prefix,
        dosage=True,
        filt_iid={("F1", "I3"), ("F1", "I1")},
    )
    assert list(zip(selected_samples["fid"], selected_samples["iid"])) == [
        ("F1", "I1"),
        ("F1", "I3"),
    ]
    np.testing.assert_allclose(selected, dosages[:, [0, 2]], atol=1 / 16384)


def test_pgen_dosage_mode_falls_back_to_hard_calls(paired_filesets):
    _bed_prefix, pgen_prefix = paired_filesets

    observed, _variants, _samples = read_genotypes(
        pgen_prefix, dosage=True
    )

    assert observed.dtype == np.float32
    np.testing.assert_array_equal(observed, GENOTYPES.astype(np.float32))


def test_dosage_mode_rejects_bed_and_nonfloating_dtype(paired_filesets):
    bed_prefix, pgen_prefix = paired_filesets

    with pytest.raises(ValueError, match="requires a PGEN fileset"):
        read_genotypes(bed_prefix, dosage=True)
    with pytest.raises(ValueError, match="floating-point dtype"):
        read_genotypes(pgen_prefix, dosage=True, dtype=np.int8)


@pytest.mark.parametrize("file_format", ["bed", "pgen"])
def test_sample_filter_preserves_fileset_order(paired_filesets, file_format):
    prefix = paired_filesets[0 if file_format == "bed" else 1]
    selected = {("F1", "I3"), ("F1", "I1")}
    genotypes, _variants, samples = read_genotypes(
        prefix, file_format=file_format, filt_iid=selected
    )

    assert list(zip(samples["fid"], samples["iid"])) == [
        ("F1", "I1"),
        ("F1", "I3"),
    ]
    np.testing.assert_array_equal(genotypes, GENOTYPES[:, [0, 2]])


def test_compressed_pvar_is_supported(tmp_path):
    prefix = tmp_path / "compressed"
    _write_fileset(prefix, "pgen", compressed_pvar=True)

    genotypes, variants, _samples = read_genotypes(prefix)

    np.testing.assert_array_equal(genotypes, GENOTYPES)
    assert variants.index.tolist() == [variant[1] for variant in VARIANTS]


def test_psam_without_fid_uses_plink_missing_fid(tmp_path):
    prefix = tmp_path / "iid_only"
    _write_fileset(prefix, "pgen")
    Path(f"{prefix}.psam").write_text(
        "#IID\n" + "".join(f"{iid}\n" for _fid, iid in SAMPLES),
        encoding="utf-8",
    )

    _genotypes, _variants, samples = read_genotypes(prefix)

    assert samples["fid"].tolist() == ["0"] * len(SAMPLES)
    assert samples["iid"].tolist() == [iid for _fid, iid in SAMPLES]


def test_auto_detection_rejects_ambiguous_prefix(tmp_path):
    prefix = tmp_path / "ambiguous"
    _write_fileset(prefix, "bed")
    _write_fileset(prefix, "pgen")

    with pytest.raises(ValueError, match="Both BED and PGEN"):
        detect_genotype_files(prefix)

    assert detect_genotype_files(prefix, "bed").file_format == "bed"
    assert detect_genotype_files(prefix, "pgen").file_format == "pgen"


def test_incomplete_fileset_has_actionable_error(tmp_path):
    prefix = tmp_path / "incomplete"
    Path(f"{prefix}.pgen").touch()

    with pytest.raises(FileNotFoundError, match=r"\.psam.*\.pvar"):
        read_genotypes(prefix, file_format="pgen")


def test_multiallelic_pvar_is_rejected(tmp_path):
    prefix = tmp_path / "multiallelic"
    _write_fileset(prefix, "pgen")
    pvar = Path(f"{prefix}.pvar")
    pvar.write_text(
        pvar.read_text(encoding="utf-8").replace(
            "101\trs-ref-alt\tA\tC", "101\trs-ref-alt\tA\tC,G"
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Multiallelic variant rs-ref-alt"):
        read_genotypes(prefix)


def test_pgen_metadata_count_mismatches_are_actionable(tmp_path):
    sample_prefix = tmp_path / "sample_mismatch"
    _write_fileset(sample_prefix, "pgen")
    psam = Path(f"{sample_prefix}.psam")
    psam.write_text(
        "\n".join(psam.read_text(encoding="utf-8").splitlines()[:-1]) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Sample count mismatch"):
        read_genotypes(sample_prefix)

    variant_prefix = tmp_path / "variant_mismatch"
    _write_fileset(variant_prefix, "pgen")
    pvar = Path(f"{variant_prefix}.pvar")
    pvar.write_text(
        "\n".join(pvar.read_text(encoding="utf-8").splitlines()[:-1]) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Variant count mismatch"):
        read_genotypes(variant_prefix)


@pytest.mark.parametrize("file_format", ["bed", "pgen"])
def test_duplicate_fid_iid_is_rejected_without_filter(tmp_path, file_format):
    prefix = tmp_path / file_format
    samples = [("F1", "duplicate"), ("F1", "duplicate"), ("F2", "unique")]
    genotypes = GENOTYPES[:, :3]
    _write_fileset(prefix, file_format, genotypes=genotypes, samples=samples)

    with pytest.raises(ValueError, match=r"duplicated FID \+ IID"):
        read_genotypes(prefix)


def _align_pc_signs(expected: np.ndarray, observed: np.ndarray) -> np.ndarray:
    aligned = observed.copy()
    for column in range(expected.shape[1]):
        if np.dot(expected[:, column], aligned[:, column]) < 0:
            aligned[:, column] *= -1
    return aligned


def test_oadp_is_numerically_equivalent_for_bed_and_pgen(tmp_path):
    rng = np.random.default_rng(20260730)
    ref_genotypes = rng.integers(0, 3, size=(20, 10), dtype=np.int8)
    stu_genotypes = rng.integers(0, 3, size=(20, 4), dtype=np.int8)
    ref_genotypes[0, 0] = 3
    stu_genotypes[1, 1] = 3
    variants = [
        (1, f"rs{index}", 0, 1000 + index, "C", "A")
        for index in range(20)
    ]
    ref_samples = [("REF", f"R{index}") for index in range(10)]
    stu_samples = [("STU", f"S{index}") for index in range(4)]

    bed_ref = tmp_path / "bed_ref"
    bed_stu = tmp_path / "bed_stu"
    pgen_ref = tmp_path / "pgen_ref"
    pgen_stu = tmp_path / "pgen_stu"
    _write_fileset(
        bed_ref, "bed", ref_genotypes, variants=variants, samples=ref_samples
    )
    _write_fileset(
        bed_stu, "bed", stu_genotypes, variants=variants, samples=stu_samples
    )
    _write_fileset(
        pgen_ref, "pgen", ref_genotypes, variants=variants, samples=ref_samples
    )
    _write_fileset(
        pgen_stu, "pgen", stu_genotypes, variants=variants, samples=stu_samples
    )

    common = {
        "method": "oadp",
        "dim_ref": 2,
        "dim_stu": 4,
        "dim_online": 6,
        "dim_rand": 12,
    }
    pca(
        str(bed_ref),
        str(bed_stu),
        out_filepref=str(tmp_path / "bed_projection"),
        ref_format="bed",
        stu_format="bed",
        **common,
    )
    pca(
        str(pgen_ref),
        str(pgen_stu),
        out_filepref=str(tmp_path / "pgen_projection"),
        ref_format="pgen",
        stu_format="pgen",
        **common,
    )

    bed_ref_pcs = pd.read_csv(f"{bed_ref}.pcs", sep="\t").iloc[:, 2:].to_numpy()
    pgen_ref_pcs = pd.read_csv(f"{pgen_ref}.pcs", sep="\t").iloc[:, 2:].to_numpy()
    bed_stu_pcs = pd.read_csv(
        tmp_path / "bed_projection.pcs", sep="\t"
    ).iloc[:, 2:].to_numpy()
    pgen_stu_pcs = pd.read_csv(
        tmp_path / "pgen_projection.pcs", sep="\t"
    ).iloc[:, 2:].to_numpy()

    np.testing.assert_allclose(
        bed_ref_pcs, _align_pc_signs(bed_ref_pcs, pgen_ref_pcs), atol=1e-4
    )
    np.testing.assert_allclose(
        bed_stu_pcs, _align_pc_signs(bed_stu_pcs, pgen_stu_pcs), atol=1e-4
    )


def test_oadp_study_projection_uses_pgen_dosages(tmp_path):
    rng = np.random.default_rng(20260813)
    ref_genotypes = rng.integers(0, 3, size=(24, 12), dtype=np.int8)
    study_dosages = rng.integers(
        0, 3, size=(24, 5), dtype=np.int8
    ).astype(np.float32)
    study_dosages[0, 0] = 0.35
    study_dosages[1, 1] = 1.72
    study_dosages[2, 2] = 0.86
    study_dosages[3, 3] = 1.31
    study_dosages[4, 4] = 0.58
    study_dosages[5, 0] = 3.0
    variants = [
        (1, f"rs{index}", 0, 1000 + index, "C", "A")
        for index in range(24)
    ]
    ref_samples = [("REF", f"R{index}") for index in range(12)]
    study_samples = [("STU", f"S{index}") for index in range(5)]
    ref_prefix = tmp_path / "reference"
    study_prefix = tmp_path / "study"
    dosage_output = tmp_path / "dosage_projection"
    hardcall_output = tmp_path / "hardcall_projection"
    _write_fileset(
        ref_prefix,
        "pgen",
        ref_genotypes,
        variants=variants,
        samples=ref_samples,
    )
    _write_fileset(
        study_prefix,
        "pgen",
        variants=variants,
        samples=study_samples,
        dosages=study_dosages,
    )
    common = {
        "method": "oadp",
        "dim_ref": 2,
        "dim_stu": 4,
        "dim_online": 6,
        "dim_rand": 12,
        "ref_format": "pgen",
        "stu_format": "pgen",
    }
    pca(
        str(ref_prefix),
        out_filepref=str(tmp_path / "reference_build"),
        **common,
    )
    pca(
        str(ref_prefix),
        str(study_prefix),
        out_filepref=str(dosage_output),
        stu_dosage=True,
        **common,
    )
    pca(
        str(ref_prefix),
        str(study_prefix),
        out_filepref=str(hardcall_output),
        **common,
    )

    decoded, _variants, _samples = read_genotypes(
        study_prefix, file_format="pgen", dosage=True
    )
    X_mean, X_std = _load_mnsd(str(ref_prefix))
    s = np.loadtxt(f"{ref_prefix}_s.dat")[:6]
    U = np.loadtxt(f"{ref_prefix}_U.dat")[:, :6]
    V = np.loadtxt(f"{ref_prefix}_V.dat")[:, :6]
    expected = pca_stu(
        decoded,
        X_mean,
        X_std,
        "oadp",
        U=U,
        s=s,
        V=V,
        pcs_ref=_load_pcs_ref(str(ref_prefix))[:, :2],
        dim_ref=2,
        dim_stu=4,
        dim_online=6,
    )
    observed = pd.read_csv(
        f"{dosage_output}.pcs", sep="\t"
    ).iloc[:, 2:].to_numpy()
    hardcall = pd.read_csv(
        f"{hardcall_output}.pcs", sep="\t"
    ).iloc[:, 2:].to_numpy()

    np.testing.assert_allclose(observed, expected, atol=5.1e-5)
    assert not np.allclose(observed, hardcall, atol=1e-4)
    assert "PGEN dosages with hard-call fallback" in Path(
        f"{dosage_output}.log"
    ).read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("stu_filepref", "method", "message"),
    [
        (None, "oadp", "requires a study dataset"),
        ("unused-study", "sp", "only supported with method='oadp'"),
    ],
)
def test_pca_rejects_invalid_dosage_scope(stu_filepref, method, message):
    with pytest.raises(ValueError, match=message):
        pca(
            "unused-reference",
            stu_filepref=stu_filepref,
            method=method,
            stu_dosage=True,
        )


@pytest.mark.parametrize("file_format", ["bed", "pgen"])
def test_projection_fills_missing_reference_variants(tmp_path, file_format):
    rng = np.random.default_rng(20260731)
    ref_genotypes = rng.integers(0, 3, size=(20, 10), dtype=np.int8)
    complete_study = rng.integers(0, 3, size=(20, 4), dtype=np.int8)
    variants = [
        (1, f"rs{index}", 0, 1000 + index, "C", "A")
        for index in range(20)
    ]
    ref_samples = [("REF", f"R{index}") for index in range(10)]
    study_samples = [("STU", f"S{index}") for index in range(4)]
    absent_indexes = {3, 7}
    complete_study[list(absent_indexes), :] = 3

    # Present reference variants are deliberately reversed and followed by a
    # study-only variant to exercise ordering, missing rows, and extra rows.
    present_indexes = [
        index for index in reversed(range(20)) if index not in absent_indexes
    ]
    partial_variants = [variants[index] for index in present_indexes]
    partial_variants.append((2, "study-only", 0, 9000, "G", "T"))
    partial_genotypes = complete_study[present_indexes, :]
    partial_genotypes = np.vstack(
        (
            partial_genotypes,
            rng.integers(0, 3, size=(1, 4), dtype=np.int8),
        )
    )

    ref_prefix = tmp_path / f"{file_format}_ref"
    complete_prefix = tmp_path / f"{file_format}_complete"
    partial_prefix = tmp_path / f"{file_format}_partial"
    _write_fileset(
        ref_prefix,
        file_format,
        ref_genotypes,
        variants=variants,
        samples=ref_samples,
    )
    _write_fileset(
        complete_prefix,
        file_format,
        complete_study,
        variants=variants,
        samples=study_samples,
    )
    _write_fileset(
        partial_prefix,
        file_format,
        partial_genotypes,
        variants=partial_variants,
        samples=study_samples,
    )

    common = {
        "method": "oadp",
        "dim_ref": 2,
        "dim_stu": 4,
        "dim_online": 6,
        "dim_rand": 12,
        "ref_format": file_format,
        "stu_format": file_format,
    }
    complete_output = tmp_path / f"{file_format}_complete_projection"
    partial_output = tmp_path / f"{file_format}_partial_projection"
    pca(
        str(ref_prefix),
        out_filepref=str(tmp_path / f"{file_format}_reference_build"),
        **common,
    )
    pca(
        str(ref_prefix),
        str(complete_prefix),
        out_filepref=str(complete_output),
        **common,
    )
    pca(
        str(ref_prefix),
        str(partial_prefix),
        out_filepref=str(partial_output),
        **common,
    )

    complete_pcs = pd.read_csv(
        f"{complete_output}.pcs", sep="\t"
    ).iloc[:, 2:].to_numpy()
    partial_pcs = pd.read_csv(
        f"{partial_output}.pcs", sep="\t"
    ).iloc[:, 2:].to_numpy()
    np.testing.assert_array_equal(partial_pcs, complete_pcs)
