import csv
import os
import shutil
import subprocess
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from fraposa_pgsc.fraposa import (
    _load_pcs_ref,
    _projection_block_size,
    align_study_genotypes,
    bim_varlist,
    compare_variants,
    oadp,
    pca_stu,
    pred_popu_stu,
    standardize,
    svd_online,
)
from fraposa_pgsc.fraposa_runner import main
from fraposa_pgsc.variants import MatchType


@pytest.fixture(scope="session")
def ref_data(tmp_path_factory):
    fn = tmp_path_factory.mktemp("data")
    shutil.copytree("tests/data/", str(fn), dirs_exist_ok=True)
    return fn.resolve()


@pytest.fixture(scope="session")
def filt_id(ref_data):
    df = pd.read_table(os.path.join(ref_data, "example_comm.fam"), header=None)
    subset: list[str] = df[0].to_list()[:100]
    with open(os.path.join(ref_data, "filt.txt"), "w") as filt:
        # fake bim format: FID \t IID \t ...
        [filt.write(x + "\t" + x + "\n") for x in subset]

    return os.path.join(ref_data, "filt.txt")


@pytest.fixture
def duplicate_fid(ref_data, tmp_path_factory):
    fn = tmp_path_factory.mktemp("baddata")
    shutil.copytree("tests/data", str(fn), dirs_exist_ok=True)
    with open(fn / "dup_test.fam", "rt") as f:
        lines = list(csv.reader(f, delimiter="\t"))

    for x in lines:
        # reset FIDs so they share duplicated IDs
        x[0] = "samp001"

    with open(fn / "dup_test.fam", "wt") as f:
        csv.writer(f, delimiter="\t").writerows(lines)

    return fn.resolve()


def test_bad_duplicate_fraposa(duplicate_fid, filt_id):
    """ Duplicate IIDs will fail if they're duplicated in an FID too """
    args = ['fraposa', "--stu_filepref", "dup_test", "thousand_comm", "--stu_filt_iid", filt_id]
    with pytest.raises(ValueError) as excinfo:
        with patch('sys.argv', args):
            cwd = os.getcwd()
            os.chdir(duplicate_fid)
            main()
            os.chdir(cwd)

    assert "duplicated FID + IID" in str(excinfo.value)


def test_duplicate_fraposa(ref_data, filt_id):
    """ Duplicate IIDs will pass if FIDs are distinct """
    args = ['fraposa', "--stu_filepref", "dup_test", "thousand_comm", "--stu_filt_iid", filt_id]
    with patch('sys.argv', args):
        cwd = os.getcwd()
        os.chdir(ref_data)
        main()
        os.chdir(cwd)

    assert _fraposa_finished(ref_data, stu_prefix="dup_test"), "FRAPOSA did not finish in log"
    assert _output_exists(ref_data, stu_prefix="dup_test"), "Missing output files"


@pytest.mark.parametrize("args", [
    ['fraposa', "--stu_filepref", "example_comm", "thousand_comm"],
    ['fraposa', "--stu_filepref", "example_comm", "thousand_comm", "--stu_filt_iid", "filt.txt"]
])
def test_fraposa(ref_data, filt_id, args):
    with patch('sys.argv', args):
        cwd = os.getcwd()
        os.chdir(ref_data)
        main()
        os.chdir(cwd)

    assert _fraposa_finished(ref_data), "FRAPOSA did not finish in log"
    assert _output_exists(ref_data), "Missing output files"


def test_cli_enables_study_dosages():
    args = [
        "fraposa",
        "--stu_filepref",
        "study",
        "--stu-dosage",
        "reference",
    ]
    with patch("sys.argv", args), patch(
        "fraposa_pgsc.fraposa_runner.fp.pca"
    ) as pca_mock:
        main()

    assert pca_mock.call_args.kwargs["stu_dosage"] is True


def _fraposa_finished(ref_data, stu_prefix="example_comm"):
    fn = ref_data / f"{stu_prefix}.log"
    with open(fn, 'r') as f:
        if 'FRAPOSA finished' in f.read():
            return True
        else:
            return False


def _expected_outputs(ref_data, stu_prefix="example_comm"):
    outputs = ["thousand_comm_U.dat",
               "thousand_comm_V.dat",
               "thousand_comm_mnsd.dat",
               "thousand_comm_s.dat",
               "thousand_comm_vars.dat",
               "thousand_comm.pcs",
               f"{stu_prefix}.pcs"]
    return [ref_data / x for x in outputs]


def _output_exists(ref_data, stu_prefix="example_comm"):
    fns = _expected_outputs(ref_data, stu_prefix)
    return all([x.exists() for x in fns])


def _svd_online_reference(U1, d1, V1, b, l):
    """Original implementation retained as a numerical regression oracle."""
    n, k = V1.shape
    p = U1.shape[0]
    b = b.reshape((p, 1))
    b_tilde = b - U1 @ (U1.T @ b)
    b_tilde = b_tilde / np.sqrt(sum(np.square(b_tilde)))
    R = np.concatenate((np.diag(d1), U1.T @ b), axis=1)
    R_tail = np.concatenate(
        (np.zeros((1, k)), b_tilde.T @ b),
        axis=1,
    )
    R = np.concatenate((R, R_tail), axis=0)
    d2, R_Vt = np.linalg.svd(R, full_matrices=False)[1:]
    V_new = np.zeros((k + 1, n + 1))
    V_new[:k, :n] = V1.T
    V_new[k, n] = 1
    V2 = (R_Vt @ V_new).T[:, :l]
    return d2, V2


def test_svd_online_matches_original_implementation():
    rng = np.random.default_rng(20260731)
    p, n, k, l = 32, 12, 6, 4
    U, _ = np.linalg.qr(rng.normal(size=(p, k)))
    V, _ = np.linalg.qr(rng.normal(size=(n, k)))
    singular_values = np.linspace(12.0, 2.0, k)
    sample = rng.normal(size=p)

    expected_s, expected_V = _svd_online_reference(
        U, singular_values, V, sample, l
    )
    observed_s, observed_V = svd_online(U, singular_values, V, sample, l)

    for column in range(l):
        if np.dot(expected_V[:, column], observed_V[:, column]) < 0:
            observed_V[:, column] *= -1
    np.testing.assert_allclose(observed_s, expected_s, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(observed_V, expected_V, rtol=1e-12, atol=1e-12)


def test_bim_varlist_preserves_variant_format():
    bim = pd.DataFrame(
        {
            "chrom": [1, "X"],
            "pos": [101, 202],
            "a1": ["A", "G"],
            "a2": ["C", "T"],
        },
        index=["rs1", "rs2"],
    )

    assert bim_varlist(bim) == ["1:101:A:C", "X:202:G:T"]


def test_core_import_does_not_eagerly_load_optional_features():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; import fraposa_pgsc.fraposa; "
                "assert 'matplotlib.pyplot' not in sys.modules; "
                "assert 'sklearn.neighbors' not in sys.modules"
            ),
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr


def test_projection_block_size_respects_memory_budget():
    block_size = _projection_block_size(
        variant_count=150_000,
        sample_count=10_000,
        projection_memory_mb=64,
    )
    bytes_per_sample = 150_000 * 9

    assert block_size == 49
    assert block_size * bytes_per_sample <= 64 * 1024**2
    assert (block_size + 1) * bytes_per_sample > 64 * 1024**2

    with pytest.raises(ValueError, match="greater than zero"):
        _projection_block_size(150_000, 10_000, 0)


def _legacy_pca_stu(W, mean, std, U, s, V, dim_ref, dim_stu, dim_online):
    result = np.empty((W.shape[1], dim_ref))
    for index in range(W.shape[1]):
        sample = W[:, index].astype(np.float64).reshape((-1, 1))
        standardize(sample, mean, std)
        result[index] = oadp(
            U, s, V, sample, dim_ref, dim_stu, dim_online
        )
    return result


@pytest.mark.parametrize("projection_memory_mb", [0.0009, 64.0])
def test_blocked_oadp_matches_per_sample_projection(projection_memory_mb):
    rng = np.random.default_rng(20260731)
    variant_count, ref_count, study_count = 48, 12, 7
    dim_ref, dim_stu, dim_online = 2, 4, 6
    U, _ = np.linalg.qr(rng.normal(size=(variant_count, dim_online)))
    V, _ = np.linalg.qr(rng.normal(size=(ref_count, dim_online)))
    s = np.linspace(12.0, 2.0, dim_online)
    W = rng.integers(
        0, 3, size=(variant_count, study_count), dtype=np.int8
    )
    W[0, 0] = 3
    W[3, 4] = 3
    mean = rng.uniform(0.5, 1.5, size=(variant_count, 1))
    std = rng.uniform(0.5, 1.2, size=(variant_count, 1))
    pcs_ref = V[:, :dim_ref] * s[:dim_ref]

    expected = _legacy_pca_stu(
        W, mean, std, U, s, V, dim_ref, dim_stu, dim_online
    )
    observed = pca_stu(
        W,
        mean,
        std,
        "oadp",
        U=U,
        s=s,
        V=V,
        pcs_ref=pcs_ref,
        dim_ref=dim_ref,
        dim_stu=dim_stu,
        dim_online=dim_online,
        projection_memory_mb=projection_memory_mb,
    )

    np.testing.assert_allclose(observed, expected, rtol=1e-10, atol=1e-10)


def test_blocked_sp_matches_per_sample_projection():
    rng = np.random.default_rng(19)
    variant_count, study_count, dim_ref = 37, 9, 3
    U = rng.normal(size=(variant_count, dim_ref))
    W = rng.integers(
        0, 3, size=(variant_count, study_count), dtype=np.int8
    )
    W[2, 5] = 3
    mean = rng.uniform(0.5, 1.5, size=(variant_count, 1))
    std = rng.uniform(0.5, 1.2, size=(variant_count, 1))
    expected = np.empty((study_count, dim_ref))
    for index in range(study_count):
        sample = W[:, index].astype(np.float64).reshape((-1, 1))
        standardize(sample, mean, std)
        expected[index] = sample.T @ U

    observed = pca_stu(
        W,
        mean,
        std,
        "sp",
        U=U,
        dim_ref=dim_ref,
        projection_memory_mb=0.001,
    )

    np.testing.assert_allclose(observed, expected, rtol=1e-12, atol=1e-12)


def test_compare_variants_avoids_indexes_when_already_ordered():
    variants = ["1:1:A:C", "1:2:G:T", "1:3:C:G"]

    compared = compare_variants(variants, variants.copy())

    assert compared.match_type == MatchType.ORDERED
    assert compared.study_indexes == []
    assert "already ordered" in repr(compared)


def test_compare_variants_builds_correct_reordering_indexes():
    reference = ["1:1:A:C", "1:2:G:T", "1:3:C:G"]
    study = ["1:3:C:G", "1:1:A:C", "1:2:G:T"]

    compared = compare_variants(reference, study)

    assert compared.match_type == MatchType.DIFFERENT_ORDER
    assert compared.study_indexes == [1, 2, 0]
    assert [study[index] for index in compared.study_indexes] == reference


def test_missing_reference_variants_are_filled_and_standardized_to_zero():
    reference = ["1:1:A:C", "1:2:G:T", "1:3:C:G", "1:4:T:A"]
    study = ["1:3:C:G", "1:1:A:C", "1:99:A:G"]
    study_genotypes = np.array(
        [[0, 1], [2, 0], [1, 2]],
        dtype=np.int8,
    )

    compared = compare_variants(reference, study)
    aligned = align_study_genotypes(study_genotypes, compared)

    assert compared.match_type == MatchType.PARTIAL_OVERLAP
    assert compared.study_indexes == [1, -1, 0, -1]
    np.testing.assert_array_equal(
        aligned,
        np.array(
            [[2, 0], [3, 3], [0, 1], [3, 3]],
            dtype=np.int8,
        ),
    )

    standardized = aligned.astype(np.float64)
    mean = np.array([[1.0], [0.5], [1.5], [0.25]])
    std = np.array([[0.5], [0.25], [0.75], [1.0]])
    standardize(standardized, mean, std)
    np.testing.assert_array_equal(standardized[[1, 3], :], 0)


def test_dosage_alignment_reorders_and_fills_absent_variants():
    reference = ["1:1:A:C", "1:2:G:T", "1:3:C:G", "1:4:T:A"]
    study = ["1:3:C:G", "1:1:A:C", "1:99:A:G"]
    study_dosages = np.array(
        [[0.25, 1.75], [1.2, 0.4], [0.8, 1.1]], dtype=np.float32
    )

    compared = compare_variants(reference, study)
    aligned = align_study_genotypes(study_dosages, compared)

    assert aligned.dtype == np.float32
    np.testing.assert_array_equal(
        aligned,
        np.array(
            [[1.2, 0.4], [3.0, 3.0], [0.25, 1.75], [3.0, 3.0]],
            dtype=np.float32,
        ),
    )


def test_cached_reference_pcs_exclude_sample_ids(tmp_path):
    prefix = tmp_path / "reference"
    pd.DataFrame(
        {
            "FID": ["F1", "F2"],
            "IID": ["I1", "I2"],
            "PC1": [1.5, 2.5],
            "PC2": [3.5, 4.5],
        }
    ).to_csv(f"{prefix}.pcs", sep="\t", index=False)

    np.testing.assert_array_equal(
        _load_pcs_ref(str(prefix)),
        np.array([[1.5, 3.5], [2.5, 4.5]]),
    )


def test_population_prediction_reuses_probability_result(tmp_path):
    ref_prefix = tmp_path / "reference"
    study_prefix = tmp_path / "study"
    pd.DataFrame(
        [["R", "R1", 0.0, 0.0], ["R", "R2", 1.0, 1.0]]
    ).to_csv(f"{ref_prefix}.pcs", sep="\t", header=False, index=False)
    pd.DataFrame(
        [["S", "S1", 0.8, 0.9], ["S", "S2", 0.1, 0.2]]
    ).to_csv(f"{study_prefix}.pcs", sep="\t", header=False, index=False)
    pd.DataFrame(
        [["R", "R1", "A"], ["R", "R2", "B"]]
    ).to_csv(f"{ref_prefix}.popu", sep="\t", header=False, index=False)

    with patch("sklearn.neighbors.KNeighborsClassifier") as classifier:
        instance = classifier.return_value
        instance.classes_ = np.array(["A", "B"])
        instance.predict_proba.return_value = np.array(
            [[0.2, 0.8], [0.9, 0.1]]
        )
        instance.kneighbors.return_value = (
            np.array([[0.1234], [0.5678]]),
            np.array([[1], [0]]),
        )

        predicted, probabilities, distances = pred_popu_stu(
            str(ref_prefix), str(study_prefix), n_neighbors=1
        )

    instance.predict.assert_not_called()
    instance.predict_proba.assert_called_once()
    instance.kneighbors.assert_called_once()
    np.testing.assert_array_equal(predicted, np.array(["B", "A"]))
    assert probabilities == [0.8, 0.9]
    np.testing.assert_array_equal(distances, np.array([0.123, 0.568]))
