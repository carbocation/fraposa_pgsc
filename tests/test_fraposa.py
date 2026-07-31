import csv
import os
import shutil
import subprocess
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from fraposa_pgsc.fraposa import bim_varlist, svd_online
from fraposa_pgsc.fraposa_runner import main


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
