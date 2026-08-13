## FRAPOSA: Fast and Robust Ancestry Prediction by Online singular value decomposition and Shrinkage Adjustment
## Original Author: David (Daiwei) Zhang
## Modifications: Samuel Lambert

import numpy as np
import pandas as pd

from fraposa_pgsc.genotypes import read_bed, read_genotypes
from fraposa_pgsc.variants import MatchType, Variants

import os.path
import time
from datetime import datetime
import sys
import logging
from sklearn.utils.extmath import randomized_svd
from typing import Union


_DEFAULT_PROJECTION_MEMORY_MB = 64.0
_ALIGNMENT_COPY_MEMORY_BYTES = 64 * 1024**2


def create_logger(out_filepref='fraposa'):
    log = logging.getLogger()
    log.handlers = [] # Avoid duplicated logs in interactive modes
    log_level = logging.INFO
    log.setLevel(logging.INFO)
    # create file handler which logs even debug messages
    filename = os.path.join(out_filepref + '.log')
    fh = logging.FileHandler(filename, 'w')
    fh.setLevel(log_level)
    log.addHandler(fh)
    # create console handler with a higher log level
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(log_level)
    log.addHandler(ch)
    return log


def svd_eigcov(XTX):
    ssq, V = np.linalg.eigh(XTX)
    V = np.squeeze(V)
    ssq = np.squeeze(ssq)
    s = np.sqrt(abs(ssq))
    V = V.T[::-1].T
    s = s[::-1]
    return s, V


def _svd_online_from_projection(d1, V1, projection, residual_component, l=None):
    n, k = V1.shape
    if l is None:
        l = k
    assert len(d1) == k
    assert(l <= k)
    projection = np.asarray(projection).reshape(k)

    R = np.zeros(
        (k + 1, k + 1),
        dtype=np.result_type(d1, projection, residual_component),
    )
    R[np.arange(k), np.arange(k)] = d1
    R[:k, k] = projection
    R[k, k] = residual_component
    d2, R_Vt = np.linalg.svd(R, full_matrices=False)[1:]
    # TODO: Try using chomsky decomposition on R to speed up
    # Since R is triangular
    # Eigencomposition's runtime is the same as svd's
    # d2, R_V = svd_eigcov(R.T @ R)
    # R_Vt = R_V.T
    V2 = np.empty((n + 1, l), dtype=np.result_type(V1, R_Vt))
    V2[:n] = V1 @ R_Vt[:l, :k].T
    V2[n] = R_Vt[:l, k]
    return d2, V2


def svd_online(U1, d1, V1, b, l=None):
    assert U1.shape[1] == V1.shape[1]
    b = np.asarray(b).reshape(-1)
    assert U1.shape[0] == len(b)

    projection = U1.T @ b
    residual = b - U1 @ projection
    residual_component = np.dot(residual, b) / np.linalg.norm(residual)
    return _svd_online_from_projection(
        d1, V1, projection, residual_component, l
    )


def procrustes(Y_mat, X_mat, return_transformed=False):
    ''' Find the best transformation from X to Y '''
    X = np.array(X_mat, dtype=np.double, copy=True)
    Y = np.array(Y_mat, dtype=np.double, copy=True)
    n_X = X.shape[0]
    X_mean = np.mean(X, 0)
    Y_mean = np.mean(Y, 0)
    X -= X_mean
    Y -= Y_mean
    C = Y.T @ X
    U, s, VT = np.linalg.svd(C, full_matrices=False)
    trXX = np.sum(X**2)
    trS = np.sum(s)
    R = VT.T @ U.T
    rho = trS / trXX
    c = Y_mean - rho * X_mean @ R
    if return_transformed:
        X_new = X_mat @ R * rho + c
        return R, rho, c, X_new
    else:
        return R, rho, c


def procrustes_diffdim(Y_mat, X_mat, n_iter_max=10000, epsilon_min=1e-6, return_transformed=False):
    X = np.array(X_mat, dtype=np.double, copy=True)
    Y = np.array(Y_mat, dtype=np.double, copy=True)
    n_X, p_X = X.shape
    n_Y, p_Y = Y.shape
    assert n_X == n_Y
    assert p_X >= p_Y
    if p_X == p_Y:
        return procrustes(Y, X, return_transformed)
    else:
        Z = np.zeros((n_X, p_X - p_Y))
        for i in range(n_iter_max):
            W = np.hstack((Y, Z))
            R, rho, c = procrustes(W, X)
            X_new = X @ R * rho + c
            Z_new = X_new[:, p_Y:]
            Z_new_mean = np.mean(Z_new, 0)
            Z_new_centered = Z_new - Z_new_mean
            Z_diff = Z_new - Z
            epsilon = np.sum(Z_diff**2) / np.sum(Z_new_centered**2)
            if(epsilon < epsilon_min):
                break
            else:
                Z = Z_new
        if return_transformed:
            return R, rho, c, X_new
        else:
            return R, rho, c


def bim_varlist(bim):
    compcols = ['chrom', 'pos', 'a1', 'a2']
    return [
        ':'.join(map(str, row))
        for row in bim[compcols].itertuples(index=False, name=None)
    ]


def compare_variants(ref_variants: Union[pd.DataFrame, list[str]],
                     study_variants: Union[pd.DataFrame, list[str]]) -> Variants:
    """Build a reference-to-study variant mapping for genotype alignment."""
    ref_vars: list[str]
    stu_vars: list[str]
    match (ref_variants, study_variants):
        case (pd.DataFrame(), pd.DataFrame()):
            ref_vars = bim_varlist(ref_variants)
            stu_vars = bim_varlist(study_variants)
        case (list(), list()):
            ref_vars = ref_variants
            stu_vars = study_variants
        case _:
            raise TypeError(f"Invalid variant types: {type(ref_variants)} and {type(study_variants)}")

    match_type = check_varlist(ref_vars, stu_vars)
    ordered_stu_vars: list[str]
    study_indexes: list[int]

    match match_type:
        case MatchType.ORDERED:
            logging.info("Variants match across reference and study datasets")
            ordered_stu_vars = ref_vars
            study_indexes = []
        case MatchType.DIFFERENT_ORDER | MatchType.PARTIAL_OVERLAP:
            if len(set(ref_vars)) != len(ref_vars):
                raise ValueError(
                    "Reference variants contain duplicated comparison keys"
                )
            if len(set(stu_vars)) != len(stu_vars):
                raise ValueError(
                    "Study variants contain duplicated comparison keys"
                )
            study_indexed = {
                variant: index for index, variant in enumerate(stu_vars)
            }
            ordered_stu_vars = ref_vars
            study_indexes = [
                study_indexed.get(variant, -1) for variant in ref_vars
            ]
            missing_count = sum(index < 0 for index in study_indexes)
            matched_count = len(ref_vars) - missing_count
            extra_count = len(stu_vars) - matched_count
            if match_type == MatchType.DIFFERENT_ORDER:
                logging.warning("Re-ordering study variants")
            else:
                logging.warning(
                    "Aligning study variants: matched %d / %d reference "
                    "variants; filling %d absent variants with missing "
                    "genotypes; ignoring %d study-only variants",
                    matched_count,
                    len(ref_vars),
                    missing_count,
                    extra_count,
                )
        case _:
            raise TypeError(f"Invalid match type {match_type}")

    return Variants(reference_variants=ref_vars,
                    study_variants=ordered_stu_vars,
                    match_type=match_type,
                    study_indexes=study_indexes)


def check_varlist(ref_vl: list[str], stu_vl: list[str]) -> MatchType:
    if ref_vl == stu_vl:
        return MatchType.ORDERED
    if len(ref_vl) == len(stu_vl) and set(ref_vl) == set(stu_vl):
        return MatchType.DIFFERENT_ORDER
    return MatchType.PARTIAL_OVERLAP


def align_study_genotypes(W, variants: Variants, miss=3):
    """Return study genotypes in reference order, filling absent rows."""
    if variants.match_type == MatchType.ORDERED:
        return W

    study_indexes = np.asarray(variants.study_indexes, dtype=np.int64)
    aligned = np.full(
        (len(variants.reference_variants), W.shape[1]),
        miss,
        dtype=W.dtype,
    )
    matched = study_indexes >= 0
    reference_rows = np.flatnonzero(matched)
    source_rows = study_indexes[matched]
    bytes_per_row = W.shape[1] * W.dtype.itemsize
    rows_per_block = max(
        1,
        min(
            len(reference_rows),
            _ALIGNMENT_COPY_MEMORY_BYTES // max(bytes_per_row, 1),
        ),
    )
    for start in range(0, len(reference_rows), rows_per_block):
        stop = min(start + rows_per_block, len(reference_rows))
        aligned[reference_rows[start:stop], :] = W[
            source_rows[start:stop], :
        ]
    return aligned


def save_vars_bim(bim, loc_output):
    with open(loc_output, 'w') as outf:
        outf.write('\n'.join(bim_varlist(bim)))


def standardize(X, mean=None, std=None, miss=3):
    assert np.issubdtype(X.dtype, np.floating)
    p, n = X.shape
    is_miss = X == miss
    if (mean is None) or (std is None):
        mean = np.zeros(p)
        std = np.zeros(p)
        for i in range(p):
            row_nomiss = X[i,:][~is_miss[i,:]]
            mean[i] = np.mean(row_nomiss)
            std[i] = np.std(row_nomiss)
        std[std == 0] = 1
    mean = mean.reshape((-1, 1))
    std = std.reshape((-1, 1))
    X -= mean
    X /= std
    X[is_miss] = 0
    return mean, std


def eig_ref(X):
    print('Calculating reference covariance matrix...')
    XTX = X.T @ X
    print('Eigendecomposition on reference covariance matrix...')
    s, V = svd_eigcov(XTX)
    return s, V, XTX


def ref_aug_procrustes(pcs_ref, pcs_aug):
    n_ref, p_ref = pcs_ref.shape
    n_aug, p_aug = pcs_aug.shape
    assert n_aug == n_ref + 1
    assert p_aug >= p_ref
    pcs_aug_head = pcs_aug[:-1, :]
    pcs_aug_tail = pcs_aug[-1, :].reshape((1,-1))
    R, rho, c = procrustes_diffdim(pcs_ref, pcs_aug_head)
    pcs_aug_tail_trsfed = pcs_aug_tail @ R * rho + c
    return pcs_aug_tail_trsfed.flatten()


def oadp(U, s, V, b, dim_ref=4, dim_stu=None, dim_online=None):
    if dim_stu is None:
        dim_stu = dim_ref * 2
    if dim_online is None:
        dim_online = dim_stu * 2
    pcs_ref = V[:, :dim_ref] * s[:dim_ref]
    s_aug, V_aug = svd_online(U[:,:dim_online], s[:dim_online], V[:,:dim_online], b)
    s_aug, V_aug = s_aug[:dim_stu], V_aug[:, :dim_stu]
    pcs_aug = V_aug * s_aug
    pcs_stu = ref_aug_procrustes(pcs_ref, pcs_aug)
    return pcs_stu[:dim_ref]


def _projection_block_size(
    variant_count,
    sample_count,
    projection_memory_mb=_DEFAULT_PROJECTION_MEMORY_MB,
):
    if not np.isfinite(projection_memory_mb) or projection_memory_mb <= 0:
        raise ValueError(
            "projection_memory_mb must be a finite value greater than zero"
        )
    if sample_count == 0:
        return 1

    memory_bytes = int(projection_memory_mb * 1024**2)
    bytes_per_sample = variant_count * (
        np.dtype(np.float64).itemsize + np.dtype(np.bool_).itemsize
    )
    if bytes_per_sample == 0:
        return sample_count
    return max(1, min(sample_count, memory_bytes // bytes_per_sample))


def _standardize_study_block(W, start, stop, X_mean, X_std, miss=3):
    block = W[:, start:stop].astype(np.float64)
    is_miss = block == miss
    block -= np.asarray(X_mean).reshape((-1, 1))
    block /= np.asarray(X_std).reshape((-1, 1))
    block[is_miss] = 0
    return block


def _online_residual_components(U, gram, block, projections):
    b_squared = np.einsum("ij,ij->j", block, block, optimize=True)
    projection_squared = np.einsum(
        "ij,ij->j", projections, projections, optimize=True
    )
    gram_projections = gram @ projections
    residual_squared = (
        b_squared
        - 2 * projection_squared
        + np.einsum(
            "ij,ij->j", projections, gram_projections, optimize=True
        )
    )
    residual_dot_b = b_squared - projection_squared

    scale = np.maximum(b_squared, 1.0)
    unstable = residual_squared <= np.finfo(np.float64).eps * 64 * scale
    residual_components = np.empty(block.shape[1], dtype=np.float64)
    stable = ~unstable
    residual_components[stable] = (
        residual_dot_b[stable] / np.sqrt(residual_squared[stable])
    )

    # The scalar formula avoids a variant-length residual for the normal case.
    # Fall back to the direct calculation near zero to avoid cancellation.
    for index in np.flatnonzero(unstable):
        residual = block[:, index] - U @ projections[:, index]
        residual_components[index] = (
            np.dot(residual, block[:, index]) / np.linalg.norm(residual)
        )
    return residual_components


def _oadp_from_projection(
    s,
    V,
    projection,
    residual_component,
    pcs_ref,
    dim_ref,
    dim_stu,
):
    s_aug, V_aug = _svd_online_from_projection(
        s, V, projection, residual_component
    )
    pcs_aug = V_aug[:, :dim_stu] * s_aug[:dim_stu]
    return ref_aug_procrustes(pcs_ref, pcs_aug)[:dim_ref]


def adp(XTX, X, w, pcs_ref, dim_stu=None):
    dim_ref = pcs_ref.shape[1]
    if dim_stu is None:
        dim_stu = dim_ref * 2
    w = w.reshape((-1,1))
    XTw = X.T @ w
    wTw = w.T @ w
    XTX_aug = np.vstack((np.hstack((XTX, XTw)), np.hstack((XTw.T, wTw))))
    s_aug, V_aug = svd_eigcov(XTX_aug)
    s_aug = s_aug[:dim_stu]
    V_aug = V_aug[:, :dim_stu]
    pcs_aug = V_aug * s_aug
    pcs_stu = ref_aug_procrustes(pcs_ref, pcs_aug)
    return pcs_stu[:dim_ref]


def pca_stu(W, X_mean, X_std, method,
            U=None, s=None, V=None, XTX=None, X=None, pcs_ref=None,
            dim_ref=None, dim_stu=None, dim_online=None,
            projection_memory_mb=_DEFAULT_PROJECTION_MEMORY_MB):
    p_stu, n_stu = W.shape
    pcs_stu = np.zeros((n_stu, dim_ref))

    if method == 'oadp':
        assert all([a is not None for a in [U, s, V, dim_ref, dim_stu, dim_online]])
    if method == 'ap':
        assert all([a is not None for a in [U, dim_ref]])
    if method == 'sp':
        assert all([a is not None for a in [U, dim_ref]])
    if method == 'adp':
        assert all([a is not None for a in [XTX, X, pcs_ref, dim_ref, dim_stu]])

    reporting_chunk = (n_stu // 10)
    if reporting_chunk == 0:
        reporting_chunk = 1

    block_size = _projection_block_size(
        p_stu, n_stu, projection_memory_mb
    )
    next_report = reporting_chunk

    if method in ['oadp', 'sp', 'ap']:
        if method == 'oadp':
            U_online = U[:, :dim_online]
            s_online = s[:dim_online]
            V_online = V[:, :dim_online]
            gram = U_online.T @ U_online
            # Rebuild from the same cached V and s values used by legacy OADP.
            # The separately saved .pcs file is rounded independently.
            pcs_ref = V_online[:, :dim_ref] * s_online[:dim_ref]
        else:
            U_projection = U[:, :dim_ref]

        logging.info(
            'Projection block size: %d samples (%.1f MiB memory target).',
            block_size,
            projection_memory_mb,
        )
        for start in range(0, n_stu, block_size):
            stop = min(start + block_size, n_stu)
            block = _standardize_study_block(
                W, start, stop, X_mean, X_std
            )
            if method == 'oadp':
                projections = U_online.T @ block
                residual_components = _online_residual_components(
                    U_online, gram, block, projections
                )
                for offset, sample_index in enumerate(range(start, stop)):
                    pcs_stu[sample_index, :] = _oadp_from_projection(
                        s_online,
                        V_online,
                        projections[:, offset],
                        residual_components[offset],
                        pcs_ref,
                        dim_ref,
                        dim_stu,
                    )
            else:
                pcs_stu[start:stop, :] = block.T @ U_projection

            while next_report <= stop:
                logging.info(
                    'Finished %d out of %d study samples.',
                    next_report,
                    n_stu,
                )
                next_report += reporting_chunk
        if n_stu and next_report - reporting_chunk != n_stu:
            logging.info('Finished %d out of %d study samples.', n_stu, n_stu)
    else:
        for i in range(n_stu):
            w = W[:,i].astype(np.float64).reshape((-1,1))
            standardize(w, X_mean, X_std, miss=3)
            if method =='adp':
                pcs_stu[i,:] = adp(XTX, X, w, pcs_ref, dim_stu=dim_stu)
            if (i+1) % reporting_chunk == 0:
                logging.info('Finished {} out of {} study samples.'.format(i+1, n_stu))

    del W
    return pcs_stu


def _write_pcs(df_pcs, df_fam, colnames, filepref, output_fmt, stage='REFERENCE'):
    pcs_ref = pd.DataFrame(data=df_pcs, index=df_fam[["fid", "iid"]], columns=colnames)
    pcs_ref.index = pd.MultiIndex.from_tuples(pcs_ref.index, names=['FID', 'IID'])
    pcs_ref = pcs_ref.reset_index()  # index to normal columns

    # FID is always a string
    if all(pcs_ref["FID"] == "0"):
        # column is present but missing data
        pcs_ref["FID"] = pcs_ref["IID"]

    pcs_ref.to_csv(filepref + '.pcs', sep='\t', header=True, index=False, float_format=output_fmt)
    logging.info('{} PC scores saved to {}.pcs'.format(stage, filepref))


def _load_pcs_ref(ref_filepref):
    """Returns numpy array from pcs file that has row/column names"""
    return pd.read_csv(ref_filepref + '.pcs', sep='\t').iloc[:, 2:].to_numpy()


def _load_mnsd(ref_filepref):
    """Loads normalization factors (mean/std) from saved _mnsd.dat file"""
    Xmnsd = np.loadtxt(ref_filepref + '_mnsd.dat')
    X_mean = Xmnsd[:, 0].reshape((-1, 1))
    X_std = Xmnsd[:, 1].reshape((-1, 1))
    return X_mean, X_std


def pca(ref_filepref, stu_filepref=None, stu_filt_iid=None, out_filepref=None, method='oadp',
        dim_ref=4, dim_stu=None, dim_online=None, dim_rand=None, dim_spikes=None, dim_spikes_max=None,
        ref_format='auto', stu_format='auto',
        stu_dosage: bool = False,
        projection_memory_mb=_DEFAULT_PROJECTION_MEMORY_MB):

    if stu_dosage and stu_filepref is None:
        raise ValueError("stu_dosage requires a study dataset")
    if stu_dosage and method != 'oadp':
        raise ValueError("stu_dosage is only supported with method='oadp'")

    create_logger(out_filepref)
    assert method in ['randoadp', 'oadp', 'ap', 'adp', 'sp']
    if method in ['oadp', 'adp']:
        if dim_stu is None:
            dim_stu = dim_ref * 2
        assert dim_ref <= dim_stu
    if method in ['oadp', 'randoadp']:
        if dim_online is None:
            dim_online = dim_stu * 2
        if dim_rand is None:
            dim_rand = dim_online * 2
        assert dim_stu <= dim_online <= dim_rand
    # if method == 'ap':
    #     if dim_spikes is None and dim_spikes_max is None:
    #         dim_spikes_max = dim_ref * 4
    output_fmt = '%.4f'

    logging.info('FRAPOSA started.')
    logging.info('Reference data: {}'.format(ref_filepref))
    logging.info('Study data: {}'.format(stu_filepref))
    logging.info('Output prefix: {}'.format(out_filepref))
    logging.info('Method: {}'.format(method))
    logging.info('Reference dimension: {}'.format(dim_ref))
    colnames_pcs = ['PC{}'.format(x + 1) for x in range(dim_ref)]
    if method in ['oadp', 'adp']:
        logging.info('Study dimension: {}'.format(dim_stu))
    if method == 'oadp':
        logging.info('Online SVD dimension: {}'.format(dim_online))
    if method == 'ap':
        # if dim_spikes is None:
        #     logging.info('Number of distant spikes (max={}) will be estimated by HDPCA.'.format(dim_spikes_max))
        # else:
        #     logging.info('Number of distant spikes: {}'.format(dim_spikes))
        logging.error('Support for the bias-adjusted projection (method=ap) has been removed '
                      'from this version of FRAPOSA! Please use the default online augmentation, decomposition and '
                      'Procrustes (oadp) method.')
        sys.exit(1)

    logging.info(datetime.now())
    if method in ['oadp', 'randoadp']:
        try:
            logging.info('Attemping to load saved reference PCA result...')
            X_mean, X_std = _load_mnsd(ref_filepref)
            s = np.loadtxt(ref_filepref+'_s.dat')
            U = np.loadtxt(ref_filepref+'_U.dat')[:, :dim_online]
            V = np.loadtxt(ref_filepref+'_V.dat')[:, :dim_online]
            pcs_ref = _load_pcs_ref(ref_filepref)[:, :dim_ref]
            logging.info('Warning: If you have changed the parameter settings, please delete '
                         + ref_filepref + '_*.dat and ' + ref_filepref + '.pcs then rerun FRAPOSA.')
            logging.info('Reference PCA result successfully loaded.')
        except OSError:
            logging.info('REFERENCE PCA result is either nonexistent or incomplete.')
            logging.info('Calculating REFERENCE PCA....')
            X, X_bim, X_fam = read_genotypes(
                ref_filepref, file_format=ref_format, dtype=np.float32
            )
            X_mean, X_std = standardize(X)
            if method == 'oadp':
                s, V = eig_ref(X)[:2]
            elif method == 'randoadp':
                s, V = randomized_svd(X, dim_rand)[:2]
            V = V[:, :dim_online]
            pcs_ref = V[:, :dim_ref] * s[:dim_ref]
            U = X @ (V / s[:dim_online])
            np.savetxt(ref_filepref+'_mnsd.dat', np.hstack((X_mean, X_std)), fmt=output_fmt)
            np.savetxt(ref_filepref+'_s.dat', s, fmt=output_fmt)
            np.savetxt(ref_filepref+'_V.dat', V, fmt=output_fmt)
            np.savetxt(ref_filepref+'_U.dat', U, fmt=output_fmt)
            _write_pcs(pcs_ref, X_fam, colnames_pcs, ref_filepref, output_fmt)
            save_vars_bim(X_bim, ref_filepref+'_vars.dat')
        pca_stu_kwargs = {'U':U, 's':s, 'V':V, 'pcs_ref':pcs_ref, 'dim_ref':dim_ref, 'dim_stu':dim_stu, 'dim_online':dim_online}

    # Commented to remove requirement for R
    # if method == 'ap':
    #     try:
    #         logging.info('Attemping to load saved reference PCA result...')
    #         Xmnsd = np.loadtxt(ref_filepref+'_mnsd.dat')
    #         X_mean = Xmnsd[:,0].reshape((-1,1))
    #         X_std = Xmnsd[:,1].reshape((-1,1))
    #         Ushrink = np.loadtxt(ref_filepref+'_Ushrink.dat')[:, :dim_ref]
    #         logging.info('Warning: If you have changed the parameter settings, please delete ' + ref_filepref + '_*.dat and rerun FRAPOSA.')
    #         logging.info('Reference PCA result loaded.')
    #     except OSError:
    #         logging.info('Reference PCA result is either nonexistent or incomplete.')
    #         logging.info('Calculating reference PCA....')
    #         X, X_bim, X_fam = read_bed(ref_filepref, dtype=np.float32)
    #         X_mean, X_std = standardize(X)
    #         s, V = eig_ref(X)[:2]
    #         V = V[:, :dim_ref]
    #         pcs_ref = V[:, :dim_ref] * s[:dim_ref]
    #         Ushrink = X @ (V / s[:dim_ref])
    #         p_ref, n_ref = X.shape
    #         shrinkage = hdpca_shrinkage(s, p_ref, n_ref, dim_spikes=dim_spikes, dim_spikes_max=dim_spikes_max)
    #         n_pc_adjusted = min(dim_ref, len(shrinkage))
    #         logging.info('The top {} out of the {} PCs have been adjusted for shrinkage.'.format(n_pc_adjusted, dim_ref))
    #         logging.info('Shrinkage factors:')
    #         logging.info(shrinkage[:n_pc_adjusted])
    #         for i in range(n_pc_adjusted):
    #             Ushrink[:, i] /= shrinkage[i]
    #         np.savetxt(ref_filepref+'_mnsd.dat', np.hstack((X_mean, X_std)), fmt=output_fmt)
    #         np.savetxt(ref_filepref+'_Vs.dat', pcs_ref, fmt=output_fmt)
    #         np.savetxt(ref_filepref+'_Ushrink.dat', Ushrink, fmt=output_fmt)
    #         logging.info('Reference PC scores saved to ' + ref_filepref + '.pcs')
    #         save_vars_bim(X_bim, ref_filepref + '_vars.dat')
    #     pca_stu_kwargs = {'U':Ushrink, 'dim_ref':dim_ref}

    if method == 'sp':
        saved_filesuffs = ['_mnsd.dat', '_U.dat']
        saved_allexist = all([os.path.isfile(ref_filepref+suff) for suff in saved_filesuffs])
        try:
            logging.info('Attemping to load saved reference PCA result...')
            X_mean, X_std = _load_mnsd(ref_filepref)
            U = np.loadtxt(ref_filepref+'_U.dat')[:, :dim_ref]
            logging.info('Warning: If you have changed the parameter settings, please delete '
                         + ref_filepref + '_*.dat and ' + ref_filepref + '.pcs then rerun FRAPOSA.')
            logging.info('Reference PCA result loaded.')
        except OSError:
            logging.info('REFERENCE PCA result is either nonexistent or incomplete.')
            logging.info('Calculating REFERENCE PCA....')
            X, X_bim, X_fam = read_genotypes(
                ref_filepref, file_format=ref_format, dtype=np.float32
            )
            X_mean, X_std = standardize(X)
            s, V = eig_ref(X)[:2]
            V = V[:, :dim_ref]
            pcs_ref = V[:, :dim_ref] * s[:dim_ref]
            U = X @ (V / s[:dim_ref])
            np.savetxt(ref_filepref+'_mnsd.dat', np.hstack((X_mean, X_std)), fmt=output_fmt)
            _write_pcs(pcs_ref, X_fam, colnames_pcs, ref_filepref, output_fmt)
            np.savetxt(ref_filepref+'_U.dat', U, fmt=output_fmt)
            save_vars_bim(X_bim, ref_filepref + '_vars.dat')
        pca_stu_kwargs = {'U':U, 'dim_ref':dim_ref}

    if method == 'adp':
        saved_filesuffs = ['_mnsd.dat', '_XTX.dat', '_Vs.dat']
        saved_allexist = all([os.path.isfile(ref_filepref+suff) for suff in saved_filesuffs])
        X, X_bim, X_fam = read_genotypes(
            ref_filepref, file_format=ref_format, dtype=np.float32
        )
        try:
            logging.info('Attemping to load saved reference PCA result...')
            X_mean, X_std = _load_mnsd(ref_filepref)
            XTX = np.loadtxt(ref_filepref+'_XTX.dat')[:, :dim_ref]
            standardize(X, X_mean, X_std)
            pcs_ref = _load_pcs_ref(ref_filepref)[:, :dim_ref]
            logging.info('Warning: If you have changed the parameter settings, please delete '
                         + ref_filepref + '_*.dat and ' + ref_filepref + '.pcs then rerun FRAPOSA.')
            logging.info('Reference PCA result loaded.')
        except OSError:
            logging.info('REFERENCE PCA result is either nonexistent or incomplete.')
            logging.info('Calculating REFERENCE PCA....')
            X_mean, X_std = standardize(X)
            s, V, XTX = eig_ref(X)
            V = V[:, :dim_ref]
            pcs_ref = V[:, :dim_ref] * s[:dim_ref]
            np.savetxt(ref_filepref+'_mnsd.dat', np.hstack((X_mean, X_std)), fmt=output_fmt)
            _write_pcs(pcs_ref, X_fam, colnames_pcs, ref_filepref, output_fmt)
            save_vars_bim(X_bim, ref_filepref + '_vars.dat')
        pca_stu_kwargs = {'pcs_ref':pcs_ref, 'XTX':XTX, 'X':X, 'dim_ref':dim_ref, 'dim_stu':dim_stu}

    if stu_filepref is not None:
        logging.info(datetime.now())
        logging.info('Loading study data...')
        if stu_dosage:
            logging.info(
                'Study genotype values: PGEN dosages with hard-call fallback'
            )
        else:
            logging.info('Study genotype values: hard calls')
        W, W_bim, W_fam = read_genotypes(
            stu_filepref,
            file_format=stu_format,
            dtype=np.float32 if stu_dosage else np.int8,
            filt_iid=stu_filt_iid,
            dosage=stu_dosage,
        )

        # check to see that the variants are compatible between reference and study
        try:
            variants: Variants = compare_variants(ref_variants=X_bim, study_variants=W_bim)
        except NameError:
            with open(ref_filepref + '_vars.dat', 'r') as infile:
                ref_vars = infile.read().strip().split('\n')
            stu_vars = bim_varlist(W_bim)
            variants: Variants = compare_variants(ref_variants=ref_vars, study_variants=stu_vars)

        if variants.match_type != MatchType.ORDERED:
            logging.info(
                "Aligning study genotypes to reference variant order"
            )
            W = align_study_genotypes(W, variants)

        logging.info(datetime.now())
        logging.info('Predicting study PC scores (method: ' + method + ')...')
        t0 = time.time()
        pcs_stu = pca_stu(
            W,
            X_mean,
            X_std,
            method,
            projection_memory_mb=projection_memory_mb,
            **pca_stu_kwargs,
        )
        elapse_stu = time.time() - t0

        # Write output
        _write_pcs(pcs_stu, W_fam, colnames_pcs, out_filepref, output_fmt, stage='STUDY')

        # Finish & Log
        logging.info('Study time: {} sec'.format(elapse_stu, 1))
        logging.info(datetime.now())
        logging.info('FRAPOSA finished.')


def pred_popu_stu(ref_filepref, stu_filepref, n_neighbors=20, weights='uniform'):
    from sklearn.neighbors import KNeighborsClassifier

    # ToDo - test implementation
    # load reference and study pc scores and population
    ref_df = pd.read_table(ref_filepref+'.pcs', header=None)
    stu_df = pd.read_table(stu_filepref+'.pcs', header=None)
    popu_df = pd.read_table(ref_filepref+'.popu', header=None)
    pcs_ref = ref_df.iloc[:,2:].to_numpy()
    pcs_stu = stu_df.iloc[:,2:].to_numpy()
    popu_ref = popu_df.iloc[:,2:].to_numpy()
    n_stu, p = pcs_stu.shape

    knn = KNeighborsClassifier(n_neighbors=n_neighbors, weights=weights)
    knn.fit(pcs_ref, popu_ref)
    popu_stu_proba_list = knn.predict_proba(pcs_stu)
    prediction_indexes = np.argmax(popu_stu_proba_list, axis=1)
    popu_stu_pred = knn.classes_[prediction_indexes]
    popu_stu_proba = popu_stu_proba_list[
        np.arange(n_stu), prediction_indexes
    ].tolist()
    popu_stu_dist = knn.kneighbors(pcs_stu)[0][:,-1]
    popu_stu_dist = np.round(popu_stu_dist, 3)
    popu_list = knn.classes_
    popuproba_df = pd.DataFrame({'popu':popu_stu_pred, 'proba':popu_stu_proba, 'dist':popu_stu_dist})
    popuproba_df = popuproba_df[['popu', 'proba', 'dist']]
    probalist_df = pd.DataFrame(popu_stu_proba_list)
    populist_df = pd.DataFrame(np.tile(popu_list, (n_stu, 1)))
    popu_stu_pred_df = pd.concat([stu_df.iloc[:,0:2], popuproba_df, probalist_df, populist_df], axis=1)
    popu_stu_pred_df.to_csv(stu_filepref+'.popu', sep='\t', header=False, index=False)
    print('Predicted study populations saved to ' + stu_filepref + '.popu')
    return popu_stu_pred, popu_stu_proba, popu_stu_dist


def plot_pcs(ref_filepref, stu_filepref):
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    # ToDo - test implementation
    pcs_ref = np.loadtxt(ref_filepref+'.pcs', dtype=str)[:,2:].astype(float)
    pcs_stu = np.loadtxt(stu_filepref+'.pcs', dtype=str)[:,2:].astype(float)
    try:
        popu_ref = np.loadtxt(ref_filepref+'.popu', dtype=str)[:,2].tolist()
    except OSError:
        popu_ref = None
    try:
        popu_stu = np.loadtxt(stu_filepref+'.popu', dtype=str)[:,2].tolist()
    except OSError:
        popu_stu = None

    n_ref = pcs_ref.shape[0]
    n_stu = pcs_stu.shape[0]
    cmap = plt.get_cmap('tab10')
    legend_elements = []
    if popu_ref is None:
        color_ref = [cmap(0)] * n_ref
        color_stu = [cmap(1)] * n_stu
        legend_elements += [mpatches.Patch(facecolor=cmap(0), label='ref')]
        legend_elements += [mpatches.Patch(facecolor=cmap(1), label='stu')]
    else:
        popu_list = np.sort(np.unique(popu_ref))
        n_popu = len(popu_list)
        popu_dict = dict(zip(popu_list, range(n_popu)))
        color_ref = [cmap(popu_dict[e]) for e in popu_ref]
        if popu_stu is None:
            color_stu = ['xkcd:grey'] * n_stu
        else:
            color_stu = [cmap(popu_dict[e]) for e in popu_stu]
        legend_elements += [mpatches.Patch(facecolor=cmap(popu_dict[e]), label=e) for e in popu_list]
        legend_elements += [Line2D([0], [0], marker='o', color='white', label='ref', markerfacecolor='white', markeredgecolor='black')]
        legend_elements += [Line2D([0], [0], marker='s', color='white', label='stu', markerfacecolor='white', markeredgecolor='black')]
    plt.figure(figsize=(12, 6))
    for j in range(2):
        plt.subplot(1, 2, j+1)
        plt.scatter(pcs_ref[:, j*2], pcs_ref[:, j*2+1], marker='o', c=color_ref, alpha=0.1)
        plt.scatter(pcs_stu[:, j*2], pcs_stu[:, j*2+1], marker='s', c=color_stu, alpha=0.5, edgecolor='black', linewidths=2)
        plt.xlabel('PC' + str(j*2+1))
        plt.ylabel('PC' + str(j*2+2))
        plt.legend(handles=legend_elements)
    plt.savefig(stu_filepref+'.png', dpi=300)
    plt.close()
    print('PC plots saved to ' + stu_filepref+'.png')


# Code for bias-adjustment (method='AP')
# import rpy2.robjects as robjects
# from rpy2.robjects.packages import importr
# from rpy2.robjects import numpy2ri
# r = robjects.r
# robjects.numpy2ri.activate()
# importr('hdpca')
# hdpc_est = r['hdpc_est']

# def hdpca_shrinkage(s, p_ref, n_ref, dim_spikes=None, dim_spikes_max=16):
#     if dim_spikes is None:
#         hdpc_est_result  = hdpc_est(s**2, p_ref, n_ref, n_spikes_max=dim_spikes_max)
#     else:
#         hdpc_est_result  = hdpc_est(s**2, p_ref, n_ref, n_spikes=dim_spikes)
#     shrinkage = np.array(hdpc_est_result[-1])
#     return shrinkage
