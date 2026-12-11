import logging

import matplotlib
import numpy as np
from scipy import fft
from scipy.linalg import cholesky, solve_triangular
from scipy.ndimage import convolve
from scipy.signal import windows

matplotlib.use("Agg")  # no display needed (e.g. cluster nodes)
import matplotlib.pyplot as plt  # noqa: E402

logger = logging.getLogger(__name__)

# Resolution of the saved QA figures (they are embedded in html QC reports)
QA_DPI = 100


def find_noise_mask(im):
    # Find threshold for masking noise.
    # Primary assumption: the bin with the most counts represents the peak of the noise histogram. This assumption is usually pretty safe for mri.
    # Complex sum over all dimensions beyond 3 to improve SNR and thus make separation of noise and signal easier
    if im.ndim > 3:
        axes_to_sum = tuple(range(3, im.ndim))
        im_a = np.sum(im, axis=axes_to_sum)
    else:
        im_a = im

    # Take magnitude, converting histogram of noise to gamma distribution
    im_a = np.abs(im_a)

    # Compute histogram
    num_bins = int(min(10000, max(1, im_a.size // 200)))
    counts, edges = np.histogram(im_a, bins=num_bins)
    i_max = int(np.argmax(counts))
    n_max = counts[i_max]

    # Check for too few or too many bins
    ntry = 0
    while i_max < 9:
        if n_max < 50 or ntry > 10:
            raise RuntimeError(
                f"Cannot find noise threshold (i_max={i_max}, n_max={n_max})."
            )
        num_bins = num_bins * 2
        counts, edges = np.histogram(im_a, bins=num_bins)
        i_max = int(np.argmax(counts))
        n_max = counts[i_max]
        ntry = ntry + 1

    thresh = edges[i_max] + edges[i_max + 1]

    # Enforce that local magnitude is less than threshold (3x3 for 2D, 3x3x3 for >=3D)
    n_spatial = min(3, im_a.ndim)
    kern_shape = (3,) * n_spatial + (1,) * (im_a.ndim - n_spatial)
    kern = np.ones(kern_shape, dtype=im_a.dtype) / (3**n_spatial)
    mask = convolve(im_a, kern, mode="constant", cval=0.0) < thresh

    return mask, thresh


def est_quad_coil_params(im, mask, qa_fig_name=""):
    """
    Estimates quadrature phase offset p_off from a two-channel complex image volume,
    (e.g. from a birdcage coil that has the two channels uncombined)
    and casts as two receiver sensitivities with a single complex value for each channel.
    Receivers wouuld then be combined in a way that is analogous to SENSE1
    """
    # First dim of im should be receivers, followed by normal spatial dims then any extra dims after that
    if im.shape[0] != 2:
        raise ValueError(
            f"Expected first dimension of size 2 (channels), got {im.shape}"
        )

    # Find voxel-wise phase difference between channels.
    # For dims>3, complex averaging is done before angle operation (basically a signal weighted average of phase)
    p_off_all = im[0, ...] * np.conj(im[1, ...])
    if p_off_all.ndim > 3:
        axes_to_sum = tuple(range(3, p_off_all.ndim))
        p_off_all = np.sum(p_off_all, axis=axes_to_sum)
    p_off_all = np.angle(p_off_all)
    p_valid = p_off_all[mask]

    # Find the max bin of a histogram to get close to mean phase difference
    num_bins_p = int(np.round(np.sqrt(p_valid.size)))
    counts_p, edges_p = np.histogram(p_valid, bins=num_bins_p)
    maxI = int(np.argmax(counts_p))
    bin_width = edges_p[1] - edges_p[0]

    # Center the histogram to put phase wraps as far as possible from the peak
    shft = (maxI + 1) - int(np.round(num_bins_p / 2.0))
    bin_centers = 0.5 * (edges_p[:-1] + edges_p[1:])
    bin_vals = np.roll(bin_centers, shft)

    N = np.sum(counts_p)
    m = np.sum(bin_vals * counts_p) / N  # mean
    v = np.sum(((bin_vals - m) ** 2) * counts_p) / N  # variance
    s = np.sqrt(v)  # standard deviation

    p_off = float(m + shft * bin_width)
    Crcvr = np.array([1, np.exp(-1j * p_off)], dtype=im.dtype)

    if s > 1:
        logger.warning(
            "Large variance in phase estimate across voxels. Double check that "
            "there is no spatial variation of phase, which can occur if using a "
            "two-channel coil that is not a birdcage quad coil."
        )

    # Plotting for QA
    mid_z = im.shape[3] // 2  # note that first dim is receivers
    slc_idx_im = (0, slice(None), slice(None), mid_z) + (0,) * (im.ndim - 4)
    slc_idx_p = (slice(None), slice(None), mid_z)

    fig = None
    if qa_fig_name:
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
        axes[0].imshow(np.abs(im[slc_idx_im]), cmap="gray", aspect="auto")
        axes[0].set_title("image")

        axes[1].imshow(mask[slc_idx_p], cmap="gray", aspect="auto")
        axes[1].set_title("mask used")

        im_plot = axes[2].imshow(p_off_all[slc_idx_p], aspect="auto")
        plt.colorbar(im_plot, ax=axes[2])
        axes[2].set_title("channel phase diff (masked).\nShould not spatially vary")
        plt.tight_layout()
        plt.savefig(qa_fig_name, dpi=QA_DPI, bbox_inches="tight")

    return Crcvr, fig


def est_receiver_sens(im, mask, fft_dim, qa_fig_name="", beta_val=30):
    # Finds receiver sensitivities
    # First dim of im should be receivers, followed by normal spatial dims then any extra dims after that
    # Complex sum over all dimensions beyond 3 to improve SNR and thus make separation of noise and signal easier
    if im.ndim > 4:
        axes_to_sum = tuple(range(4, im.ndim))
        im_a = np.sum(im, axis=axes_to_sum)
    else:
        im_a = im

    # Bruker often has offcenter data in k-space, so we center it before doing low pass filtering
    for nd in range(fft_dim):
        im_a = fft.fft(im_a, axis=nd + 1)  # nd+1 because 1st dim is receivers
        ax_keep = nd + 1
        im_test = np.sum(
            np.abs(im_a), axis=tuple(i for i in range(im_a.ndim) if i != ax_keep)
        )
        shft = -np.argmax(im_test)
        if shft != 0:
            im_a = np.roll(im_a, shift=shft, axis=nd + 1)

    # Create low pass filter using Kaiser window
    win = np.multiply.outer(
        np.outer(
            windows.kaiser(im_a.shape[1], beta_val),
            windows.kaiser(im_a.shape[2], beta_val),
        ),
        windows.kaiser(im_a.shape[3], beta_val),
    )
    win = fft.ifftshift(win)
    win = win.astype(im_a.dtype)

    # Apply low pass filter, then return to image domain
    im_a = im_a * win
    im_a = fft.ifftn(im_a, axes=(1, 2, 3))

    # Find receivers
    rsos = np.sqrt(np.sum(np.abs(im_a) ** 2, 0))
    Crcvr = im_a / rsos

    # Plotting for QA
    mid_z = im_a.shape[3] // 2
    fig = None
    if qa_fig_name:
        fig, axes = plt.subplots(2, im_a.shape[0], figsize=(8, 8))
        for nr in range(im_a.shape[0]):
            axes[0, nr].imshow(
                np.abs(im_a[nr, :, :, mid_z]), cmap="gray", aspect="auto"
            )
            axes[0, nr].set_title(f"lpf image, r{nr}")

            axes[1, nr].imshow(
                np.abs(Crcvr[nr, :, :, mid_z]), cmap="gray", aspect="auto"
            )
            axes[1, nr].set_title(f"Receiver Sensitivity, r{nr}")
        plt.tight_layout()
        plt.savefig(qa_fig_name, dpi=QA_DPI, bbox_inches="tight")

    return Crcvr, fig


def combine_coils(im, combinetype, acq_dim, qa_fig_name="", beta_val=30):
    # Combines coils.
    # Assumes quad coil if combinetype==1. Otherwise, SENSE1 is used.
    #   If combinetype > 2, no prewhitening is performed

    if combinetype < 1 or combinetype > 3:
        raise ValueError(f"Unexpected combinetype received, got {combinetype}")

    # Find noise mask
    mask, thresh = find_noise_mask(im)

    # Move channel axis to front: (2, x, y, ...)
    im = np.moveaxis(im, -1, 0)
    in_dtype = im.dtype

    # --- 1. Find noise covariance between channels and pre-whiten ---
    if combinetype < 3:
        # Extract noise
        # For very large data sets, using ALL noise is very computationally intensive for little gain.
        logger.info("  prewhitening...")
        # Only use last repetition
        nse = im[:, :, :, :, :, -1] if im.ndim > 5 else im
        max_N_dim4 = 500
        if nse.ndim > 4 and nse.shape[4] > max_N_dim4:
            # Only trim dwi if data set is huge, since different dwi may have different characteristics, and thus we ideally want all
            nskip = np.ceil(im.shape[4] / max_N_dim4).astype(int)
            nse = nse[:, :, :, :, ::nskip]
        nse = nse[:, mask]
        nse = nse.reshape(nse.shape[0], -1)

        psi = (nse @ nse.conj().T) / (nse.shape[1] - 1)
        L = cholesky(psi, lower=True)
        # Keep magnitudes relative to first channel. Othersize, normalizes such that noise std = 1.
        # Removed because it may actually good to have all images that go through this come out normalized to noise std.
        # L = L / np.real(L[0, 0])
        del nse

        # Apply pre-whitening: L \ im(:,:)
        # Perform separately over all repetitions, because data sets can get huge, making this expensive in terms of memory
        if im.ndim > 5 and im.shape[5] > 1:
            for nr in range(im.shape[5]):
                shp_in = im[:, :, :, :, :, nr].shape
                tmp = im[:, :, :, :, :, nr].reshape(im.shape[0], -1)
                im[:, :, :, :, :, nr] = solve_triangular(L, tmp, lower=True).reshape(
                    shp_in
                )
        else:
            im_shape = im.shape
            im = solve_triangular(L, im.reshape(im.shape[0], -1), lower=True)
            # solve_triangular returns double precision; keep the input precision
            im = np.reshape(im, im_shape).astype(in_dtype, copy=False)

    # Find receiver sensitivities
    logger.info("  finding sensitivity maps...")
    if combinetype == 1:
        Crcvr, fig = est_quad_coil_params(im, ~mask, qa_fig_name)
    else:
        Crcvr, fig = est_receiver_sens(im, ~mask, acq_dim, qa_fig_name, beta_val)
    if fig is not None:
        plt.close(fig)  # already saved; free its memory

    # Apply sensitivites to combine receivers
    logger.info("  combining receivers...")
    if im.ndim > 5 and im.shape[5] > 1:
        # Here we do this in a slightly more memory efficient way.
        if Crcvr.ndim < im.ndim - 1:
            Crcvr = np.expand_dims(Crcvr, tuple(range(Crcvr.ndim, im.ndim - 1)))
        for nrep in range(im.shape[5]):
            im[0, :, :, :, :, nrep] = np.sum(
                np.conj(Crcvr) * im[:, :, :, :, :, nrep], axis=0
            )
        im = im[0, :, :, :, :, :]
    else:
        if Crcvr.ndim < im.ndim:
            Crcvr = np.expand_dims(Crcvr, tuple(range(Crcvr.ndim, im.ndim)))
        im = np.sum(np.conj(Crcvr) * im, axis=0)

    return im
