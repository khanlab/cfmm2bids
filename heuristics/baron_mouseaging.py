import fnmatch

from custom.exvivo_extras import custom_callable  # noqa


def create_key(template, outtype=("nii.gz",), annotation_classes=None):
    if template is None or not template:
        raise ValueError("Template must be a valid format string")
    return template, outtype, annotation_classes


def infotodict(seqinfo):
    """
    Heuristic evaluator for ex vivo acquisitions at 15T (Bruker ParaVision 360).

    Notes on Bruker DICOM structure
    --------------------------------
    - MEGRE QSM (Gre3D_QSM_9Echo_ISO100_1A):
        dim3=720  → magnitude (9 echoes × 80 slices): first=raw, second=denoised
        dim3=2880 → real + imag concatenated (720 × 4), used for MCPC-3D-S
    - MP2RAGE (MP2RAGE_2Echo_100iso):
        dim3=100, VOLUME       → Bruker UNI reconstruction (single, no denoised copy)
        dim3=200, NON_PARALLEL → INV1 + INV2 concatenated → split with bruker_mp2rage_to_bids.py
    - DWI: single series per acquisition; bval/bvec extracted from tag (0177,1100).
    """

    # ── DWI ──────────────────────────────────────────────────────────────────
    dwi_pgsebruker = create_key(
        "sub-{subject}/{session}/dwi/sub-{subject}_{session}_dwi"
    )
    dwi_multidwienc_real = create_key(
        "sub-{subject}/{session}/dwi/sub-{subject}_{session}_acq-dtiEpiFreeShapes_dir-PA_run-{item:01d}_part-real_dwi"
    )
    dwi_multidwienc_imag = create_key(
        "sub-{subject}/{session}/dwi/sub-{subject}_{session}_acq-dtiEpiFreeShapes_dir-PA_run-{item:01d}_part-imag_dwi"
    )
    dwi_multidwienc_RPE_real = create_key(
        "sub-{subject}/{session}/dwi/sub-{subject}_{session}_acq-dtiEpiFreeShapes_dir-AP_run-{item:01d}_part-real_dwi"
    )
    dwi_multidwienc_RPE_imag = create_key(
        "sub-{subject}/{session}/dwi/sub-{subject}_{session}_acq-dtiEpiFreeShapes_dir-AP_run-{item:01d}_part-imag_dwi"
    )

    # ── MEGRE ─────────────────────────────────────────────────
    megre_FA35_real = create_key(
        "sub-{subject}/{session}/anat/sub-{subject}_{session}_acq-megreFA35_part-real_MEGRE"
    )
    megre_FA35_imag = create_key(
        "sub-{subject}/{session}/anat/sub-{subject}_{session}_acq-megreFA35_part-imag_MEGRE"
    )

    # ── MP2RAGE ──────────────────────────────────────────────────────────────
    mp2rage_uni = create_key(
        "sub-{subject}/{session}/anat/sub-{subject}_{session}_rec-bruker_UNIT1"
    )
    mp2rage_4d = create_key(
        "sub-{subject}/{session}/anat/sub-{subject}_{session}_MP2RAGE"
    )

    # ── Structural ───────────────────────────────────────────────────────────
    mtw = create_key("sub-{subject}/{session}/anat/sub-{subject}_{session}_flip-1_MTw")
    mtw_denoised = create_key(
        "sub-{subject}/{session}/anat/sub-{subject}_{session}_rec-denoised_flip-1_MTw"
    )
    t1w_flash = create_key(
        "sub-{subject}/{session}/anat/sub-{subject}_{session}_acq-flash_T1w"
    )
    t1w_flash_denoised = create_key(
        "sub-{subject}/{session}/anat/sub-{subject}_{session}_acq-flash_rec-denoised_T1w"
    )
    t1w_refmt = create_key(
        "sub-{subject}/{session}/anat/sub-{subject}_{session}_flip-2_mt-off_MTS"
    )
    t1w_refmt_denoised = create_key(
        "sub-{subject}/{session}/anat/sub-{subject}_{session}_rec-denoised_flip-2_mt-off_MTS"
    )
    t2w = create_key(
        "sub-{subject}/{session}/anat/sub-{subject}_{session}_acq-rare_T2w"
    )
    t2w_denoised = create_key(
        "sub-{subject}/{session}/anat/sub-{subject}_{session}_acq-rare_rec-denoised_T2w"
    )

    info = {
        dwi_pgsebruker: [],
        dwi_multidwienc_real: [],
        dwi_multidwienc_imag: [],
        dwi_multidwienc_RPE_real: [],
        dwi_multidwienc_RPE_imag: [],
        megre_FA35_real: [],
        megre_FA35_imag: [],
        mp2rage_uni: [],
        mp2rage_4d: [],
        mtw: [],
        mtw_denoised: [],
        t1w_flash: [],
        t1w_flash_denoised: [],
        t1w_refmt: [],
        t1w_refmt_denoised: [],
        t2w: [],
        t2w_denoised: [],
    }

    # Track already-mapped descriptions to distinguish raw vs denoised.
    # seqinfo is ordered by series_id (ascending), so first hit = raw,
    # second hit = Bruker-denoised reconstruction.
    seen = set()

    for s in seqinfo:
        desc = s.series_description or ""

        # ── DWI ──────────────────────────────────────────────────────────────
        if fnmatch.fnmatch(desc, "Diff3D_10b0_30B2k_45B4k_60B6k_125iso*"):
            info[dwi_pgsebruker].append(s.series_id)

        elif "Diff3D_4Shapes_150iso" in s.series_description:
            # look for real or imaginary in image_type for complex data
            # test b0 or RPE has dim3 = 660. actual = 47520. give some buffer incase of test with a few
            # note: using REAL or IMAGINARY is only needed if clean_dicom: true.
            #   If false, there is only one file and dcm2niix splits that into real/imag.
            #   Recommended to use clean_dicom: true whenever complex bruker data is desired
            if s.dim3 > 2000:
                if "REAL" in str(s.image_type):
                    info[dwi_multidwienc_real].append(s.series_id)
                elif "IMAGINARY" in str(s.image_type):
                    info[dwi_multidwienc_imag].append(s.series_id)
            elif "RPE" in s.series_description:
                if "REAL" in str(s.image_type):
                    info[dwi_multidwienc_RPE_real].append(s.series_id)
                elif "IMAGINARY" in str(s.image_type):
                    info[dwi_multidwienc_RPE_imag].append(s.series_id)

        # ── MEGRE ─────────────────────────────────────────────────
        elif "Gre3D_FA35_100iso" in s.series_description:
            # complex data is split into real and imaginary series by the clean stage
            # note: using REAL or IMAGINARY is only needed if clean_dicom: true.
            #   If false, there is only one file and dcm2niix splits that into real/imag.
            #   Recommended to use clean_dicom: true whenever complex bruker data is desired
            if "REAL" in str(s.image_type):
                info[megre_FA35_real].append(s.series_id)
            elif "IMAGINARY" in str(s.image_type):
                info[megre_FA35_imag].append(s.series_id)

        # ── MP2RAGE ──────────────────────────────────────────────────────────────
        # series_description = "MP2RAGE_2Echo_100iso" (protocol_name = "cfmmMPRAGE").
        # UNI : dim3=100 (volume 3D unique). INV1+INV2 : dim3=200 (concatenated → 4D 100x2).
        elif fnmatch.fnmatch(s.series_description or "", "MP2RAGE_2Echo_100iso*"):
            if s.dim3 == 100:
                key = ("mp2rage_uni",)
                if key not in seen:
                    info[mp2rage_uni].append(s.series_id)
                    seen.add(key)
            elif s.dim3 == 200:
                key = ("mp2rage_4d",)
                if key not in seen:
                    info[mp2rage_4d].append(s.series_id)
                    seen.add(key)

        # ── MTw ──────────────────────────────────────────────────────────────
        elif fnmatch.fnmatch(desc, "MT3D_6p5uT_5p5kHz_100iso*"):
            if s.dim3 == 300:
                if ("mtw",) not in seen:
                    info[mtw].append(s.series_id)
                    seen.add(("mtw",))
                elif ("mtw_denoised",) not in seen:
                    info[mtw_denoised].append(s.series_id)
                    seen.add(("mtw_denoised",))

        # ── T1w FLASH ────────────────────────────────────────────────────────
        elif fnmatch.fnmatch(desc, "T1_FLASH3D_50iso*"):
            if ("t1w_flash",) not in seen:
                info[t1w_flash].append(s.series_id)
                seen.add(("t1w_flash",))
            elif ("t1w_flash_denoised",) not in seen:
                info[t1w_flash_denoised].append(s.series_id)
                seen.add(("t1w_flash_denoised",))

        # ── T1w RefMT ────────────────────────────────────────────────────────
        elif fnmatch.fnmatch(desc, "RefT13D_100iso*") and float(s.TR) < 1000:
            key = ("t1w_refmt",)
            if key not in seen:
                info[t1w_refmt].append(s.series_id)
                seen.add(key)
            elif ("t1w_refmt_denoised",) not in seen:
                info[t1w_refmt_denoised].append(s.series_id)
                seen.add(("t1w_refmt_denoised",))

        # ── T2w RARE ─────────────────────────────────────────────────────────
        elif fnmatch.fnmatch(desc, "T2w3D_RAREvfl_100iso*"):
            if ("t2w",) not in seen:
                info[t2w].append(s.series_id)
                seen.add(("t2w",))
            elif ("t2w_denoised",) not in seen:
                info[t2w_denoised].append(s.series_id)
                seen.add(("t2w_denoised",))

    return info
