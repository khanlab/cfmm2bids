def create_key(template, outtype=("nii.gz",), annotation_classes=None):
    if template is None or not template:
        raise ValueError("Template must be a valid format string")
    return template, outtype, annotation_classes


def infotodict(seqinfo):
    """
    Heuristic evaluator for the mouse aging acquisitions at 15T (Bruker ParaVision 360).

    All contain _run-{item:01d} in case a scan had to be repeated for any particular reason

    Notes on Bruker DICOM structure
    --------------------------------
    - Series numbers are scan * 10000 + reconstruction (e.g. 200003 = scan 20, reco 3).
    - Complex reconstructions are split into REAL and IMAGINARY series by the
      prepdicom stage (prep_dicom: true); magnitude series are not converted
      except for the T1w FLASH and B1 map.
    - MT (MT3D_6p5uT_5p5kHz_100iso): 4D [MT off, MT on] -> split by the split_mt fix.
    - DWI: bval/bvec extracted from tag (0177,1100).
    """

    # ── DWI ──────────────────────────────────────────────────────────────────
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

    # ── fMRI ──────────────────────────────────────────────────────────────────
    fmri_real = create_key(
        "sub-{subject}/{session}/func/sub-{subject}_{session}_task-rest_acq-epi_dir-PA_run-{item:01d}_part-real_bold"
    )
    fmri_imag = create_key(
        "sub-{subject}/{session}/func/sub-{subject}_{session}_task-rest_acq-epi_dir-PA_run-{item:01d}_part-imag_bold"
    )
    fmri_RPE_real = create_key(
        "sub-{subject}/{session}/func/sub-{subject}_{session}_task-rest_acq-epi_dir-AP_run-{item:01d}_part-real_bold"
    )
    fmri_RPE_imag = create_key(
        "sub-{subject}/{session}/func/sub-{subject}_{session}_task-rest_acq-epi_dir-AP_run-{item:01d}_part-imag_bold"
    )

    # ── MEGRE ─────────────────────────────────────────────────
    megre_FA10_real = create_key(
        "sub-{subject}/{session}/anat/sub-{subject}_{session}_acq-megre_run-{item:01d}_flip-1_part-real_MEGRE"
    )
    megre_FA10_imag = create_key(
        "sub-{subject}/{session}/anat/sub-{subject}_{session}_acq-megre_run-{item:01d}_flip-1_part-imag_MEGRE"
    )
    megre_FA35_real = create_key(
        "sub-{subject}/{session}/anat/sub-{subject}_{session}_acq-megre_run-{item:01d}_flip-2_part-real_MEGRE"
    )
    megre_FA35_imag = create_key(
        "sub-{subject}/{session}/anat/sub-{subject}_{session}_acq-megre_run-{item:01d}_flip-2_part-imag_MEGRE"
    )
    megre_FA70_real = create_key(
        "sub-{subject}/{session}/anat/sub-{subject}_{session}_acq-megre_run-{item:01d}_flip-3_part-real_MEGRE"
    )
    megre_FA70_imag = create_key(
        "sub-{subject}/{session}/anat/sub-{subject}_{session}_acq-megre_run-{item:01d}_flip-3_part-imag_MEGRE"
    )

    # ── Magnetization Transfer ───────────────────────────────────────────────────────
    # Bruker puts MToff and MTon into a single 4D dataset, which is not bids compliant.
    # We use the non-bids compliant "MTw" suffix so that we can catch that during the fix stage of cfmm2bids
    mtw_real = create_key(
        "sub-{subject}/{session}/anat/sub-{subject}_{session}_acq-flash_run-{item:01d}_flip-1_part-real_MTw"
    )
    mtw_imag = create_key(
        "sub-{subject}/{session}/anat/sub-{subject}_{session}_acq-flash_run-{item:01d}_flip-1_part-imag_MTw"
    )
    mtw_t1_real = create_key(
        "sub-{subject}/{session}/anat/sub-{subject}_{session}_acq-flash_run-{item:01d}_flip-2_mt-off_part-real_MTS"
    )
    mtw_t1_imag = create_key(
        "sub-{subject}/{session}/anat/sub-{subject}_{session}_acq-flash_run-{item:01d}_flip-2_mt-off_part-imag_MTS"
    )

    # ── Structural ───────────────────────────────────────────────────────────
    t1w_flash = create_key(
        "sub-{subject}/{session}/anat/sub-{subject}_{session}_acq-flash_run-{item:01d}_T1w"
    )
    t1w_flash_denoised = create_key(
        "sub-{subject}/{session}/anat/sub-{subject}_{session}_acq-flash_rec-denoised_run-{item:01d}_T1w"
    )
    t2w = create_key(
        "sub-{subject}/{session}/anat/sub-{subject}_{session}_acq-rare_run-{item:01d}_T2w"
    )
    t2w_denoised = create_key(
        "sub-{subject}/{session}/anat/sub-{subject}_{session}_acq-rare_rec-denoised_run-{item:01d}_T2w"
    )

    # ── B1 mapping with DREAM ───────────────────────────────────────────────────────────
    dream_b1map = create_key(
        "sub-{subject}/{session}/fmap/sub-{subject}_{session}_acq-dream_run-{item:01d}_TB1map"
    )
    dream_b1map_raw = create_key(
        "sub-{subject}/{session}/fmap/sub-{subject}_{session}_acq-dream_run-{item:01d}_TB1DREAM"
    )
    dream_b1map_fl1 = create_key(
        "sub-{subject}/{session}/fmap/sub-{subject}_{session}_acq-dreamSTFA1_run-{item:01d}_TB1map"
    )
    dream_b1map_fl1_raw = create_key(
        "sub-{subject}/{session}/fmap/sub-{subject}_{session}_acq-dream_run-{item:01d}_flip-1_TB1DREAM"
    )
    dream_b1map_fl2 = create_key(
        "sub-{subject}/{session}/fmap/sub-{subject}_{session}_acq-dreamSTFA2_run-{item:01d}_TB1map"
    )
    dream_b1map_fl2_raw = create_key(
        "sub-{subject}/{session}/fmap/sub-{subject}_{session}_acq-dream_run-{item:01d}_flip-2_TB1DREAM"
    )

    info = {
        dwi_multidwienc_real: [],
        dwi_multidwienc_imag: [],
        dwi_multidwienc_RPE_real: [],
        dwi_multidwienc_RPE_imag: [],
        fmri_real: [],
        fmri_imag: [],
        fmri_RPE_real: [],
        fmri_RPE_imag: [],
        megre_FA10_real: [],
        megre_FA10_imag: [],
        megre_FA35_real: [],
        megre_FA35_imag: [],
        megre_FA70_real: [],
        megre_FA70_imag: [],
        mtw_real: [],
        mtw_imag: [],
        mtw_t1_real: [],
        mtw_t1_imag: [],
        t1w_flash: [],
        t1w_flash_denoised: [],
        t2w: [],
        t2w_denoised: [],
        dream_b1map: [],
        dream_b1map_raw: [],
        dream_b1map_fl1: [],
        dream_b1map_fl1_raw: [],
        dream_b1map_fl2: [],
        dream_b1map_fl2_raw: [],
    }

    for s in seqinfo:
        desc = s.series_description or ""

        # Notes
        # This is build for the CIHR mouse aging scans (both in vivo and ex vivo), where complex data was reconned for nearly all scans.
        # Only one of complex or mag is converted for each scan (usually complex)

        # ── DWI ──────────────────────────────────────────────────────────────
        if "Diff3D_4Shapes_150iso" in desc:
            # look for real or imaginary in image_type for complex data
            # test b0 or RPE has dim3 = 660 or less. full scan hs = 47520. give some buffer incase of test with a few volumes
            # note: using REAL or IMAGINARY is only needed if prep_dicom: true.
            #   If false, there is only one file and dcm2niix splits that into real/imag.
            #   Recommended to use prep_dicom: true whenever complex bruker data is desired
            if s.dim3 > 2000:
                if "REAL" in str(s.image_type):
                    info[dwi_multidwienc_real].append(s.series_id)
                elif "IMAGINARY" in str(s.image_type):
                    info[dwi_multidwienc_imag].append(s.series_id)
            elif "RPE" in desc:
                if "REAL" in str(s.image_type):
                    info[dwi_multidwienc_RPE_real].append(s.series_id)
                elif "IMAGINARY" in str(s.image_type):
                    info[dwi_multidwienc_RPE_imag].append(s.series_id)

        elif "Diff3D_OGSE_uFA_2x2x400" in desc:
            # look for real or imaginary in image_type for complex data
            # test b0 or RPE has dim3 = 240 or less. full scan hs = 26880. give some buffer incase of test with a few volumes
            # note: using REAL or IMAGINARY is only needed if prep_dicom: true.
            #   If false, there is only one file and dcm2niix splits that into real/imag.
            #   Recommended to use prep_dicom: true whenever complex bruker data is desired
            if s.dim3 > 2000:
                if "REAL" in str(s.image_type):
                    info[dwi_multidwienc_real].append(s.series_id)
                elif "IMAGINARY" in str(s.image_type):
                    info[dwi_multidwienc_imag].append(s.series_id)
            elif "RPE" in desc:
                if "REAL" in str(s.image_type):
                    info[dwi_multidwienc_RPE_real].append(s.series_id)
                elif "IMAGINARY" in str(s.image_type):
                    info[dwi_multidwienc_RPE_imag].append(s.series_id)

        elif "T2Star_rsfMRI_3x3x500" in desc:
            # look for real or imaginary in image_type for complex data
            # note: using REAL or IMAGINARY is only needed if prep_dicom: true.
            #   If false, there is only one file and dcm2niix splits that into real/imag.
            #   Recommended to use prep_dicom: true whenever complex bruker data is desired
            if "RPE" in desc:
                if "REAL" in str(s.image_type):
                    info[fmri_RPE_real].append(s.series_id)
                elif "IMAGINARY" in str(s.image_type):
                    info[fmri_RPE_imag].append(s.series_id)
            else:
                if "REAL" in str(s.image_type):
                    info[fmri_real].append(s.series_id)
                elif "IMAGINARY" in str(s.image_type):
                    info[fmri_imag].append(s.series_id)

        # ── MEGRE ─────────────────────────────────────────────────
        # ex vivo
        elif "Gre3D_FA10_100iso" in desc:
            # complex data is split into real and imaginary series by the prepdicom stage
            # note: using REAL or IMAGINARY is only needed if prep_dicom: true.
            #   If false, there is only one file and dcm2niix splits that into real/imag.
            #   Recommended to use prep_dicom: true whenever complex bruker data is desired
            if "REAL" in str(s.image_type):
                info[megre_FA10_real].append(s.series_id)
            elif "IMAGINARY" in str(s.image_type):
                info[megre_FA10_imag].append(s.series_id)

        elif "Gre3D_FA35_100iso" in desc:
            # complex data is split into real and imaginary series by the prepdicom stage
            # note: using REAL or IMAGINARY is only needed if prep_dicom: true.
            #   If false, there is only one file and dcm2niix splits that into real/imag.
            #   Recommended to use prep_dicom: true whenever complex bruker data is desired
            if "REAL" in str(s.image_type):
                info[megre_FA35_real].append(s.series_id)
            elif "IMAGINARY" in str(s.image_type):
                info[megre_FA35_imag].append(s.series_id)

        elif "Gre3D_FA70_100iso" in desc:
            # complex data is split into real and imaginary series by the prepdicom stage
            # note: using REAL or IMAGINARY is only needed if prep_dicom: true.
            #   If false, there is only one file and dcm2niix splits that into real/imag.
            #   Recommended to use prep_dicom: true whenever complex bruker data is desired
            if "REAL" in str(s.image_type):
                info[megre_FA70_real].append(s.series_id)
            elif "IMAGINARY" in str(s.image_type):
                info[megre_FA70_imag].append(s.series_id)

        # in vivo
        elif "Gre3Dinvivo_11Echo_ISO150_FA10" in desc:
            # complex data is split into real and imaginary series by the prepdicom stage
            # note: using REAL or IMAGINARY is only needed if prep_dicom: true.
            #   If false, there is only one file and dcm2niix splits that into real/imag.
            #   Recommended to use prep_dicom: true whenever complex bruker data is desired
            if "REAL" in str(s.image_type):
                info[megre_FA10_real].append(s.series_id)
            elif "IMAGINARY" in str(s.image_type):
                info[megre_FA10_imag].append(s.series_id)

        elif "Gre3Dinvivo_11Echo_ISO150_FA35" in desc:
            # complex data is split into real and imaginary series by the prepdicom stage
            # note: using REAL or IMAGINARY is only needed if prep_dicom: true.
            #   If false, there is only one file and dcm2niix splits that into real/imag.
            #   Recommended to use prep_dicom: true whenever complex bruker data is desired
            if "REAL" in str(s.image_type):
                info[megre_FA35_real].append(s.series_id)
            elif "IMAGINARY" in str(s.image_type):
                info[megre_FA35_imag].append(s.series_id)

        elif "Gre3Dinvivo_11Echo_ISO150_FA70" in desc:
            # complex data is split into real and imaginary series by the prepdicom stage
            # note: using REAL or IMAGINARY is only needed if prep_dicom: true.
            #   If false, there is only one file and dcm2niix splits that into real/imag.
            #   Recommended to use prep_dicom: true whenever complex bruker data is desired
            if "REAL" in str(s.image_type):
                info[megre_FA70_real].append(s.series_id)
            elif "IMAGINARY" in str(s.image_type):
                info[megre_FA70_imag].append(s.series_id)

        # ── MTw ──────────────────────────────────────────────────────────────
        # exvivo
        elif "MT3D_6p5uT_5p5kHz_100iso" in desc:
            # complex data is split into real and imaginary series by the prepdicom stage
            # note: using REAL or IMAGINARY is only needed if prep_dicom: true.
            #   If false, there is only one file and dcm2niix splits that into real/imag.
            #   Recommended to use prep_dicom: true whenever complex bruker data is desired
            if "REAL" in str(s.image_type):
                info[mtw_real].append(s.series_id)
            elif "IMAGINARY" in str(s.image_type):
                info[mtw_imag].append(s.series_id)

        elif "MT3D_RefT1w_100iso" in desc:
            # complex data is split into real and imaginary series by the prepdicom stage
            # note: using REAL or IMAGINARY is only needed if prep_dicom: true.
            #   If false, there is only one file and dcm2niix splits that into real/imag.
            #   Recommended to use prep_dicom: true whenever complex bruker data is desired
            if "REAL" in str(s.image_type):
                info[mtw_t1_real].append(s.series_id)
            elif "IMAGINARY" in str(s.image_type):
                info[mtw_t1_imag].append(s.series_id)

        # invivo
        elif "MT3D_6p5uT_5p5kHz_150iso_noFATSAT" in desc:
            # complex data is split into real and imaginary series by the prepdicom stage
            # note: using REAL or IMAGINARY is only needed if prep_dicom: true.
            #   If false, there is only one file and dcm2niix splits that into real/imag.
            #   Recommended to use prep_dicom: true whenever complex bruker data is desired
            if "REAL" in str(s.image_type):
                info[mtw_real].append(s.series_id)
            elif "IMAGINARY" in str(s.image_type):
                info[mtw_imag].append(s.series_id)

        elif "MT3D_T1ref_150iso_noFATSAT" in desc:
            # complex data is split into real and imaginary series by the prepdicom stage
            # note: using REAL or IMAGINARY is only needed if prep_dicom: true.
            #   If false, there is only one file and dcm2niix splits that into real/imag.
            #   Recommended to use prep_dicom: true whenever complex bruker data is desired
            if "REAL" in str(s.image_type):
                info[mtw_t1_real].append(s.series_id)
            elif "IMAGINARY" in str(s.image_type):
                info[mtw_t1_imag].append(s.series_id)

        # ── T1w FLASH ────────────────────────────────────────────────────────
        elif "T1_FLASH3D_75iso" in desc:
            if "REAL" not in str(s.image_type) and (
                "IMAGINARY" not in str(s.image_type)
            ):  # Only need magnitude for this
                if "0001-" in s.series_id:  # Standard recon. will always appear first
                    info[t1w_flash].append(s.series_id)
                elif "0003-" in s.series_id:  # denoised recon
                    info[t1w_flash_denoised].append(s.series_id)

        # ── T2w RARE ────────────────────────────────────────────────────────
        elif "T2_RAREvfl_ISO100_1A" in desc:
            if "REAL" not in str(s.image_type) and (
                "IMAGINARY" not in str(s.image_type)
            ):  # Only need magnitude for this
                if "0001-" in s.series_id:  # Standard recon. will always appear first
                    info[t2w].append(s.series_id)
                elif "0003-" in s.series_id:  # denoised recon
                    info[t2w_denoised].append(s.series_id)

        # ── B1 mapping ────────────────────────────────────────────────────────
        elif "B1Map" in desc:
            if "_STFA60" in desc:
                if "REAL" not in str(s.image_type) and (
                    "IMAGINARY" not in str(s.image_type)
                ):  # Only need magnitude for this
                    if "0001-" in s.series_id:  # Standard recon, which gives the B1 map
                        info[dream_b1map_fl1].append(s.series_id)
                    elif (
                        "0002-" in s.series_id or "0003-" in s.series_id
                    ):  # image output
                        info[dream_b1map_fl1_raw].append(s.series_id)
            elif "_STFA75" in desc:
                if "REAL" not in str(s.image_type) and (
                    "IMAGINARY" not in str(s.image_type)
                ):  # Only need magnitude for this
                    if "0001-" in s.series_id:  # Standard recon, which gives the B1 map
                        info[dream_b1map_fl2].append(s.series_id)
                    elif (
                        "0002-" in s.series_id or "0003-" in s.series_id
                    ):  # image output
                        info[dream_b1map_fl2_raw].append(s.series_id)
            else:
                if "REAL" not in str(s.image_type) and (
                    "IMAGINARY" not in str(s.image_type)
                ):  # Only need magnitude for this
                    if "0001-" in s.series_id:  # Standard recon, which gives the B1 map
                        info[dream_b1map].append(s.series_id)
                    elif (
                        "0002-" in s.series_id or "0003-" in s.series_id
                    ):  # image output
                        info[dream_b1map_raw].append(s.series_id)

    return info
