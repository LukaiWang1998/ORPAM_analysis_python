# -*- coding: utf-8 -*-
"""
Created on Wed Dec 10 12:09:07 2025

@author: Admin
"""
# import os
# import math

# dataPerAline = 256
# ALinesPerBScan = 1000

# F = r'\\10.229.121.108\DataArchive\ORPAM_Data\EndometrialCancer\20250415_Theker_hyperplasia_39\anterior.bin'
# fileSizeBytes = os.path.getsize(F)
# print('File size (bytes):', fileSizeBytes)

# BLinesPerCScan = math.floor(fileSizeBytes / 8 / ALinesPerBScan / dataPerAline)


import os
import math
import numpy as np
from tqdm import tqdm
from skimage.transform import resize

def align_bscans(raw_data1, Noffset):
    """
    Fast OR-PAM B-scan alignment using integer pixel shifts (no interpolation).

    Parameters:
        raw_data1 : numpy array [depth, A-lines, B-scans]
        Noffset   : horizontal shift amount (in pixels)

    Returns:
        raw_aligned : numpy array of same shape, aligned
    """

    depth, nAlines, num_bscans = raw_data1.shape
    raw_aligned = np.empty_like(raw_data1)

    half_shift = round(Noffset / 2)

    for i in tqdm(range(num_bscans), desc="Aligning B-scans"):
        bscan = raw_data1[:, :, i]

        if (i % 2) == 0:
            # MATLAB odd index → Python even index (0,2,4,...)
            # Odd B-scan: shift LEFT by half_shift
            shifted = np.roll(bscan, shift=-half_shift, axis=1)
        else:
            # Even B-scan: flip horizontally then shift RIGHT
            flipped = np.fliplr(bscan)
            shifted = np.roll(flipped, shift=half_shift, axis=1)

        raw_aligned[:, :, i] = shifted

    print(">>>>>>> DATA ALIGNMENT COMPLETE")
    return raw_aligned

dataPerAline = 256
ALinesPerBScan = 1000
odd_top_crop = 120
odd_bottom_crop = 100
Noffset = 0
even_crop_end = ALinesPerBScan - odd_top_crop
even_crop_start = even_crop_end - odd_top_crop - odd_bottom_crop + 1

F = r'\\10.229.121.108\DataArchive\ORPAM_Data\EndometrialCancer\20250415_Theker_hyperplasia_39\anterior.bin'

# 1. File size
fileSizeBytes = os.path.getsize(F)
print("File size (bytes):", fileSizeBytes)

# 2. Compute number of B-lines (same as MATLAB floor)
BLinesPerCScan = math.floor(fileSizeBytes // (8 * ALinesPerBScan * dataPerAline))
print("BLinesPerCScan =", BLinesPerCScan)

# 3. Read binary big-endian double
raw = np.fromfile(F, dtype='>f8')

# 4. Reshape same as MATLAB
raw = raw.reshape((dataPerAline, ALinesPerBScan * BLinesPerCScan), order='F')
raw_data1 = raw.reshape((dataPerAline, ALinesPerBScan, BLinesPerCScan), order='F')

print("raw_data1 shape =", raw_data1.shape)

raw_data1 = align_bscans(raw_data1, Noffset)

print("Aligned data shape:", raw_data1.shape)

# 2. If number of B-scans is odd, drop the last one
if (raw_data1.shape[2] % 2) == 1:
    raw_data1 = raw_data1[:, :, :raw_data1.shape[2]-1]

# 3. Extract odd and even B-scans
raw_data1_odd  = raw_data1[:, :, 0::2]   # MATLAB 1:2:end  -> Python 0::2
raw_data1_even = raw_data1[:, :, 1::2]   # MATLAB 2:2:end  -> Python 1::2

# Step 1: Crop
raw_data1_odd_crop  = raw_data1_odd[:, odd_top_crop : -odd_bottom_crop, :]
raw_data1_even_crop = raw_data1_even[:, even_crop_start-1 : even_crop_end, :]

# Step 2: Concatenate along the A-line dimension (2nd dim → axis=1)
raw_data1_crop_combined = np.concatenate((raw_data1_odd_crop, raw_data1_even_crop), axis=1)

raw_data1_resized = resize(
    raw_data1_crop_combined,
    (raw_data1_odd.shape[0], ALinesPerBScan, BLinesPerCScan),
    order=1,               # linear interpolation (same default as imresize3)
    preserve_range=True,   # keep original intensity values
    anti_aliasing=False
)