

# -*- coding: utf-8 -*-
"""
Created on Wed Dec 10 12:09:07 2025

@author: Admin
"""

import os
import math
import numpy as np
from tqdm import tqdm
from skimage.transform import resize
# import h5py
import torch
from scipy.io import savemat
import matplotlib.pyplot as plt
import hdf5storage
import torch.nn.functional as F
from scipy.ndimage import median_filter
# from tqdm import tqdm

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

# def spectrum_map_gpu(raw_data, fs, batch_size=None):
#     """
#     Further optimized version with fused operations and batch processing.
    
#     Args:
#         raw_data: numpy array of shape (T, N, M) or (N, M, T)
#         fs: sampling frequency (Hz)
#         batch_size: optional batch size for large datasets
    
#     Returns:
#         freq: frequency array
#         spectra: power spectra
#     """
#     # Convert to numpy if needed
#     if isinstance(raw_data, torch.Tensor):
#         raw_np = raw_data.cpu().numpy()
#     else:
#         raw_np = np.asarray(raw_data, dtype=np.float32)
    
#     # Ensure time dimension is first
#     if raw_np.shape[-1] < raw_np.shape[0]:
#         raw_np = np.moveaxis(raw_np, -1, 0)
    
#     T, N, M = raw_np.shape
#     n_fft = 2 ** int(np.ceil(np.log2(T)))
#     n_freq = n_fft // 2 + 1
    
#     # ---- 1. Process in batches if data is large ----
#     if batch_size is None:
#         # Auto-determine batch size based on GPU memory
#         free_memory = torch.cuda.mem_get_info()[0]  # Free memory in bytes
#         # Estimate memory needed per pixel
#         bytes_per_pixel = T * 4  # float32
#         max_pixels = int(free_memory * 0.8 / bytes_per_pixel)  # Use 80% of free memory
#         batch_size = min(N * M, max(max_pixels // T, 1))
    
#     # Initialize output
#     P_total = torch.zeros((n_freq, N, M), device='cuda', dtype=torch.float32)
    
#     # Create window once
#     window = torch.hann_window(T, device='cuda').reshape(-1, 1)
    
#     # Process in batches
#     total_pixels = N * M
#     num_batches = (total_pixels + batch_size - 1) // batch_size
    
#     for batch_idx in range(num_batches):
#         start_idx = batch_idx * batch_size
#         end_idx = min(start_idx + batch_size, total_pixels)
        
#         # Reshape batch
#         batch_size_actual = end_idx - start_idx
#         batch_indices = np.unravel_index(
#             np.arange(start_idx, end_idx), 
#             (N, M)
#         )
        
#         # Extract batch data
#         batch_data = raw_np[:, batch_indices[0], batch_indices[1]]  # (T, batch_size)
        
#         # Move to GPU
#         batch_tensor = torch.as_tensor(
#             batch_data, 
#             dtype=torch.float32, 
#             device='cuda'
#         )
        
#         # Process batch
#         with torch.cuda.amp.autocast(enabled=True):
#             # Remove DC and apply window
#             batch_mean = batch_tensor.mean(dim=0, keepdim=True)
#             batch_centered = batch_tensor - batch_mean
#             windowed = batch_centered * window
            
#             # FFT
#             Y = torch.fft.rfft(windowed, n=n_fft, dim=0)
            
#             # Power spectrum
#             P_batch = (Y.abs() / n_fft) ** 2
#             if n_freq > 2:
#                 P_batch[1:-1] *= 2
        
#         # Store results
#         P_total[:, batch_indices[0], batch_indices[1]] = P_batch
    
#     # Frequency axis
#     freq = (fs * torch.arange(n_freq, device='cuda') / n_fft).cpu().numpy()
    
#     return freq, P_total


def spectrum_map_gpu(raw_data, fs, batch_size=None, show_progress=True):
    """
    GPU-accelerated spectrum mapping with optional progress bar.

    Args:
        raw_data: numpy array of shape (T, N, M) or (N, M, T)
        fs: sampling frequency (Hz)
        batch_size: optional batch size for large datasets
        show_progress: bool, show tqdm progress bar

    Returns:
        freq: frequency array (numpy)
        spectra: torch.Tensor (n_freq, N, M) on GPU
    """
    # Convert to numpy if needed
    if isinstance(raw_data, torch.Tensor):
        raw_np = raw_data.cpu().numpy()
    else:
        raw_np = np.asarray(raw_data, dtype=np.float32)

    # Ensure time dimension is first
    if raw_np.shape[-1] < raw_np.shape[0]:
        raw_np = np.moveaxis(raw_np, -1, 0)

    T, N, M = raw_np.shape
    n_fft = 2 ** int(np.ceil(np.log2(T)))
    n_freq = n_fft // 2 + 1

    # ---- Determine batch size automatically ----
    if batch_size is None:
        free_memory = torch.cuda.mem_get_info()[0]  # bytes
        bytes_per_pixel = T * 4  # float32
        max_pixels = int(free_memory * 0.8 / bytes_per_pixel)
        batch_size = min(N * M, max(max_pixels // T, 1))

    # Output tensor
    P_total = torch.zeros((n_freq, N, M), device="cuda", dtype=torch.float32)

    # Hann window (reuse once)
    window = torch.hann_window(T, device="cuda").reshape(-1, 1)

    total_pixels = N * M
    num_batches = (total_pixels + batch_size - 1) // batch_size

    # ---- Progress bar wrapper ----
    batch_iter = range(num_batches)
    if show_progress:
        batch_iter = tqdm(batch_iter, desc="Spectrum mapping (GPU)", unit="batch")

    # ---- Main loop ----
    for batch_idx in batch_iter:
        start_idx = batch_idx * batch_size
        end_idx = min(start_idx + batch_size, total_pixels)

        # Pixel indices
        batch_indices = np.unravel_index(
            np.arange(start_idx, end_idx),
            (N, M)
        )

        # Extract batch: (T, batch_size)
        batch_data = raw_np[:, batch_indices[0], batch_indices[1]]

        # Move to GPU
        batch_tensor = torch.as_tensor(
            batch_data,
            dtype=torch.float32,
            device="cuda"
        )

        with torch.cuda.amp.autocast(enabled=True):
            # Remove DC
            batch_centered = batch_tensor - batch_tensor.mean(dim=0, keepdim=True)

            # Windowing
            windowed = batch_centered * window

            # FFT
            Y = torch.fft.rfft(windowed, n=n_fft, dim=0)

            # Power spectrum
            P_batch = (Y.abs() / n_fft) ** 2
            if n_freq > 2:
                P_batch[1:-1] *= 2.0

        # Store results
        P_total[:, batch_indices[0], batch_indices[1]] = P_batch

    # Frequency axis
    freq = (fs * torch.arange(n_freq, device="cuda") / n_fft).cpu().numpy()

    return freq, P_total


def get_max_spectral_features(spectra_cube, freq, dB_vas):
    """
    spectra_cube : torch tensor (n_freq, N, M) on GPU
    freq         : numpy array (n_freq,) or torch tensor
    dB_vas       : threshold in dB (e.g., 40)

    Returns:
        max_val_map  : (N, M) tensor on GPU, normalized max magnitude
        max_freq_map : (N, M) tensor on GPU, frequency at max magnitude
    """

    # Ensure freq is tensor on GPU
    if not torch.is_tensor(freq):
        freq = torch.as_tensor(freq, device='cuda', dtype=torch.float32)

    # ---- 1. Get max spectral value and index along freq dimension ----
    max_val, max_idx = torch.max(spectra_cube, dim=0)   # (N, M)

    # ---- 2. Normalize by global max ----
    max_val = max_val / (max_val.max() + 1e-12)

    # ---- 3. Convert to dB ----
    max_val_dB = 20 * torch.log10(max_val + 1e-12)

    # ---- 4. Mask pixels above threshold (valid) ----
    mask = max_val_dB >= -dB_vas   # Boolean mask (N, M)

    # ---- 5. Allocate outputs ----
    max_val_map = torch.zeros_like(max_val, device='cuda')
    max_freq_map = torch.zeros_like(max_val, device='cuda')

    # ---- 6. Assign only valid pixels ----
    max_val_map[mask] = max_val[mask]
    max_freq_map[mask] = freq[max_idx[mask]]

    return max_val_map, max_freq_map

# ==================== MEAN FREQUENCY CALCULATION ====================
def calculate_mean_frequency_gpu(spectra_cube, freq):
    """
    Calculate intensity-weighted mean frequency map on GPU.
    
    Args:
        spectra_cube: torch.Tensor of shape (n_freq, N, M) on GPU
        freq: numpy array of shape (n_freq,) frequency values
    
    Returns:
        mean_freq_map: torch.Tensor of shape (N, M) on GPU
    """
    # Ensure freq is on GPU
    if not torch.is_tensor(freq):
        freq_tensor = torch.as_tensor(freq, device=spectra_cube.device, dtype=torch.float32)
    else:
        freq_tensor = freq.to(spectra_cube.device)
    
    # Reshape freq for broadcasting: (n_freq, 1, 1)
    freq_expanded = freq_tensor.view(-1, 1, 1)
    
    # Calculate weighted sum: Σ [freq(i) * spectra_cube(i,j,k)]
    weighted_sum = torch.sum(freq_expanded * spectra_cube, dim=0)
    
    # Calculate total power: Σ spectra_cube(i,j,k)
    total_power = torch.sum(spectra_cube, dim=0)
    
    # Mean frequency: weighted_sum / total_power (avoid division by zero)
    epsilon = 1e-12
    mean_freq_map = weighted_sum / (total_power + epsilon)
    
    return mean_freq_map

def dynamic_ranging_log_compression_gpu(RF_DAS_env, dB):
    """
    GPU-accelerated translation of MATLAB dynamic_ranging_log_compression().

    Inputs:
        RF_DAS_env : torch.Tensor, normalized envelope (depth, ALines, BScans)
        dB         : dynamic range in dB (e.g., 40, 60, 75)

    Output:
        log_DAS_data : torch.Tensor, same shape as RF_DAS_env
    """

    device = RF_DAS_env.device
    depth, ALines, BScans = RF_DAS_env.shape

    min_val = 10 ** (-dB / 20)        # threshold value
    scale = 20.0 / dB                 # scaling for log compression

    # Allocate output
    log_DAS_data = torch.zeros_like(RF_DAS_env)

    # ---- Process slice-by-slice (B-scan by B-scan) ----
    for i in range(BScans):

        das_tmp = RF_DAS_env[:, :, i]

        # MATLAB: idx_tmp = das_tmp < min_dBdas
        mask_low = das_tmp < min_val

        # Log compression: (20/dB) * log10(das_tmp) + 1
        das_log = scale * torch.log10(das_tmp + 1e-12) + 1.0

        # Clip low-intensity pixels to zero
        das_log[mask_low] = 0.0

        # Median filter 3×3 (must move to CPU → SciPy → back to GPU)
        das_med = median_filter(das_log.detach().cpu().numpy(), size=(3, 3))
        das_med = torch.from_numpy(das_med).to(device=device, dtype=torch.float32)

        log_DAS_data[:, :, i] = das_med

    print(">>>>>>>> LOG COMPRESSION COMPLETE.")
    return log_DAS_data

def conv_along_depth(bscan, filt_1d):
    """
    bscan   : (depth, ALines) tensor on device
    filt_1d : (K,) 1D tensor on same device
    Returns:
        (depth, ALines) tensor, 'same' convolution along depth axis
    """
    depth, nA = bscan.shape
    K = filt_1d.numel()
    pad = (K - 1) // 2

    # input for conv1d: (batch=1, channels=nA, length=depth)
    x = bscan.T.unsqueeze(0)       # (1, nA, depth)

    # depthwise conv: out_channels = nA, groups = nA
    weight = filt_1d.view(1, 1, K).repeat(nA, 1, 1)   # (nA,1,K)

    y = F.conv1d(F.pad(x, (pad, pad)), weight, groups=nA)  # (1,nA,depth)
    return y.squeeze(0).T   # (depth,nA)

def hilbert_torch(x, dim=0):
    """
    x : real tensor
    dim : dimension along which to compute Hilbert transform
    Returns complex analytic signal along `dim`.
    """
    Xf = torch.fft.fft(x, dim=dim)
    N = x.shape[dim]

    h = torch.zeros(N, dtype=torch.complex64, device=x.device)
    if N % 2 == 0:
        h[0] = 1
        h[N//2] = 1
        h[1:N//2] = 2
    else:
        h[0] = 1
        h[1:(N+1)//2] = 2

    # reshape for broadcasting
    shape = [1] * x.ndim
    shape[dim] = N
    h = h.view(*shape)

    Xf = Xf * h
    return torch.fft.ifft(Xf, dim=dim)

def _conv2d_same(x2d, k2d):
    """
    x2d: (H, W) float tensor
    k2d: (kh, kw) float tensor
    returns: (H, W)
    """
    H, W = x2d.shape
    kh, kw = k2d.shape
    pad_y = kh // 2
    pad_x = kw // 2
    x = x2d[None, None, :, :]  # (1,1,H,W)
    k = k2d[None, None, :, :]  # (1,1,kh,kw)
    y = F.conv2d(F.pad(x, (pad_x, pad_x, pad_y, pad_y), mode="replicate"), k)
    return y[0, 0]

def _wiener2_torch(x2d, win=(3, 3), eps=1e-12):
    """
    Approximate MATLAB wiener2(x, [m n]) behavior.
    x2d: (H, W)
    """
    m, n = win
    device = x2d.device
    dtype = x2d.dtype

    kernel = torch.ones((m, n), device=device, dtype=dtype) / (m * n)

    local_mean = _conv2d_same(x2d, kernel)
    local_mean_sq = local_mean * local_mean
    local_var = _conv2d_same(x2d * x2d, kernel) - local_mean_sq
    local_var = torch.clamp(local_var, min=0.0)

    # MATLAB estimates noise power as the average of local variances
    noise = torch.mean(local_var)

    # Wiener filter
    var_minus_noise = torch.clamp(local_var - noise, min=0.0)
    gain = var_minus_noise / (local_var + eps)
    y = local_mean + gain * (x2d - local_mean)
    return y

def _deconvlucy_torch(img2d, psf2d, iters=3, eps=1e-12):
    """
    Lucy-Richardson deconvolution, similar to MATLAB deconvlucy(img, psf, iters).
    img2d: (H, W), nonnegative
    psf2d: (kh, kw), should be normalized
    """
    psf = psf2d / (psf2d.sum() + eps)
    psf_flip = torch.flip(psf, dims=(0, 1))

    # init estimate (MATLAB default is essentially img)
    est = torch.clamp(img2d, min=eps)

    for _ in range(iters):
        conv_est = _conv2d_same(est, psf)
        relative_blur = img2d / (conv_est + eps)
        est = est * _conv2d_same(relative_blur, psf_flip)
        est = torch.clamp(est, min=eps)

    return est

def _pad2d_replicate(x2d: torch.Tensor, pad_hw: int) -> torch.Tensor:
    """
    Replicate-pad a 2D tensor (H,W) by pad_hw on all sides.
    F.pad with mode='replicate' needs 4D/5D input, so we temporarily add N,C dims.
    """
    if pad_hw <= 0:
        return x2d
    x4 = x2d.unsqueeze(0).unsqueeze(0)  # (1,1,H,W)
    y4 = F.pad(x4, (pad_hw, pad_hw, pad_hw, pad_hw), mode="replicate")
    return y4.squeeze(0).squeeze(0)

def synthetic_aperture_beamforming_gpu_accel(
    raw_data1_torch,
    info,
    h,
    N,
    N_repeat=1,
    device="cuda"
):
    """
    Accelerated GPU version of your reference synthetic_aperture_beamforming_gpu.
    Key: removes the inner neighbor loop (j0) and vectorizes across all i0 and neighbors.

    Keeps post-processing identical:
      envelope -> pad -> wiener2(3x3) -> deconvlucy(..., 3 iters) -> crop -> clamp.
    """

    raw_data1_torch = raw_data1_torch.to(device)
    depth, A, B = raw_data1_torch.shape

    c        = float(np.array(info["c"]))
    fs       = float(np.array(info["fs"]))
    N_ele_bf = int(np.array(info["N_ele_bf"]))
    xstep    = float(np.array(info["xstep"]))
    pixel_z  = float(np.array(info["pixel_z"]))
    t_focus  = float(np.array(info["t_focus"]))
    Nzeropad = int(np.array(info["Nzeropad"]))

    z_focus = t_focus * c

    SIR    = torch.as_tensor(info["SIR"],       device=device, dtype=torch.float32)  # (depth, N_ele_bf)
    HF_can = torch.as_tensor(info["HF_cancel"], device=device, dtype=torch.float32)
    DC_can = torch.as_tensor(info["DC_cancel"], device=device, dtype=torch.float32)

    h_t = torch.as_tensor(h, device=device, dtype=torch.float32)

    # IMPORTANT: match your original z_sample exactly:
    # z_sample = (1:(Nzeropad+depth))*pixel_z; then drop first Nzeropad
    # => (Nzeropad+1 : Nzeropad+depth)*pixel_z
    z_sample = (torch.arange(depth, device=device, dtype=torch.float32) + (Nzeropad + 1)) * pixel_z  # (depth,)

    RF_raw_all = torch.zeros_like(raw_data1_torch)
    RF_Sum_all = torch.zeros_like(raw_data1_torch)

    bf_radius = (N_ele_bf - 1) // 2
    pad_hw = int(np.floor(N / 2))

    # precompute i indices (0-based)
    i0 = torch.arange(A, device=device).view(1, A, 1)  # (1, A, 1)

    for idx_bscan in tqdm(range(B), desc="SAFT B-scans (ACCEL)"):
        bscan = raw_data1_torch[:, :, idx_bscan]          # (depth, A)
        bscan = conv_along_depth(bscan, HF_can)           # match reference
        RF_Sum = bscan

        for idx_order in range(N_repeat):
            bf_radius_tmp = int(round(bf_radius / (idx_order + 1)))

            # offsets for neighbors: [-r, ..., +r]
            offsets = torch.arange(-bf_radius_tmp, bf_radius_tmp + 1, device=device).view(1, 1, -1)  # (1,1,K)
            K = offsets.shape[-1]

            # j indices for all i and all offsets
            j0 = i0 + offsets                              # (1, A, K)
            valid_j = (j0 >= 0) & (j0 < A)                  # (1, A, K)
            j0_clamped = j0.clamp(0, A - 1).long()          # (1, A, K)

            # x depends on |j - i| with MATLAB indexing (difference is same in 0-based)
            x = xstep * torch.abs(offsets.to(torch.float32))  # (1,1,K)

            # build TOF mapping (depth, A, K)
            z_diff = z_sample - z_focus                      # (depth,)
            R_z = z_focus + torch.sign(z_diff)[:, None, None] * torch.sqrt(
                x**2 + (z_focus - z_sample)[:, None, None]**2
            )                                               # (depth,1,K) broadcast over A
            TOF = R_z / c
            rxReadPtr = torch.round(TOF * fs) - Nzeropad     # (depth,1,K) in MATLAB 1-based pointer units

            # expand over A
            rxReadPtr = rxReadPtr.expand(depth, A, K)

            # outside mask BEFORE clamping (match reference)
            mask_outside = (rxReadPtr < 1) | (rxReadPtr > depth)

            # convert to 0-based indices after clamping
            rx_idx0 = rxReadPtr.clamp(1, depth).long() - 1   # (depth, A, K)

            # ---- gather neighbor traces RF_Sum(:, j) for all (i,offset) at once ----
            # RF_Sum: (depth, A)
            RF_expand = RF_Sum.unsqueeze(2).expand(depth, A, K)                # (depth,A,K)
            j_idx_expand = j0_clamped.expand(depth, A, K)                      # (depth,A,K)
            RF_neighbors = torch.gather(RF_expand, dim=1, index=j_idx_expand)  # (depth,A,K) == rf_fil for each neighbor j

            # ---- depth-warp: rf_tmp = rf_fil(rx_idx0) ----
            rf_tmp = torch.gather(RF_neighbors, dim=0, index=rx_idx0)          # (depth,A,K)

            # apply invalid masks (reference sets to 0 when outside depth)
            rf_tmp[mask_outside] = 0.0
            rf_tmp = rf_tmp * valid_j.expand(depth, A, K).to(rf_tmp.dtype)

            # ---- SIR weights: in reference, column = bf_radius_tmp - i0 + j0 = bf_radius_tmp + offset ----
            # => just use SIR[:, 0:K] aligned with offsets [-r..r]
            W = SIR[:, :K].unsqueeze(1).expand(depth, A, K)  # (depth,A,K)

            # also zero weights where neighbor is invalid (to match edge behavior of shorter L_lr)
            W = W * valid_j.expand(depth, A, K).to(W.dtype)

            das = rf_tmp * W  # (depth,A,K)

            # area_z = sum(W_tmp,2) in reference (over lateral neighbors)
            area_z = torch.sum(W, dim=2).clamp(min=1.0 + 1e-2)  # (depth,A)

            rf_sum0 = torch.sum(das, dim=2)                     # (depth,A)

            rf_sum_squared = (rf_sum0 / area_z) ** 2
            rf_squared_sum = torch.sum(das ** 2, dim=2) / area_z

            CF_das = rf_sum_squared / (rf_squared_sum + 1e-12)
            CF_var = torch.sqrt(CF_das / (1 + 1e-3 - CF_das + 1e-12))
            CF_var[torch.isnan(CF_var)] = 0.0

            RF_Sum = rf_sum0 * CF_var                           # (depth,A)

        # post-processing identical to your reference
        RF_Sum = conv_along_depth(RF_Sum, DC_can)
        RF_raw = RF_Sum.clone()

        RF_env = torch.abs(hilbert_torch(RF_Sum, dim=0))

        I_pad = _pad2d_replicate(RF_env, pad_hw)
        I_pad = _wiener2_torch(I_pad, win=(3, 3))
        I_pad = torch.clamp(I_pad, min=0.0)

        I_pad = _deconvlucy_torch(I_pad, h_t, iters=3)
        I_pad = torch.clamp(I_pad, min=0.0)

        RF_out = I_pad[pad_hw:-pad_hw, pad_hw:-pad_hw] if pad_hw > 0 else I_pad

        RF_raw_all[:, :, idx_bscan] = RF_raw
        RF_Sum_all[:, :, idx_bscan] = RF_out

    return RF_raw_all, RF_Sum_all

def get_folder_names(parent_folder, exclude_list=None):
    """
    Extract subdirectory names from a given parent folder,
    with an optional list of directories to exclude.

    Parameters
    ----------
    parent_folder : str
        Path to the directory containing subdirectories
    exclude_list : list of str, optional
        Directory names to exclude

    Returns
    -------
    folder_names : list of str
        Valid subdirectory names
    """

    # List all entries in the parent folder
    dir_entries = os.listdir(parent_folder)

    # Keep only directories
    dir_names = [
        name for name in dir_entries
        if os.path.isdir(os.path.join(parent_folder, name))
    ]

    # Default exclude list (always exclude '.' and '..')
    default_exclude = ['.', '..']

    # Merge exclude lists
    if exclude_list:
        exclude = set(default_exclude + exclude_list)
    else:
        exclude = set(default_exclude)

    # Remove excluded directories
    folder_names = [name for name in dir_names if name not in exclude]

    return folder_names

def ORPAM_recon(raw_data1, info, dB, BLinesPerCScan, device="cuda"):
    """
    Python equivalent of MATLAB ORPAM_recon.m

    Inputs
    ------
    raw_data1_torch : torch.Tensor (256, ALines, BScans) on GPU
    info            : dict (from info_ORPAM.npz)
    dB              : dynamic range (e.g. 40)
    BLinesPerCScan  : number of B-scans
    device          : 'cuda' or 'cpu'

    Returns
    -------
    im_plot : torch.Tensor (ALinesPerBScan, BLinesPerCScan), normalized [0,1]
    RF      : dict containing RF_raw_all, RF_Sum_all, RF_DAS_env
    """
    # convert to little-endian float32 for PyTorch
    raw_data1_le = raw_data1.astype('<f4').copy()
    raw_data1_torch = torch.from_numpy(raw_data1_le).to(device)
    # ---------------- Parameters ----------------
    N_repeat = 1
    data_total = 256
    ALinesPerBScan = 1000

    odd_top_crop = 120
    odd_bottom_crop = 100
    even_crop_end = ALinesPerBScan - odd_top_crop
    even_crop_start = even_crop_end - odd_top_crop - odd_bottom_crop

    # ---------------- Gaussian deconvolution kernel ----------------
    N = 21
    sigma = 2

    ind = np.arange(-N // 2, N // 2)
    X, Y = np.meshgrid(ind, ind)
    h = np.exp(-(X**2 + Y**2) / (2 * sigma * sigma))

    rows = np.array([2, 4, 6, 8, 11, 14, 16, 18, 20]) - 1
    h = h[rows, :]
    h = np.vstack([np.zeros((6, N)), h, np.zeros((6, N))])
    h = h / np.sum(h)

    # ---------------- Synthetic aperture beamforming ----------------
    RF_raw_all, RF_Sum_all = synthetic_aperture_beamforming_gpu_accel(
        raw_data1_torch,
        info,
        h,
        N=N,
        N_repeat=N_repeat,
        device=device
    )

    # ---------------- Envelope normalization ----------------
    RF_DAS_env = RF_Sum_all / torch.max(RF_Sum_all)

    # ---------------- Log compression ----------------
    log_DAS_data = dynamic_ranging_log_compression_gpu(RF_DAS_env, dB)

    # ---------------- MIP / PIP projection ----------------
    signal_offset = 11
    z_range = slice(signal_offset - 1, data_total)

    # MATLAB: 1:2:end → Python 0::2
    log_odd  = log_DAS_data[z_range, :, 0::2]
    log_even = log_DAS_data[z_range, :, 1::2]

    projection_method = "MIP"

    if projection_method == "MIP":
        im_mip_odd  = torch.max(log_odd,  dim=0).values
        im_mip_even = torch.max(log_even, dim=0).values
    else:  # PIP
        im_mip_odd  = torch.sum(log_odd,  dim=0)
        im_mip_even = torch.sum(log_even, dim=0)

    # MATLAB mat2gray
    def mat2gray(x):
        return (x - x.min()) / (x.max() - x.min() + 1e-12)

    im_mip_odd  = mat2gray(im_mip_odd)
    im_mip_even = mat2gray(im_mip_even)

    # ---------------- Wiener + Lucy deconvolution ----------------
    l_wiener = 5
    l_sharpen = 7

    psf = torch.as_tensor(
        np.exp(-(X**2 + Y**2) / (2 * l_sharpen * l_sharpen)),
        device=device,
        dtype=torch.float32
    )
    psf /= psf.sum()

    im_mip_odd  = _deconvlucy_torch(_wiener2_torch(im_mip_odd,  (l_wiener, l_wiener)), psf, iters=3)
    im_mip_even = _deconvlucy_torch(_wiener2_torch(im_mip_even, (l_wiener, l_wiener)), psf, iters=3)

    # ---------------- Cropping and concatenation ----------------
    im_plot = torch.cat([
        im_mip_odd[odd_top_crop:-odd_bottom_crop, :],
        im_mip_even[even_crop_start:even_crop_end, :]
    ], dim=0)

    # Final Wiener + resize + mat2gray
    im_plot = _wiener2_torch(im_plot, (5, 5))

    im_plot_np = resize(
        im_plot.detach().cpu().numpy(),
        (ALinesPerBScan, BLinesPerCScan),
        preserve_range=True
    )

    im_plot = torch.from_numpy(im_plot_np).to(device)
    im_plot = mat2gray(im_plot)

    # ---------------- Pack RF outputs ----------------
    RF = {
        "RF_raw_all": RF_raw_all,
        "RF_Sum_all": RF_Sum_all,
        "RF_DAS_env": RF_DAS_env
    }
    
    # Detach im_plot
    im_plot_out = im_plot.detach().cpu().numpy()

    # Detach RF dict properly
    RF_out = {
        "RF_raw_all": RF["RF_raw_all"].detach().cpu().numpy(),
        "RF_Sum_all": RF["RF_Sum_all"].detach().cpu().numpy(),
        "RF_DAS_env": RF["RF_DAS_env"].detach().cpu().numpy(),
    }
    
    return im_plot_out, RF_out


## Basic parameters
fs = 20e6
dB_vas = 50  # threshold in dB
dB = 40
dataPerAline = 256
ALinesPerBScan = 1000
odd_top_crop = 120
odd_bottom_crop = 100
Noffset = 0
even_crop_end = ALinesPerBScan - odd_top_crop
even_crop_start = even_crop_end - odd_top_crop - odd_bottom_crop + 1

file_path = r"\\10.229.121.108\workspace\Lukai\ORPAM ANALYSIS\info_ORPAM.npz"
data = np.load(file_path, allow_pickle=True)
info = dict(data)   # convert back to normal dict

N = 21
sigma = 2

# MATLAB ind = -floor(N/2) : floor(N/2)-1  (to get 21 nums)
ind = np.arange(-N//2, N//2)   # yields 21 values just like MATLAB
X, Y = np.meshgrid(ind, ind)
h = np.exp(-(X**2 + Y**2) / (2 * sigma * sigma))

# MATLAB uses 1-based indexing: [2,4,6,8,11,14,16,18,20]
rows_to_select = np.array([2,4,6,8,11,14,16,18,20]) - 1
h = h[rows_to_select, :]

# Pad 6 zero rows on top and bottom
h = np.vstack([
    np.zeros((6, N)),
    h,
    np.zeros((6, N))
])

# Normalize
h = h / np.sum(h)

# Test case
Data_Path = r'\\10.229.121.108\DataArchive\ORPAM_Data\EndometrialCancer\20250505_McCourt_normal_49\posterior.bin'
# Data_Path = r"\\10.229.121.108\DataArchive\ORPAM_Data\EndometrialCancer\20250224_Sanders_normal_19\endometrium.bin"

# 1. File size
fileSizeBytes = os.path.getsize(Data_Path)
print("File size (bytes):", fileSizeBytes)

# 2. Compute number of B-lines (same as MATLAB floor)
BLinesPerCScan = math.floor(fileSizeBytes // (8 * ALinesPerBScan * dataPerAline))
print("BLinesPerCScan =", BLinesPerCScan)

# 3. Read binary big-endian double
raw = np.fromfile(Data_Path, dtype='>f8')

# 4. Reshape same as MATLAB
raw = raw.reshape((dataPerAline, ALinesPerBScan * BLinesPerCScan), order='F')
raw_data1 = raw.reshape((dataPerAline, ALinesPerBScan, BLinesPerCScan), order='F')

# 5. If number of B-scans is odd, drop the last one
if (raw_data1.shape[2] % 2) == 1:
    raw_data1 = raw_data1[:, :, :raw_data1.shape[2]-1]

print("raw_data1 shape =", raw_data1.shape)

raw_data1 = align_bscans(raw_data1, Noffset)

print("Aligned data shape:", raw_data1.shape)

## ORPAM reconstruction
im_plot, RF = ORPAM_recon(
    raw_data1,
    info,
    dB=40,
    BLinesPerCScan=BLinesPerCScan,
    device="cuda"
)

save_folder = r"C:\Users\lukai\OneDrive - Washington University in St. Louis\Python codes\20251209_orpam_fft\python"
save_path_mat = os.path.join(save_folder, "RF_Sum_all.mat")
hdf5storage.savemat(
    save_path_mat,
    {"RF_Sum_all": RF["RF_Sum_all"].detach().cpu().numpy()},
    format="7.3"
)

print(f"Saved as .mat to: {save_path_mat}")

save_path_mat = os.path.join(save_folder, "im_plot.mat")
im_plot_np = im_plot
savemat(save_path_mat, {
    'im_plot': im_plot_np
})
print(f"Saved as .mat to: {save_path_mat}")

## Resize raw_data for frequency analysis
# Extract odd and even B-scans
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

raw_data1_resized = np.swapaxes(raw_data1_resized, 1, 2)
raw_data1_resized = raw_data1_resized.astype(np.float32)
raw_data1_resized = np.swapaxes(raw_data1_resized, 1, 2)

freq, spectra_cube = spectrum_map_gpu(raw_data1_resized, fs)
mean_freq_map = calculate_mean_frequency_gpu(spectra_cube, freq)
max_val_map, max_freq_map = get_max_spectral_features(spectra_cube, freq, dB_vas)

spectra_cube_np = spectra_cube.detach().cpu().numpy()
save_path_mat = os.path.join(save_folder, "spectra_cube.mat")
if os.path.exists(save_path_mat):
    os.remove(save_path_mat)

hdf5storage.savemat(
    save_path_mat,
    {"spectra_cube": spectra_cube_np},
    format="7.3"
)
print(f"Saved as .mat to: {save_path_mat}")


save_path_mat = os.path.join(save_folder, "raw_data1_resized.mat")
if os.path.exists(save_path_mat):
    os.remove(save_path_mat)

hdf5storage.savemat(
    save_path_mat,
    {"raw_data1_resized": raw_data1_resized},
    format="7.3"
)
print(f"Saved as .mat to: {save_path_mat}")

save_path_mat = os.path.join(save_folder, "raw_data1.mat")
if os.path.exists(save_path_mat):
    os.remove(save_path_mat)

hdf5storage.savemat(
    save_path_mat,
    {"raw_data1": raw_data1},
    format="7.3"
)
print(f"Saved as .mat to: {save_path_mat}")

save_path_mat = os.path.join(save_folder, "max_val_map.mat")
max_val_map_np = max_val_map.detach().cpu().numpy()
savemat(save_path_mat, {
    'max_val_map': max_val_map_np
})
print(f"Saved as .mat to: {save_path_mat}")

save_path_mat = os.path.join(save_folder, "max_freq_map.mat")
max_freq_map_np = max_freq_map.detach().cpu().numpy()
savemat(save_path_mat, {
    'max_freq_map': max_freq_map_np
})
print(f"Saved as .mat to: {save_path_mat}")

plt.figure(figsize=(8, 6))
plt.imshow(max_val_map.cpu().numpy().T, cmap='hot', aspect='equal')
plt.colorbar()
plt.title('Max value Map')
plt.xlabel('X')
plt.ylabel('Y')
plt.show()

# Visualize the mean frequency map
plt.figure(figsize=(10, 8))
plt.imshow(mean_freq_map.cpu().numpy(), cmap='jet', aspect='equal')
plt.colorbar(label='Mean Frequency (Hz)')
plt.title('Mean Frequency Map (GPU Accelerated)')
plt.xlabel('X')
plt.ylabel('Y')
plt.show()



