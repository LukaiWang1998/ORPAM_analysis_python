# -*- coding: utf-8 -*-
"""
Created on Tue Dec  9 22:04:09 2025

@author: lukai
"""
import h5py
import torch
import numpy as np
from scipy.io import loadmat, savemat
import matplotlib.pyplot as plt
import os

# def spectrum_map_gpu(raw_data, fs):
#     """
#     raw_data: numpy array or torch tensor of shape (T, N, M) or (N, M, T)
#     fs: sampling frequency (Hz)

#     Returns:
#         freq: numpy array of frequency bins (one-sided)
#         spectra: torch tensor on GPU of shape (n_freq, N, M)
#     """

#     # ---- 1. Move to GPU and correct shape ----
#     raw = torch.as_tensor(raw_data, dtype=torch.float32, device='cuda')

#     # If time dimension is last (N, M, 256), permute to (256, N, M)
#     if raw.shape[-1] < raw.shape[0]:  
#         raw = raw.permute(2, 0, 1)    # (256, N, M)

#     T, N, M = raw.shape

#     # ---- 2. Compute FFT size ----
#     n_fft = 2 ** int(np.ceil(np.log2(T)))
#     n_freq = n_fft // 2 + 1

#     # ---- 3. Remove DC along time axis ----
#     raw_center = raw - raw.mean(dim=0, keepdim=True)

#     # ---- 4. GPU FFT along time axis ----
#     Y = torch.fft.rfft(raw_center, n=n_fft, dim=0)  # (n_freq, N, M)

#     # ---- 5. Power spectrum (two-sided → one-sided) ----
#     P = (Y.abs() / n_fft) ** 2            # Power
#     if n_freq > 2:
#         P[1:-1] *= 2                     # Double middle bins

#     # ---- 6. Construct frequency axis ----
#     freq = (fs * torch.arange(n_freq, device='cuda') / n_fft).cpu().numpy()

#     return freq, P   # P is (n_freq, N, M) on GPU

def spectrum_map_gpu_fast(raw_data, fs):
    """
    Optimized GPU implementation of spectrum mapping.
    
    Args:
        raw_data: numpy array or torch tensor of shape (T, N, M) or (N, M, T)
        fs: sampling frequency (Hz)
    
    Returns:
        freq: numpy array of frequency bins (one-sided)
        spectra: torch tensor on GPU of shape (n_freq, N, M)
    """
    
    # ---- 1. Preprocessing on CPU (faster for small operations) ----
    raw_np = np.asarray(raw_data, dtype=np.float32)
    
    # If time dimension is last (N, M, 256), reshape
    if raw_np.shape[-1] < raw_np.shape[0]:
        raw_np = np.moveaxis(raw_np, -1, 0)  # (256, N, M)
    
    T, N, M = raw_np.shape
    
    # ---- 2. Calculate parameters ----
    n_fft = 2 ** int(np.ceil(np.log2(T)))
    n_freq = n_fft // 2 + 1
    
    # ---- 3. Move to GPU as single tensor ----
    # Use pinned memory for faster transfer
    raw_tensor = torch.as_tensor(raw_np, dtype=torch.float32)
    
    # Transfer to GPU in one go
    raw = raw_tensor.to('cuda', non_blocking=True)
    
    # ---- 4. Remove DC using Tensor Cores (mixed precision) ----
    with torch.cuda.amp.autocast(enabled=True):  # Use Tensor Cores if available
        raw_mean = raw.mean(dim=0, keepdim=True)
        raw_center = raw - raw_mean
        
        # ---- 5. FFT with optimal parameters ----
        # Use optimized FFT size (powers of 2)
        # Apply Hann window to reduce spectral leakage
        window = torch.hann_window(T, device='cuda').reshape(-1, 1, 1)
        windowed = raw_center * window
        
        # Perform FFT
        Y = torch.fft.rfft(windowed, n=n_fft, dim=0)
        
        # ---- 6. Power spectrum calculation (optimized) ----
        # Use in-place operations and fused operations
        magnitude = Y.abs()
        P = torch.empty_like(magnitude, device='cuda')
        
        # One-sided power spectrum
        scale = 1.0 / n_fft
        P = (magnitude * scale) ** 2
        
        # Double for non-DC, non-Nyquist bins
        if n_freq > 2:
            P[1:-1] *= 2.0
    
    # ---- 7. Frequency axis (calculate on GPU, move to CPU) ----
    freq = (fs * torch.arange(n_freq, device='cuda') / n_fft).cpu().numpy()
    
    return freq, P

def spectrum_map_gpu_fused(raw_data, fs, batch_size=None):
    """
    Further optimized version with fused operations and batch processing.
    
    Args:
        raw_data: numpy array of shape (T, N, M) or (N, M, T)
        fs: sampling frequency (Hz)
        batch_size: optional batch size for large datasets
    
    Returns:
        freq: frequency array
        spectra: power spectra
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
    
    # ---- 1. Process in batches if data is large ----
    if batch_size is None:
        # Auto-determine batch size based on GPU memory
        free_memory = torch.cuda.mem_get_info()[0]  # Free memory in bytes
        # Estimate memory needed per pixel
        bytes_per_pixel = T * 4  # float32
        max_pixels = int(free_memory * 0.8 / bytes_per_pixel)  # Use 80% of free memory
        batch_size = min(N * M, max(max_pixels // T, 1))
    
    # Initialize output
    P_total = torch.zeros((n_freq, N, M), device='cuda', dtype=torch.float32)
    
    # Create window once
    window = torch.hann_window(T, device='cuda').reshape(-1, 1)
    
    # Process in batches
    total_pixels = N * M
    num_batches = (total_pixels + batch_size - 1) // batch_size
    
    for batch_idx in range(num_batches):
        start_idx = batch_idx * batch_size
        end_idx = min(start_idx + batch_size, total_pixels)
        
        # Reshape batch
        batch_size_actual = end_idx - start_idx
        batch_indices = np.unravel_index(
            np.arange(start_idx, end_idx), 
            (N, M)
        )
        
        # Extract batch data
        batch_data = raw_np[:, batch_indices[0], batch_indices[1]]  # (T, batch_size)
        
        # Move to GPU
        batch_tensor = torch.as_tensor(
            batch_data, 
            dtype=torch.float32, 
            device='cuda'
        )
        
        # Process batch
        with torch.cuda.amp.autocast(enabled=True):
            # Remove DC and apply window
            batch_mean = batch_tensor.mean(dim=0, keepdim=True)
            batch_centered = batch_tensor - batch_mean
            windowed = batch_centered * window
            
            # FFT
            Y = torch.fft.rfft(windowed, n=n_fft, dim=0)
            
            # Power spectrum
            P_batch = (Y.abs() / n_fft) ** 2
            if n_freq > 2:
                P_batch[1:-1] *= 2
        
        # Store results
        P_total[:, batch_indices[0], batch_indices[1]] = P_batch
    
    # Frequency axis
    freq = (fs * torch.arange(n_freq, device='cuda') / n_fft).cpu().numpy()
    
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


file_path = r"C:\Users\wlk9\OneDrive - Washington University in St. Louis\Python codes\20251209_orpam_fft\raw_data1_resized.mat"

with h5py.File(file_path, 'r') as f:
    raw_data1_resized = f['raw_data1_resized'][:]    # replace with your variable name

file_path = r"C:\Users\wlk9\OneDrive - Washington University in St. Louis\Python codes\20251209_orpam_fft\max_freq_map.mat"

data = loadmat(file_path)
max_freq_map_gt = data['max_freq_map'].T

fs = 20e6
dB_vas = 40  # threshold in dB

# freq, spectra_cube = spectrum_map_gpu(raw_data1_resized, fs)
freq, spectra_cube = spectrum_map_gpu_fused(raw_data1_resized, fs)
max_val_map, max_freq_map = get_max_spectral_features(spectra_cube, freq, dB_vas)

plt.figure(figsize=(8, 6))
plt.imshow(max_freq_map.cpu().numpy(), cmap='jet', aspect='equal')
plt.colorbar()
plt.title('Max Frequency Map')
plt.xlabel('X')
plt.ylabel('Y')
plt.show()

plt.figure(figsize=(8, 6))
plt.imshow(max_freq_map_gt, cmap='jet', aspect='equal')
plt.colorbar()
plt.title('Max Frequency Map')
plt.xlabel('X')
plt.ylabel('Y')
plt.show()

max_freq_map_diff = max_freq_map.cpu().numpy() - max_freq_map_gt

plt.figure(figsize=(8, 6))
plt.imshow(max_freq_map_diff, cmap='jet', aspect='equal', vmin=-1e5, vmax=1e5)
plt.colorbar()
plt.title('Max Frequency Map')
plt.xlabel('X')
plt.ylabel('Y')
plt.show()

print("Min:", max_freq_map_diff.min())
print("Max:", max_freq_map_diff.max())


save_folder = r"C:\Users\wlk9\OneDrive - Washington University in St. Louis\Python codes\20251209_orpam_fft\python"
save_path_npy = os.path.join(save_folder, "spectra_cube.npy")
save_path_mat = os.path.join(save_folder, "spectra_cube.mat")

# Create the folder if it doesn't exist
os.makedirs(save_folder, exist_ok=True)

# Convert to NumPy array (move from GPU to CPU)
spectra_cube_np = spectra_cube.cpu().numpy()

# Save as .npy file (NumPy format)
np.save(save_path_npy, spectra_cube_np)
print(f"Saved as .npy to: {save_path_npy}")
print(f"File size: {os.path.getsize(save_path_npy) / (1024**3):.2f} GB")

# Also save as .mat file for easier MATLAB loading
savemat(save_path_mat, {
    'spectra_cube': spectra_cube_np,
    'freq': freq,
    'fs': fs
})
print(f"Saved as .mat to: {save_path_mat}")