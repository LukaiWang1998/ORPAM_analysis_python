clear;
close all;
load("raw_data1_resized.mat");
fs = 20e6;
[freq, spectra_cube] = spectrum_map(raw_data1_resized, fs);
[max_val_map, max_freq_map] = get_max_spectral_features(spectra_cube, freq, 50);
% [freq_avgAline, spectra_cube_avgAline] = spectrum_map_avgAline(raw_data1_resized, fs, n_avg_alines);
% [max_val_map_avgAline, max_freq_map_avgAline] = get_max_spectral_features(spectra_cube_avgAline, freq_avgAline, 50);
