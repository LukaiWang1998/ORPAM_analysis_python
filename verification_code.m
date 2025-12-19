%% Clear workspace and set path
clear; clc; close all;

% Define the file path - Use the .mat file instead
python_folder = 'python';
mat_file_path = fullfile(python_folder, 'spectra_cube.mat');

% Check if file exists
if ~exist(mat_file_path, 'file')
    error('File not found: %s\nPlease run the Python script first to save the data.', mat_file_path);
end

fprintf('Loading file: %s\n', mat_file_path);

% Load the .mat file
data = load(mat_file_path);

% Display what variables are loaded
disp('Variables loaded:');
disp(fieldnames(data));

% Access the data
spectra_cube = data.spectra_cube;
freq = data.freq;
fs = data.fs;

% Display dimensions
fprintf('Original dimensions (Python style): ');
fprintf('%d ', size(spectra_cube));
fprintf('\n');

% Permute dimensions to MATLAB convention if needed
% Python: (n_freq, N, M) → MATLAB: (N, M, n_freq)
if size(spectra_cube, 1) < size(spectra_cube, 3)
    % The data is already in MATLAB-friendly format
    fprintf('Data appears to be in MATLAB format already.\n');
else
    % Need to permute: (n_freq, N, M) → (N, M, n_freq)
    spectra_cube = permute(spectra_cube, [2, 3, 1]);
    fprintf('Permuted dimensions to MATLAB format: ');
    fprintf('%d ', size(spectra_cube));
    fprintf('\n');
end

% Display information
fprintf('Final dimensions: ');
fprintf('%d ', size(spectra_cube));
fprintf('\n');

fprintf('Frequency array size: %d\n', length(freq));
fprintf('Sampling frequency: %g Hz\n', fs);

% Test: Display a slice
figure;
imagesc(spectra_cube(:, :, 1));  % First frequency slice
colorbar;
title('First frequency slice');