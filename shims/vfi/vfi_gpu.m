function y = vfi_gpu(x)
%VFI_GPU Move array to CUDA GPU when active and supported; no-op on CPU/Octave/macOS.
if exist('OCTAVE_VERSION', 'builtin') == 0 ...
        && ~ismac() ...
        && ~isappdata(0, 'VFI_FORCE_CPU') ...
        && exist('gpuDeviceCount', 'file') ~= 0 && gpuDeviceCount > 0
    y = gpuArray(x);
else
    y = x;
end

end
