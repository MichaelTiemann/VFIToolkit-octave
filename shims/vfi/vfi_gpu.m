function y = vfi_gpu(x)
%VFI_GPU Move array to CUDA GPU when active and supported; no-op on CPU/Octave/macOS.
persistent has_cuda_hw
if isempty(has_cuda_hw)
    has_cuda_hw = (exist('OCTAVE_VERSION', 'builtin') == 0) ...
        && ~ismac() ...
        && (exist('gpuDeviceCount', 'file') ~= 0) ...
        && (gpuDeviceCount > 0);
end
if has_cuda_hw && ~isappdata(0, 'VFI_FORCE_CPU')
    if isa(x, 'gpuArray')
        y = x;
    else
        y = gpuArray(x);
    end
else
    y = x;
end

end
