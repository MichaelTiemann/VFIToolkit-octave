function [F, was_unexpanded] = vfi_arrayfun_broadcast(ReturnFn, varargin)
%VFI_ARRAYFUN_BROADCAST Evaluate vectorized ReturnFn without repmat-expanding singleton dims.
%   Returns unexpanded F (was_unexpanded = true) whenever ReturnFn is registered as vectorized
%   and fits within the live GPU VRAM vectorization cap; falls back to full-shape vfi_arrayfun
%   (was_unexpanded = false) for unregistered scalar functions or oversized GPU tensors.

has_gpu_in = false;
if exist('OCTAVE_VERSION', 'builtin') == 0
    for k = 1:numel(varargin)
        if isa(varargin{k}, 'gpuArray')
            has_gpu_in = true;
            break;
        end
    end
end

is_vec = vfi_is_vectorized_fn(ReturnFn, ~has_gpu_in);
if ~is_vec
    F = vfi_arrayfun(ReturnFn, varargin{:});
    was_unexpanded = false;
    return;
end

if has_gpu_in
    max_nd = 2;
    for i = 1:numel(varargin)
        vi = varargin{i};
        if (isnumeric(vi) || islogical(vi)) && ~isscalar(vi)
            max_nd = max(max_nd, ndims(vi));
        end
    end
    full_sz = ones(1, max_nd);
    for i = 1:numel(varargin)
        vi = varargin{i};
        if (isnumeric(vi) || islogical(vi)) && ~isscalar(vi)
            sz = size(vi);
            sz(end+1:max_nd) = 1;
            full_sz = max(full_sz, sz);
        end
    end
    n_tot = prod(full_sz);
    if n_tot > 3.2e7
        persistent cached_gpu_cap
        if isempty(cached_gpu_cap)
            g_dev = gpuDevice();
            cached_gpu_cap = min(8.5e8, floor(0.85 * double(g_dev.TotalMemory) / 32.0));
        end
        vec_cap = cached_gpu_cap;
        if n_tot > vec_cap
            F = arrayfun(ReturnFn, varargin{:});
            was_unexpanded = false;
            return;
        end
    end
end

if ischar(ReturnFn)
    ReturnFn = str2func(ReturnFn);
end
F = ReturnFn(varargin{:});
was_unexpanded = true;

end
