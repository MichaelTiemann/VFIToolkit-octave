function varargout = vfi_arrayfun(ReturnFn, varargin)
%VFI_ARRAYFUN GPU-aware and CPU-vectorized N-D grid evaluator for UFHorz / UInfHorz.
%   When ReturnFn is registered in vfi_vectorized_registry, executes direct vectorized
%   implicit-broadcast arithmetic on BOTH gpuArray (CUDA) and CPU arrays—avoiding redundant
%   FP64 transcendental (pow/exp/log) evaluation across uninvolved dimensions (such as aprime)
%   when slice sizes are bounded inside GDDR VRAM. Falls back to @gpuArray/arrayfun when
%   unregistered or when output tensor exceeds 200M elements.

n_out = max(1, nargout);
varargout = cell(1, n_out);

% 1. Standard built-in arrayfun pass-through for Name-Value / cell / struct / multi-output calls
func_str = func2str(ReturnFn);
is_builtin_ctor = strcmp(func_str, 'ones') || strcmp(func_str, 'zeros') ...
    || strcmp(func_str, 'nan') || strcmp(func_str, 'inf') ...
    || strcmp(func_str, 'true') || strcmp(func_str, 'false');
has_char_opt = false;
has_gpu_in   = false;
if exist('OCTAVE_VERSION', 'builtin') == 0
    for k = 1:numel(varargin)
        if isa(varargin{k}, 'gpuArray')
            has_gpu_in = true;
        end
        if ischar(varargin{k}) || isstring(varargin{k}) || iscell(varargin{k}) || isstruct(varargin{k})
            has_char_opt = true;
            break;
        end
    end
else
    for k = 1:numel(varargin)
        if ischar(varargin{k}) || isstring(varargin{k}) || iscell(varargin{k}) || isstruct(varargin{k})
            has_char_opt = true;
            break;
        end
    end
end

if numel(varargin) < 2 || has_char_opt || n_out > 1 || is_builtin_ctor
    if has_gpu_in
        [varargout{:}] = arrayfun(ReturnFn, varargin{:});
    else
        [varargout{:}] = builtin('arrayfun', ReturnFn, varargin{:});
    end
    return;
end

% 2. Check persistent vectorized registry (shared single-source-of-truth lookup)
is_vectorized = vfi_is_vectorized_fn(ReturnFn, ~has_gpu_in);

% 3. Compute target broadcast shape across non-scalar array arguments
max_nd = 2;
last_arr_idx = 0;
for i = numel(varargin):-1:1
    if (isnumeric(varargin{i}) || islogical(varargin{i})) && ~isscalar(varargin{i})
        last_arr_idx = i;
        break;
    end
end
if last_arr_idx > 0
    for i = 1:last_arr_idx
        max_nd = max(max_nd, ndims(varargin{i}));
    end
    full_sz = ones(1, max_nd);
    for i = 1:last_arr_idx
        sz = size(varargin{i});
        sz(end+1:max_nd) = 1;
        full_sz = max(full_sz, sz);
    end
else
    full_sz = [1, 1];
end

% On CUDA GPU, use direct vectorized implicit-broadcast evaluation when registered AND slice fits inside
% live free GDDR VRAM (3x FP64 headroom for ReturnMatrix + RHS + ReturnFn temporaries), avoiding redundant
% FP64 pow/exp/log across uninvolved dimensions while preventing PCIe spill or OOM on 8-32 GB GPUs.
if has_gpu_in
    n_tot = prod(full_sz);
    fits_gpu_vec = false;
    if is_vectorized
        if n_tot <= 3.2e7
            fits_gpu_vec = true;
        else
            persistent cached_gpu_cap
            if isempty(cached_gpu_cap)
                g_dev = gpuDevice();
                cached_gpu_cap = min(8.5e8, floor(0.85 * double(g_dev.TotalMemory) / 32.0));
            end
            vec_cap = cached_gpu_cap;
            fits_gpu_vec = (n_tot <= vec_cap);
        end
    end
    if fits_gpu_vec
        F = ReturnFn(varargin{:});
        f_sz = size(F);
        f_sz(end+1:numel(full_sz)) = 1;
        if any(f_sz ~= full_sz)
            F = repmat(F, full_sz ./ f_sz);
        end
        varargout{1} = F;
    else
        varargout{1} = arrayfun(ReturnFn, varargin{:});
    end
    return;
end

% 4. CPU vectorized fast-path (MATLAB No-GPU & GNU Octave) or scalar fallback
if is_vectorized
    F = ReturnFn(varargin{:});
    if last_arr_idx > 0
        f_sz = size(F);
        f_sz(end+1:max_nd) = 1;
        if any(f_sz ~= full_sz)
            F = repmat(F, full_sz ./ f_sz);
        end
    end
    varargout{1} = F;
else
    varargout{1} = arrayfun_expand(ReturnFn, varargin{:});
end

end
