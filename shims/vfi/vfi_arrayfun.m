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

% 2. Check persistent vectorized registry
vectorized_names = vfi_vectorized_registry('get');
is_vectorized = false;
if ~isempty(vectorized_names)
    if any(strcmp(vectorized_names, 'FORCE_VECTORIZED'))
        is_vectorized = true;
    else
        for ii = 1:numel(vectorized_names)
            if ~isempty(vectorized_names{ii}) && ~isempty(strfind(func_str, vectorized_names{ii}))
                is_vectorized = true;
                break;
            end
        end
    end
end

if ~is_vectorized && ~has_gpu_in && evalin('base', 'exist(''vfoptions'', ''var'')')
    vfoptions_base = evalin('base', 'vfoptions');
    if isstruct(vfoptions_base) && isfield(vfoptions_base, 'vectorizedarrayfunnames')
        vn = vfoptions_base.vectorizedarrayfunnames;
        if ischar(vn), vn = {vn}; end
        for ii = 1:numel(vn)
            if ~isempty(vn{ii}) && ~isempty(strfind(func_str, vn{ii}))
                is_vectorized = true;
                break;
            end
        end
    end
end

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

% On CUDA GPU, use direct vectorized implicit-broadcast evaluation when registered AND slice <= 200M doubles (~1.6 GB),
% so intermediate temporaries stay 100% inside GDDR VRAM while avoiding redundant FP64 pow/exp/log across aprime.
if has_gpu_in
    if is_vectorized && prod(full_sz) <= 8.0e8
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
