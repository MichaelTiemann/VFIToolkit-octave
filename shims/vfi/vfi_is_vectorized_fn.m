function is_vec = vfi_is_vectorized_fn(ReturnFn, check_base_ws)
%VFI_IS_VECTORIZED_FN Authoritative vectorized ReturnFn / aprimeFn registry lookup.
%   Matches direct handles (@Fn), strings ('Fn'), and anonymous wrappers (@(...) Fn(...)).

if nargin < 2 || isempty(check_base_ws)
    check_base_ws = false;
end

if ischar(ReturnFn)
    func_str = ReturnFn;
else
    func_str = func2str(ReturnFn);
end

is_vec = false;
vectorized_names = vfi_vectorized_registry('get');
if ~isempty(vectorized_names)
    if any(strcmp(vectorized_names, 'FORCE_VECTORIZED'))
        is_vec = true;
        return;
    end
    for ii = 1:numel(vectorized_names)
        vn_i = vectorized_names{ii};
        if ~isempty(vn_i) && ~isempty(strfind(func_str, vn_i)) %#ok<STREMP>
            is_vec = true;
            return;
        end
    end
end

if check_base_ws && evalin('base', 'exist(''vfoptions'', ''var'')')
    vfoptions_base = evalin('base', 'vfoptions');
    if isstruct(vfoptions_base) && isfield(vfoptions_base, 'vectorizedarrayfunnames')
        vn = vfoptions_base.vectorizedarrayfunnames;
        if ischar(vn), vn = {vn}; end
        for ii = 1:numel(vn)
            if ~isempty(vn{ii}) && ~isempty(strfind(func_str, vn{ii})) %#ok<STREMP>
                is_vec = true;
                return;
            end
        end
    end
end

end
