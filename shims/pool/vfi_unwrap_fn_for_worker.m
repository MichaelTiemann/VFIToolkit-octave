function [fh_out, can_pool] = vfi_unwrap_fn_for_worker(fh_in)
%VFI_UNWRAP_FN_FOR_WORKER Convert function handles & scalar-capturing closures to char strings
%   for headless Octave workers. Sets can_pool = false if the handle references a file-local
%   subfunction or non-scalar workspace array that separate worker processes cannot resolve.

if ischar(fh_in)
    fh_out   = fh_in;
    can_pool = (exist(fh_in, 'file') ~= 0) || (exist(fh_in, 'builtin') ~= 0);
    return;
end
if ~isa(fh_in, 'function_handle')
    fh_out   = fh_in;
    can_pool = false;
    return;
end

s = strtrim(func2str(fh_in));
if isempty(s)
    fh_out   = fh_in;
    can_pool = false;
    return;
end
if s(1) ~= '@'
    fh_out   = s;
    can_pool = (exist(s, 'file') ~= 0) || (exist(s, 'builtin') ~= 0);
    return;
end

tok = regexp(s, '^@\(([^)]*)\)\s*([A-Za-z]\w*)\s*\(([^)]*)\)$', 'tokens', 'once');
if numel(tok) == 3
    lhs_args = regexprep(tok{1}, '\s+', '');
    rhs_args = regexprep(tok{3}, '\s+', '');
    if strcmp(lhs_args, rhs_args)
        fn_t = tok{2};
        if (exist(fn_t, 'file') ~= 0) || (exist(fn_t, 'builtin') ~= 0)
            fh_out   = fn_t;
            can_pool = true;
        else
            fh_out   = fh_in;
            can_pool = false;
        end
        return;
    end
end

open_p  = find(s == '(', 1, 'first');
close_p = find(s == ')', 1, 'first');
if isempty(open_p) || isempty(close_p) || close_p <= open_p
    fh_out   = fh_in;
    can_pool = false;
    return;
end

if close_p == open_p + 1
    formal_args = {};
else
    formal_args = cellfun(@strtrim, strsplit(s(open_p+1:close_p-1), ','), 'UniformOutput', false);
end
head_str = s(1:close_p);
body_str = s(close_p+1:end);

finfo = functions(fh_in);
ws_structs = {};
if isfield(finfo, 'workspace') && ~isempty(finfo.workspace)
    if iscell(finfo.workspace)
        for k = 1:numel(finfo.workspace)
            if isstruct(finfo.workspace{k})
                ws_structs{end+1} = finfo.workspace{k}; %#ok<AGROW>
            end
        end
    elseif isstruct(finfo.workspace)
        for k = 1:numel(finfo.workspace)
            ws_structs{end+1} = finfo.workspace(k); %#ok<AGROW>
        end
    end
end

[id_starts, id_ends] = regexp(body_str, '[A-Za-z]\w*', 'start', 'end');
if isempty(id_starts)
    fh_out   = s;
    can_pool = true;
    return;
end

out_parts = {};
cursor = 1;
for m = 1:numel(id_starts)
    i0 = id_starts(m);
    i1 = id_ends(m);
    if i0 > 1
        prev_c = body_str(i0 - 1);
        if prev_c == '.' || prev_c == '_' || (prev_c >= '0' && prev_c <= '9')
            continue;
        end
    end
    id_nm = body_str(i0:i1);
    if any(strcmp(id_nm, formal_args)) || iskeyword(id_nm)
        continue;
    end
    found_ws = false;
    ws_val   = [];
    for w = 1:numel(ws_structs)
        if isfield(ws_structs{w}, id_nm)
            found_ws = true;
            ws_val   = ws_structs{w}.(id_nm);
            break;
        end
    end
    if found_ws
        if (isnumeric(ws_val) || islogical(ws_val)) && isscalar(ws_val) && isreal(ws_val) && isfinite(ws_val)
            out_parts{end+1} = body_str(cursor:i0-1); %#ok<AGROW>
            out_parts{end+1} = sprintf('(%.17g)', double(ws_val)); %#ok<AGROW>
            cursor = i1 + 1;
        else
            fh_out   = fh_in;
            can_pool = false;
            return;
        end
    elseif (exist(id_nm, 'builtin') == 0) && (exist(id_nm, 'file') == 0)
        % Unresolvable file-local subfunction: keep handle in-process rather than crashing worker
        fh_out   = fh_in;
        can_pool = false;
        return;
    end
end
out_parts{end+1} = body_str(cursor:end);
fh_out   = [head_str, [out_parts{:}]];
can_pool = true;

end
