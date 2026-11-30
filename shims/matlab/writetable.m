function writetable(T, filename, varargin)
% WRITETABLE Fallback MATLAB-compatible CSV/delimited writer for GNU Octave.
%   Used automatically on Octave installations whose octave-datatypes package
%   (< 1.3.0, e.g. Ubuntu apt packages) defines classdef table without a
%   @table/writetable method. When @table/writetable exists (datatypes >= 1.3),
%   class-method dispatch takes precedence automatically.

if isstruct(T)
    T = vfi_restore_tables(T);
end

write_row_names = false;
write_var_names = true;
delim = ',';

k = 1;
while k <= numel(varargin)
    key = lower(char(varargin{k}));
    val = varargin{k + 1};
    switch key
        case 'writerownames'
            write_row_names = logical(val);
        case 'writevariablenames'
            write_var_names = logical(val);
        case 'delimiter'
            delim = char(val);
    end
    k = k + 2;
end

filename = char(filename);
[fid, msg] = fopen(filename, 'w');
if fid < 0
    error('writetable: cannot open %s for writing (%s)', filename, msg);
end
cleanup_fid = onCleanup(@() fclose(fid));

var_names = T.Properties.VariableNames;
row_names = {};
if write_row_names && ~isempty(T.Properties.RowNames)
    row_names = T.Properties.RowNames;
end

n_rows = height(T);
n_cols = numel(var_names);

if write_var_names
    hdr = cell(1, n_cols + double(~isempty(row_names)));
    offset = 0;
    if ~isempty(row_names)
        dim_lbl = 'Row';
        if isfield(T.Properties, 'DimensionNames') && ~isempty(T.Properties.DimensionNames)
            dim_lbl = char(T.Properties.DimensionNames{1});
        end
        hdr{1} = fmt_csv_cell(dim_lbl, delim);
        offset = 1;
    end
    for c = 1:n_cols
        hdr{c + offset} = fmt_csv_cell(var_names{c}, delim);
    end
    fprintf(fid, '%s\n', strjoin(hdr, delim));
end

cols = cell(1, n_cols);
for c = 1:n_cols
    cols{c} = T.(var_names{c});
end

has_rn = ~isempty(row_names);
row_buf = cell(1, n_cols + double(has_rn));
for r = 1:n_rows
    offset = 0;
    if has_rn
        row_buf{1} = fmt_csv_cell(row_names{r}, delim);
        offset = 1;
    end
    for c = 1:n_cols
        col = cols{c};
        if iscell(col)
            val = col{r, 1};
        elseif ischar(col)
            val = strtrim(col(r, :));
        else
            val = col(r, :);
        end
        row_buf{c + offset} = fmt_csv_cell(val, delim);
    end
    fprintf(fid, '%s\n', strjoin(row_buf, delim));
end
end

function s = fmt_csv_cell(v, delim)
if isnumeric(v)
    if isempty(v)
        s = '';
    elseif isscalar(v)
        if isnan(v)
            s = 'NaN';
        elseif isinf(v)
            if v > 0, s = 'Inf'; else, s = '-Inf'; end
        else
            s = sprintf('%.15g', double(v));
        end
    else
        parts = arrayfun(@(x) sprintf('%.15g', double(x)), v(:)', 'UniformOutput', false);
        s = strjoin(parts, delim);
    end
elseif islogical(v)
    s = sprintf('%d', double(v(1)));
else
    s = char(v);
    if ~isempty(strfind(s, '"')) || ~isempty(strfind(s, delim)) || ~isempty(strfind(s, sprintf('\n'))) || ~isempty(strfind(s, sprintf('\r')))
        s = ['"', strrep(s, '"', '""'), '"'];
    end
end


end
