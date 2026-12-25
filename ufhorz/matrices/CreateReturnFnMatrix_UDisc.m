function Fmatrix = CreateReturnFnMatrix_UDisc(ReturnFn, n_d, n_a, n_bothz, n_e, d_gridvals, a_grid, bothz_grid, e_grid, ReturnFnParamsVec, Refine, AllowSingleton)
if nargin < 11 || isempty(Refine); Refine = 0; end
if nargin < 12 || isempty(AllowSingleton); AllowSingleton = false; end
ReturnFnParamsCell = num2cell(ReturnFnParamsVec)';
GridParamsCell = {};

l_a = length(n_a);
N_a = max(prod(n_a), 1);
N_d = size(d_gridvals, 1);
N_bothz = size(bothz_grid, 1); if N_bothz == 0; N_bothz = 1; end
N_e = size(e_grid, 1); if N_e == 0; N_e = 1; end

% Avoid leading unit dimension (Dim 1 == 1) for GPU warp coalescing when N_d <= 1
lead_shift = double((sum(n_d) == 0 || N_d <= 1) && sum(n_a) > 0);
if sum(n_d) > 0
    for i = 1:size(d_gridvals, 2); GridParamsCell{end+1} = d_gridvals(:, i); end
end

% Future Endogenous States (a')
a_cum = 0;
for i = 1:l_a
    n_ai = n_a(i);
    idx_range = (a_cum + 1):(a_cum + n_ai);
    GridParamsCell{end+1} = shiftdim(a_grid(idx_range), -(i - lead_shift));
    a_cum = a_cum + n_ai;
end

% Current Endogenous States (a)
a_cum = 0;
for i = 1:l_a
    n_ai = n_a(i);
    idx_range = (a_cum + 1):(a_cum + n_ai);
    GridParamsCell{end+1} = shiftdim(a_grid(idx_range), -(l_a + i - lead_shift));
    a_cum = a_cum + n_ai;
end

% Markov Shocks (bothz)
if sum(n_bothz) > 0
    for i = 1:size(bothz_grid, 2); GridParamsCell{end+1} = shiftdim(bothz_grid(:, i), -(2*l_a + 1 - lead_shift)); end
end

% IID Shocks (e)
if sum(n_e) > 0
    for i = 1:size(e_grid, 2); GridParamsCell{end+1} = shiftdim(e_grid(:, i), -(2*l_a + 2 - lead_shift)); end
end

if AllowSingleton
    [Fmatrix, was_unexp] = vfi_arrayfun_broadcast(ReturnFn, GridParamsCell{:}, ReturnFnParamsCell{:});
    if was_unexp && lead_shift == 1
        Fmatrix = reshape(Fmatrix, [1, size(Fmatrix)]);
    elseif ~was_unexp
        N_d_eff = 1;
        if sum(n_d) > 0; N_d_eff = max(N_d, 1); end
        Fmatrix = reshape(Fmatrix, [N_d_eff, n_a(:)', n_a(:)', N_bothz, N_e]);
    end
    return;
end

Fmatrix = vfi_arrayfun(ReturnFn, GridParamsCell{:}, ReturnFnParamsCell{:});

% Reshape output array
if sum(n_d) == 0
    Fmatrix = reshape(Fmatrix, [N_a, N_a, N_bothz, N_e]);
else
    if Refine == 1
        Fmatrix = reshape(Fmatrix, [N_d, N_a, N_a, N_bothz, N_e]);
    else
        Fmatrix = reshape(Fmatrix, [N_d * N_a, N_a, N_bothz, N_e]);
    end
end


end
