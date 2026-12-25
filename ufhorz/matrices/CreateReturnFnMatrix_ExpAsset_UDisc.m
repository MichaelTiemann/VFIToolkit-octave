function Fmatrix = CreateReturnFnMatrix_ExpAsset_UDisc(ReturnFn, n_d, n_a1, n_a2, n_bothz, n_e, d_gridvals, a1prime_gridvals, a1_gridvals, a2_gridvals, bothz_gridvals, e_gridvals, ReturnFnParamsVec, Level, AllowSingleton)
if nargin < 15 || isempty(AllowSingleton); AllowSingleton = false; end

ReturnFnParamsCell = num2cell(ReturnFnParamsVec)';
GridParamsCell = {};

N_d     = max(size(d_gridvals, 1), 1);
N_a1p   = max(size(a1prime_gridvals, 1), 1);
N_a1    = max(size(a1_gridvals, 1), 1);
N_a2    = max(size(a2_gridvals, 1), 1);
N_bothz = max(size(bothz_gridvals, 1), 1);
N_e     = max(size(e_gridvals, 1), 1);

% Avoid leading unit dimension (Dim 1 == 1) for GPU warp coalescing when N_d <= 1
lead_shift = double((sum(n_d) == 0 || N_d <= 1) && sum(n_a1) > 0);
if sum(n_d) > 0
    for i = 1:size(d_gridvals, 2)
        GridParamsCell{end+1} = d_gridvals(:, i);
    end
end

% Next-period and current-period standard endogenous states (a1', a1)
if sum(n_a1) > 0
    for i = 1:size(a1prime_gridvals, 2)
        GridParamsCell{end+1} = shiftdim(a1prime_gridvals(:, i), -(1 - lead_shift));
    end
    for i = 1:size(a1_gridvals, 2)
        GridParamsCell{end+1} = shiftdim(a1_gridvals(:, i), -(2 - lead_shift));
    end
end

% Experience / Risky asset state (a2)
if sum(n_a2) > 0
    for i = 1:size(a2_gridvals, 2)
        GridParamsCell{end+1} = shiftdim(a2_gridvals(:, i), -(3 - lead_shift));
    end
end

% Combined Markov & Semi-Exogenous shocks (bothz)
if sum(n_bothz) > 0
    if size(bothz_gridvals, 1) == 1
        for i = 1:size(bothz_gridvals, 2)
            GridParamsCell{end+1} = bothz_gridvals(1, i);
        end
    else
        for i = 1:size(bothz_gridvals, 2)
            GridParamsCell{end+1} = shiftdim(bothz_gridvals(:, i), -(4 - lead_shift));
        end
    end
end

% i.i.d shocks (e)
if sum(n_e) > 0
    if size(e_gridvals, 1) == 1
        for i = 1:size(e_gridvals, 2)
            GridParamsCell{end+1} = e_gridvals(1, i);
        end
    else
        for i = 1:size(e_gridvals, 2)
            GridParamsCell{end+1} = shiftdim(e_gridvals(:, i), -(5 - lead_shift));
        end
    end
end

if AllowSingleton == 2 && Level == 1
    Fmatrix = ReturnFn(GridParamsCell{:}, ReturnFnParamsCell{:});
    if lead_shift == 1
        Fmatrix = reshape(Fmatrix, [1, size(Fmatrix)]);
    end
    return;
elseif AllowSingleton && Level == 1
    [Fmatrix, was_unexp] = vfi_arrayfun_broadcast(ReturnFn, GridParamsCell{:}, ReturnFnParamsCell{:});
    if was_unexp && lead_shift == 1
        Fmatrix = reshape(Fmatrix, [1, size(Fmatrix)]);
    elseif ~was_unexp
        N_d_eff   = 1; if sum(n_d) > 0;   N_d_eff   = N_d;   end
        N_a1p_eff = 1; if sum(n_a1) > 0;  N_a1p_eff = N_a1p; end
        N_a1_eff  = 1; if sum(n_a1) > 0;  N_a1_eff  = N_a1;  end
        N_a2_eff  = 1; if sum(n_a2) > 0;  N_a2_eff  = N_a2;  end
        Fmatrix = reshape(Fmatrix, [N_d_eff, N_a1p_eff, N_a1_eff, N_a2_eff, N_bothz, N_e]);
    end
    return;
end

Fmatrix = vfi_arrayfun(ReturnFn, GridParamsCell{:}, ReturnFnParamsCell{:});

if Level == 1
    Fmatrix = reshape(Fmatrix, [N_d, N_a1p, N_a1, N_a2, N_bothz, N_e]);
else
    Fmatrix = reshape(Fmatrix, [N_d * N_a1p, N_a1 * N_a2, N_bothz, N_e]);
end

end
