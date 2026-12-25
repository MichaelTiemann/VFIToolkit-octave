function [V, Policy, Valt, Policyalt] = ValueFnIter_UFHorz_ExpAsset_raw(n_d, n_a, n_z, N_j, d_gridvals, a_grid, z_gridvals_J, pi_z_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, vfoptions)

% --- 1. Universal Setup ---
[Dims, Grids] = Setup_UFHorz(n_d, n_a, n_z, N_j, d_gridvals, z_gridvals_J, vfoptions, Parameters);

N_a1 = Dims.N_a1; N_a2 = Dims.N_a2; N_a = Dims.N_a;
N_bothz = Dims.N_bothz; N_e = Dims.N_e; N_z = Dims.N_z; N_semiz = Dims.N_semiz;
N_d1 = Dims.N_d1; N_d2 = Dims.N_d2; N_d_inner = Dims.N_d_inner; N_d_outer = Dims.N_d_outer;
has_z = Dims.has_z; has_semiz = Dims.has_semiz; has_e = Dims.has_e; has_bothz = Dims.has_bothz;
n_a1 = Dims.n_a1; n_a2 = Dims.n_a2; n_e = Dims.n_e; n_semiz = Dims.n_semiz; n_d2 = Dims.n_d2;

N_z_iter = Dims.N_z_iter; N_z_slice = Dims.N_z_slice; z_mode = Dims.z_mode; spec_n_bz = Dims.spec_n_bz;
N_e_iter = Dims.N_e_iter; N_e_slice = Dims.N_e_slice; e_mode = Dims.e_mode; spec_n_e  = Dims.spec_n_e;

qh_mode = Dims.qh_mode;
beta0   = Dims.beta0;
ez_flag = Dims.ez_flag;

a1_gridvals = Grids.a1_gridvals;
a2_gridvals = Grids.a2_gridvals;
d2_gridvals = Grids.d2_gridvals;
aprimeFnParamNames = Dims.aprimeFnParamNames;
N_e_interp    = Dims.N_e_interp;
N_e_SL_interp = min(N_e_slice, N_e_interp);

if isempty(ReturnFnParamNames)
    ReturnFnParamNames = ReturnFnParamNamesFn(ReturnFn, n_d, n_a, n_z, N_j, vfoptions, Parameters);
end

% Note that we wrap gpuArray around zeros(...) because zeros(..., 'gpuArray') is hijacked by MATLAB's JIT
if qh_mode == 1
    vfopt_exp = vfoptions; vfopt_exp.exoticpreferences = 'None';
    [Valt, Policyalt] = ValueFnIter_UFHorz_ExpAsset_raw(n_d, n_a, n_z, N_j, d_gridvals, a_grid, z_gridvals_J, pi_z_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, vfopt_exp);
elseif qh_mode == 2
    Valt = vfi_gpu(zeros(N_a, N_bothz, N_e, N_j));
    Policyalt = [];
else
    Valt = [];
    Policyalt = [];
end

% --- 2. Preallocate Outputs & Persistent Worker Context (ONCE per VFI solve!) ---
V      = vfi_gpu(zeros(N_a, N_bothz, N_e, N_j));
Policy = vfi_gpu(zeros(1, N_a, N_bothz, N_e, N_j));

pool_st = struct('active', false, 'ncores', 0, 'ram_dir', '');
if exist('OCTAVE_VERSION', 'builtin') ~= 0 && exist('vfi_pool', 'file') ~= 0 ...
        && (~isfield(vfoptions, 'in_worker') || ~vfoptions.in_worker)
    pool_st = vfi_pool('status');
end
has_pi_az      = isfield(vfoptions, 'pi_semiz_az') && ~isempty(vfoptions.pi_semiz_az);
is_vec_ret     = vfi_is_vectorized_fn(ReturnFn, ~isa(V, 'gpuArray'));
[unwrapped_fh, can_pool_fn] = vfi_unwrap_fn_for_worker(ReturnFn);
use_pool       = pool_st.active && pool_st.ncores > 1 && can_pool_fn && (N_a1 * N_bothz > 1) && ~ez_flag && qh_mode == 0 && e_mode == 0;
use_cpu_tile   = ~use_pool && (exist('OCTAVE_VERSION', 'builtin') ~= 0) && ~isa(V, 'gpuArray') && is_vec_ret && ~ez_flag && qh_mode == 0 && e_mode == 0 && (Dims.slice_elems_1z > 4194304);
use_compact_ev  = ~ez_flag && (qh_mode ~= 2);
keep_ev_compact = use_pool || use_cpu_tile;
allow_singleton_mode = 1;
if is_vec_ret && isa(ReturnFn, 'function_handle')
    if isa(V, 'gpuArray')
        persistent cached_exp_gpu_cap
        if isempty(cached_exp_gpu_cap)
            g_dev_exp = gpuDevice();
            cached_exp_gpu_cap = min(8.5e8, floor(0.85 * double(g_dev_exp.TotalMemory) / 32.0));
        end
        if (Dims.slice_elems_1z * double(Dims.N_z_slice)) <= cached_exp_gpu_cap
            allow_singleton_mode = 2;
        end
    else
        allow_singleton_mode = 2;
    end
end
clear_per_slice = (Dims.slice_elems_1z * double(Dims.N_z_slice)) > 2.5e8;
use_cpu_bz_scalar = (z_mode == 2) && has_bothz && (sum(n_a2) > 0 || sum(n_a1) > 0);
if use_cpu_bz_scalar
    bothz_cpu_J = gather(Grids.bothz_gridvals_J);
end

if use_pool || use_cpu_tile
    spec_bz_one = ones(1, length(Dims.n_bothz));
    if ~has_bothz; spec_bz_one = 0; end

    S_ctx = struct();
    S_ctx.ReturnFn_fh  = unwrapped_fh;
    S_ctx.is_vec       = is_vec_ret;
    S_ctx.vec_names    = vfi_vectorized_registry('get');
    S_ctx.special_n_d  = Dims.special_n_d;
    S_ctx.n_a1         = n_a1;
    S_ctx.n_a2         = n_a2;
    S_ctx.spec_bz_one  = spec_bz_one;
    S_ctx.spec_n_e     = Dims.special_n_e;
    S_ctx.d12_gridvals = gather(Grids.d12_gridvals);
    S_ctx.a1_gridvals  = gather(a1_gridvals);
    S_ctx.a2_gridvals  = gather(a2_gridvals);
    S_ctx.N_d1         = max(1, N_d1);
    S_ctx.N_d2         = max(1, N_d2);
    S_ctx.N_d_inner    = N_d_inner;
    S_ctx.N_d_outer    = N_d_outer;
    S_ctx.N_a1         = N_a1;
    S_ctx.N_a2         = N_a2;
    S_ctx.N_e          = N_e;
    if use_pool
        persistent next_ctx_seq
        if isempty(next_ctx_seq); next_ctx_seq = 0; end
        next_ctx_seq = next_ctx_seq + 1;
        ctx_id   = double(getpid()) * 1e6 + next_ctx_seq + rem(now() * 1e8, 1e5);
        ctx_file = sprintf('%s/vfi_ufhorz_exp_ctx.bin', pool_st.ram_dir);
        save('-binary', ctx_file, '-struct', 'S_ctx');
    end
end

if qh_mode == 2
    a2_ind_SL        = reshape(floor(vfi_gpu(0:1:N_a-1) / N_a1), [1, N_a, 1, 1]);
    bz_ind_SL_full   = reshape(vfi_gpu(0:1:N_z_slice-1),         [1, 1, N_z_slice, 1]);
    e_ind_SL         = reshape(vfi_gpu(0:1:N_e_SL_interp-1),     [1, 1, 1, N_e_SL_interp]);
    ev_soph_off_full = (N_d_inner * N_a1) * a2_ind_SL + (N_d_inner * N_a1 * N_a2) * bz_ind_SL_full + (N_d_inner * N_a1 * N_a2 * N_bothz) * e_ind_SL;
end

if N_d_outer > 1
    V_fordouter = vfi_gpu(zeros(N_a, N_bothz, N_e, N_d_outer));
    P_fordouter = vfi_gpu(zeros(N_a, N_bothz, N_e, N_d_outer));
    if qh_mode == 2
        Valt_fordouter = vfi_gpu(zeros(N_a, N_bothz, N_e, N_d_outer));
    end
end

% --- 3. Backward Induction Loop ---
for j = N_j:-1:1
    if vfoptions.verbose == 1; fprintf('Finite horizon: %i of %i \n', j, N_j); end

    if j == N_j
        if isfield(vfoptions, 'V_Jplus1')
            V_next = reshape(vfoptions.V_Jplus1, [N_a, N_bothz, N_e]);
        else
            V_next = [];
        end
    else
        if qh_mode > 0
            V_next = Valt(:, :, :, j+1);
        else
            V_next = V(:, :, :, j+1);
        end
    end
    has_cont = ~isempty(V_next);

    ReturnFnParamsVec = CreateVectorFromParams(Parameters, ReturnFnParamNames, j);
    df = prod(CreateVectorFromParams(Parameters, DiscountFactorParamNames, j));

    if ez_flag
        if Dims.EZoneminusbeta == 1;     ezc1_j = 1 - df;
        elseif Dims.EZoneminusbeta == 2; ezc1_j = 1 - Dims.sj(j) * df;
        else;                            ezc1_j = Dims.ezc1; end
        if Dims.warmglow
            WGParamsVec = CreateVectorFromParams(Parameters, Dims.WarmGlowParamNames, j);
            WGraw = CreateWarmGlowFnMatrix_Case1_Disc_Par2(vfoptions.WarmGlowBequestsFn, n_a, a_grid, WGParamsVec);
            WG_j  = WGraw(:);
            WG_j(isfinite(WGraw)) = (Dims.ezc4 * WGraw(isfinite(WGraw))).^Dims.ezc5(j);
            WG_j(WGraw == 0) = 0;
        else
            WG_j = [];
        end
        has_ev_term = has_cont || Dims.warmglow;
    else
        WG_j = [];
        has_ev_term = has_cont;
    end

    if has_ev_term
        if has_cont
            if ez_flag
                V_trans = V_next;
                V_trans(isfinite(V_next)) = (Dims.ezc4 * V_next(isfinite(V_next))).^Dims.ezc5(j);
                V_trans(V_next == 0) = 0;
            else
                V_trans = V_next;
            end
            if has_e
                EVpre = sum(V_trans .* reshape(vfoptions.pi_e_J(:, j+1), [1, 1, N_e]), 3);
            else
                EVpre = V_trans;
            end
            EVpre_flat = reshape(EVpre, [N_a1 * N_a2, N_bothz]);
        else
            EVpre_flat = [];
        end

        aprimeFnParamsVec = CreateVectorFromParams(Parameters, aprimeFnParamNames, j);
        if Dims.exp_flag == 3 || Dims.exp_flag == 4
            [a2primeIndex, a2primeProbs] = CreateExperienceAssetFnMatrix_UDisc(vfoptions.aprimeFn, n_d2, n_a2, d2_gridvals, vfoptions.a2_grid, aprimeFnParamsVec, 2, n_z, z_gridvals_J(:,:,j), n_e, get_grid_slice_local(vfoptions.e_gridvals_J, 'all', j, has_e));
        elseif Dims.exp_flag == 2
            [a2primeIndex, a2primeProbs] = CreateExperienceAssetFnMatrix_UDisc(vfoptions.aprimeFn, n_d2, n_a2, d2_gridvals, vfoptions.a2_grid, aprimeFnParamsVec, 2, n_z, z_gridvals_J(:,:,j));
        elseif Dims.exp_flag == 5
            [a2primeIndex, a2primeProbs] = CreateExperienceAssetFnMatrix_UDisc(vfoptions.aprimeFn, n_d2, n_a2, d2_gridvals, vfoptions.a2_grid, aprimeFnParamsVec, 2, n_semiz, get_grid_slice_local(vfoptions.semiz_gridvals_J, 'all', j, has_semiz));
        elseif Dims.exp_flag == 6
            [a2primeIndex, a2primeProbs] = CreateExperienceAssetFnMatrix_UDisc(vfoptions.aprimeFn, n_d2, n_a2, d2_gridvals, vfoptions.a2_grid, aprimeFnParamsVec, 2, vfoptions.n_u, Grids.u_gridvals);
        else
            [a2primeIndex, a2primeProbs] = CreateExperienceAssetFnMatrix_UDisc(vfoptions.aprimeFn, n_d2, n_a2, d2_gridvals, vfoptions.a2_grid, aprimeFnParamsVec, 2);
        end
        ExpAsset_J.a2primeIndex = a2primeIndex;
        ExpAsset_J.a2primeProbs = a2primeProbs;
    end

    for d_outer_c = 1:N_d_outer
        if N_d_outer > 1
            d_val = reshape(Grids.d12_gridvals(:, d_outer_c, :), [N_d_inner, size(Grids.d12_gridvals, 3)]);
        else
            d_val = Grids.d12_gridvals;
        end

        if has_ev_term
            if has_cont && has_bothz && has_pi_az && ~ez_flag && (Dims.exp_flag == 0 || Dims.exp_flag == 1) && length(n_a2) == 1
                j_pz = min(j, size(pi_z_J, 3));
                j_ps = min(j, size(vfoptions.pi_semiz_az, 6));
                d_ps = min(d_outer_c, size(vfoptions.pi_semiz_az, 5));
                DiscountedEV = precalc_ev_az_exp_local(EVpre_flat, df, pi_z_J(:, :, j_pz), ...
                    vfoptions.pi_semiz_az(:, :, :, :, d_ps, j_ps), ExpAsset_J, Dims, keep_ev_compact);
            else
                if has_cont && has_bothz
                    if has_semiz
                        if Dims.has_z
                            pi_bz = kron(pi_z_J(:,:,min(j, size(pi_z_J,3))), vfoptions.pi_semiz_J(:,:,d_outer_c,min(j, size(vfoptions.pi_semiz_J,4))));
                        else
                            pi_bz = vfoptions.pi_semiz_J(:,:,d_outer_c,min(j, size(vfoptions.pi_semiz_J,4)));
                        end
                    else
                        pi_bz = pi_z_J(:,:,min(j, size(pi_z_J,3)));
                    end
                else
                    pi_bz = 1;
                end
                DiscountedEV = precalc_ev_local(EVpre_flat, df, pi_bz, N_e_interp, ExpAsset_J, Dims, vfoptions, j, WG_j, keep_ev_compact);
            end
        end

        % --- GNU OCTAVE PERSISTENT WORKER POOL & CPU L2/L3 CACHE-TILED FAST-PATH ---
        if use_pool || use_cpu_tile
            bz_all  = get_grid_slice_local(Grids.bothz_gridvals_J, 'all', j, has_bothz);
            e_val   = get_grid_slice_local(vfoptions.e_gridvals_J, 'all', j, has_e);
            N_total = N_a1 * max(1, N_bothz);
            if use_pool
                n_work = min(pool_st.ncores, N_total);
                edges  = round(linspace(0, N_total, n_work + 1));
                w_args = cell(1, n_work);
                for w = 1:n_work
                    col_start = edges(w) + 1;
                    col_end   = edges(w + 1);
                    z1 = floor((col_start - 1) / N_a1) + 1;
                    z2 = floor((col_end   - 1) / N_a1) + 1;
                    if has_cont
                        ev_sub = DiscountedEV(:, :, :, :, z1:z2, :);
                    else
                        ev_sub = [];
                    end
                    w_args{w} = {ctx_file, ctx_id, d_outer_c, col_start, col_end, ...
                        bz_all, e_val, ReturnFnParamsVec, has_cont, beta0, ev_sub, z1 - 1};
                end
                w_res = vfi_dispatch_chunks('ufhorz_expasset_chunk_worker', w_args, pool_st.ram_dir, 2);
                v_cat = reshape(cat(2, w_res{:, 1}), [N_a2, N_a1, N_bothz, N_e]);
                p_cat = reshape(cat(2, w_res{:, 2}), [N_a2, N_a1, N_bothz, N_e]);
            else
                if has_cont; ev_sub = DiscountedEV; else; ev_sub = []; end
                [v_c, p_c] = ufhorz_expasset_chunk_worker(S_ctx, 0, d_outer_c, 1, N_total, ...
                    bz_all, e_val, ReturnFnParamsVec, has_cont, beta0, ev_sub, 0);
                v_cat = reshape(v_c, [N_a2, N_a1, N_bothz, N_e]);
                p_cat = reshape(p_c, [N_a2, N_a1, N_bothz, N_e]);
            end
            v_all = reshape(permute(v_cat, [2, 1, 3, 4]), [N_a, N_bothz, N_e]);
            p_all = reshape(permute(p_cat, [2, 1, 3, 4]), [1, N_a, N_bothz, N_e]);

            if N_d_outer == 1
                V(:, :, :, j)         = v_all;
                Policy(1, :, :, :, j) = p_all;
            else
                d_in_idx = rem(p_all - 1, N_d_inner) + 1;
                a1p_idx  = ceil(p_all / N_d_inner);
                linear_p = d_in_idx + N_d_inner * (d_outer_c - 1) + (N_d_inner * N_d_outer) * (a1p_idx - 1);
                V_fordouter(:, :, :, d_outer_c) = v_all;
                P_fordouter(:, :, :, d_outer_c) = reshape(linear_p, [N_a, N_bothz, N_e]);
            end
            continue;
        end

        N_d1_eff = max(1, N_d1);
        N_d2_eff = max(1, N_d2);

        for z_c = 1:N_z_iter
            if z_mode == 0
                z_idx = 1:N_bothz;
                bz_val = get_grid_slice_local(Grids.bothz_gridvals_J, 'all', j, has_bothz);
            elseif z_mode == 1
                z_idx = (z_c-1)*N_semiz + (1:N_semiz);
                bz_val = get_grid_slice_local(Grids.bothz_gridvals_J, z_idx, j, has_bothz);
            elseif z_mode == 3
                z_start = (z_c - 1) * Dims.z_batch_size + 1;
                z_end   = min(N_bothz, z_c * Dims.z_batch_size);
                z_idx   = z_start:z_end;
                bz_val  = get_grid_slice_local(Grids.bothz_gridvals_J, z_idx, j, has_bothz);
            else
                z_idx = z_c;
                if use_cpu_bz_scalar
                    bz_val = bothz_cpu_J(z_c, :, min(j, size(bothz_cpu_J, 3)));
                else
                    bz_val = get_grid_slice_local(Grids.bothz_gridvals_J, z_c, j, has_bothz);
                end
            end
            N_z_slice = numel(z_idx);
            if qh_mode == 2
                ev_soph_off = ev_soph_off_full(:, :, 1:N_z_slice, :);
            end

            for e_c = 1:N_e_iter
                if e_mode == 0
                    e_idx = 1:N_e;
                    e_val = get_grid_slice_local(vfoptions.e_gridvals_J, 'all', j, has_e);
                    e_ev_idx = 1:N_e_interp;
                else
                    e_idx = e_c;
                    e_val = get_grid_slice_local(vfoptions.e_gridvals_J, e_c, j, has_e);
                    e_ev_idx = min(e_c, N_e_interp);
                end

                if use_compact_ev
                    % Warp-coalesced leading [N_d_inner * N_a1] implicit-broadcast path (zero leading unit/sub-warp dims)
                    RM = CreateReturnFnMatrix_ExpAsset_UDisc(ReturnFn, Dims.special_n_d, n_a1, n_a2, spec_n_bz, spec_n_e, d_val, a1_gridvals, a1_gridvals, a2_gridvals, bz_val, e_val, ReturnFnParamsVec, 1, allow_singleton_mode);
                    rm_sz = ones(1, 6);
                    raw_sz = size(RM);
                    rm_sz(1:min(6, numel(raw_sz))) = raw_sz(1:min(6, numel(raw_sz)));

                    if (rm_sz(1) == N_d_inner) && (rm_sz(2) == N_a1)
                        RM = reshape(RM, [N_d_inner * N_a1, rm_sz(3), rm_sz(4), rm_sz(5), rm_sz(6)]);
                        if has_cont
                            if z_mode == 0 && (e_mode == 0 || N_e_interp == 1)
                                EV_slice = reshape(DiscountedEV, [N_d_inner * N_a1, 1, N_a2, N_z_slice, N_e_interp]);
                            else
                                EV_slice = reshape(DiscountedEV(:, :, :, :, z_idx, e_ev_idx), [N_d_inner * N_a1, 1, N_a2, N_z_slice, numel(e_ev_idx)]);
                            end
                            if beta0 == 1
                                entireRHS = RM + EV_slice;
                            else
                                entireRHS = RM + beta0 * EV_slice;
                            end
                            if clear_per_slice; clear RM EV_slice; end
                        else
                            entireRHS = RM;
                            if clear_per_slice; clear RM; end
                        end
                        rhs_sz = ones(1, 5);
                        raw_rhs_sz = size(entireRHS);
                        rhs_sz(1:min(5, numel(raw_rhs_sz))) = raw_rhs_sz(1:min(5, numel(raw_rhs_sz)));
                        [v_tmp, p_tmp] = max(entireRHS, [], 1);
                        if clear_per_slice; clear entireRHS; end
                        if (rhs_sz(2) ~= N_a1) || (rhs_sz(3) ~= N_a2) || (rhs_sz(4) ~= N_z_slice) || (rhs_sz(5) ~= N_e_slice)
                            z_pad = vfi_gpu(zeros(1, N_a1, N_a2, N_z_slice, N_e_slice));
                            v_tmp = v_tmp + z_pad;
                            p_tmp = p_tmp + z_pad;
                        end
                    else
                        RM = reshape(RM, [rm_sz(1), rm_sz(2), rm_sz(3), rm_sz(4), rm_sz(5), rm_sz(6)]);
                        if has_cont
                            if z_mode == 0 && (e_mode == 0 || N_e_interp == 1)
                                EV_slice = DiscountedEV;
                            else
                                EV_slice = DiscountedEV(:, :, :, :, z_idx, e_ev_idx);
                            end
                            entireRHS = RM + beta0 * EV_slice;
                            clear RM EV_slice;
                        else
                            entireRHS = RM;
                            clear RM;
                        end
                        rhs_sz = ones(1, 6);
                        raw_rhs_sz = size(entireRHS);
                        rhs_sz(1:min(6, numel(raw_rhs_sz))) = raw_rhs_sz(1:min(6, numel(raw_rhs_sz)));
                        [v_tmp, p_tmp] = max(reshape(entireRHS, [rhs_sz(1) * rhs_sz(2), rhs_sz(3), rhs_sz(4), rhs_sz(5), rhs_sz(6)]), [], 1);
                        clear entireRHS;
                        if (rhs_sz(1) ~= N_d_inner) || (rhs_sz(2) ~= N_a1)
                            c1    = rem(p_tmp - 1, rhs_sz(1)) + 1;
                            c2    = floor((p_tmp - 1) / rhs_sz(1)) + 1;
                            p_tmp = c1 + N_d_inner * (c2 - 1);
                        end
                        if (rhs_sz(3) ~= N_a1) || (rhs_sz(4) ~= N_a2) || (rhs_sz(5) ~= N_z_slice) || (rhs_sz(6) ~= N_e_slice)
                            z_pad = vfi_gpu(zeros(1, N_a1, N_a2, N_z_slice, N_e_slice));
                            v_tmp = v_tmp + z_pad;
                            p_tmp = p_tmp + z_pad;
                        end
                    end
                    v_tmp = reshape(v_tmp, [1, N_a, N_z_slice, N_e_slice]);
                    p_tmp = reshape(p_tmp, [1, N_a, N_z_slice, N_e_slice]);
                else
                    RM = CreateReturnFnMatrix_ExpAsset_UDisc(ReturnFn, Dims.special_n_d, n_a1, n_a2, spec_n_bz, spec_n_e, d_val, a1_gridvals, a1_gridvals, a2_gridvals, bz_val, e_val, ReturnFnParamsVec, 1, false);
                    RM = reshape(RM, [N_d_inner, N_a1, N_a1, N_a2, N_z_slice, N_e_slice]);

                    if ez_flag
                        becareful = isfinite(RM) & (RM ~= 0);
                        if has_ev_term
                            temp2 = RM;
                            temp2(becareful) = RM(becareful).^Dims.ezc2(j);
                            temp2(RM == 0) = -Inf;
                            if z_mode == 0 && (e_mode == 0 || N_e_interp == 1)
                                EV_slice = DiscountedEV;
                            else
                                EV_slice = DiscountedEV(:, :, :, :, z_idx, e_ev_idx);
                            end
                            entireRHS = ezc1_j * temp2 + beta0 * EV_slice;
                            clear temp2 EV_slice;
                            temp5 = isfinite(entireRHS) & (entireRHS ~= 0);
                            entireRHS(temp5) = entireRHS(temp5).^Dims.ezc7(j);
                            entireRHS(entireRHS == 0) = -Inf;
                            ev_flat_offset = (z_idx(1) - 1)*(N_d_inner*N_a1*N_a2) + (e_ev_idx(1) - 1)*(N_d_inner*N_a1*N_a2*N_bothz);
                        else
                            entireRHS = RM;
                            entireRHS(becareful) = (ezc1_j * RM(becareful).^Dims.ezc2(j)).^Dims.ezc7(j);
                            entireRHS(RM == 0) = -Inf;
                        end
                        clear RM;
                    elseif has_cont
                        if z_mode == 0 && (e_mode == 0 || N_e_interp == 1)
                            EV_slice = DiscountedEV;
                        else
                            EV_slice = DiscountedEV(:, :, :, :, z_idx, e_ev_idx);
                        end
                        entireRHS = RM + beta0 * EV_slice;
                        clear RM EV_slice;
                        ev_flat_offset = (z_idx(1) - 1)*(N_d_inner*N_a1*N_a2) + (e_ev_idx(1) - 1)*(N_d_inner*N_a1*N_a2*N_bothz);
                    else
                        entireRHS = RM;
                        clear RM;
                    end

                    [v_tmp, p_tmp] = max(reshape(entireRHS, [N_d_inner * N_a1, N_a, N_z_slice, N_e_slice]), [], 1);
                    clear entireRHS;

                    if qh_mode == 2
                        if has_ev_term
                            ev_chosen = DiscountedEV(p_tmp + ev_soph_off + ev_flat_offset);
                            if ez_flag
                                v_alt = ((v_tmp).^(1/Dims.ezc7(j)) + (1 - beta0) * ev_chosen).^Dims.ezc7(j);
                                v_alt(v_tmp == -Inf) = -Inf;
                            else
                                v_alt = v_tmp + (1 - beta0) * ev_chosen;
                            end
                        else
                            v_alt = v_tmp;
                        end
                    end
                end

                if N_d_outer == 1
                    V(:, z_idx, e_idx, j)         = reshape(v_tmp, [N_a, N_z_slice, N_e_slice]);
                    Policy(1, :, z_idx, e_idx, j) = reshape(p_tmp, [1, N_a, N_z_slice, N_e_slice]);
                    if qh_mode == 2
                        Valt(:, z_idx, e_idx, j) = reshape(v_alt, [N_a, N_z_slice, N_e_slice]);
                    end
                else
                    V_fordouter(:, z_idx, e_idx, d_outer_c) = reshape(v_tmp, [N_a, N_z_slice, N_e_slice]);
                    P_fordouter(:, z_idx, e_idx, d_outer_c) = reshape(p_tmp, [N_a, N_z_slice, N_e_slice]);
                    if qh_mode == 2
                        Valt_fordouter(:, z_idx, e_idx, d_outer_c) = reshape(v_alt, [N_a, N_z_slice, N_e_slice]);
                    end
                end
            end
        end
        if ~clear_per_slice
            clear RM EV_slice entireRHS;
        end
        if N_d_outer > 1
            p_tmp = P_fordouter(:, :, :, d_outer_c);
            P_fordouter(:, :, :, d_outer_c) = p_tmp + N_d_inner * (d_outer_c - 1) ...
                + (N_d_inner * (N_d_outer - 1)) * floor((p_tmp - 1) / N_d_inner);
        end
    end

    if N_d_outer > 1
        [V(:,:,:,j), Policy(:,:,:,:,j), max_d_out] = extract_pol_local(V_fordouter, P_fordouter, N_a, N_bothz, N_e);
        if qh_mode == 2
            lin_idx = vfi_gpu(1:(N_a * N_bothz * N_e))' + (N_a * N_bothz * N_e) * (max_d_out(:) - 1);
            Valt(:,:,:,j) = reshape(Valt_fordouter(lin_idx), [N_a, N_bothz, N_e]);
        end
    end
end

end % <--- MAIN FUNCTION ENDS HERE!

function fh_out = unwrap_passthrough_fn_local(fh_in)
% Extracts 'TargetFn' from pure pass-through @(x,y)TargetFn(x,y) so Octave binary save
% has zero closure overhead and hits the compiled .m symbol table directly.
if ischar(fh_in)
    fh_out = fh_in;
    return;
end
if isa(fh_in, 'function_handle')
    s = strtrim(func2str(fh_in));
    if ~isempty(s) && s(1) ~= '@'
        fh_out = s;
        return;
    elseif ~isempty(s)
        tok = regexp(s, '^@\(([^)]*)\)\s*([A-Za-z]\w*)\s*\(([^)]*)\)$', 'tokens', 'once');
        if numel(tok) == 3
            lhs_args = regexprep(tok{1}, '\s+', '');
            rhs_args = regexprep(tok{3}, '\s+', '');
            if strcmp(lhs_args, rhs_args)
                fh_out = tok{2};
                return;
            end
        end
    end
end
fh_out = fh_in;
end

function DiscountedEV = precalc_ev_local(EVpre_flat, df, pi_bz, N_e_interp, ExpAsset_J, Dims, vfoptions, j, WG_j, keep_compact_d1)
if nargin < 10; keep_compact_d1 = false; end
N_a1 = Dims.N_a1; N_a2 = Dims.N_a2; N_bothz = Dims.N_bothz; N_semiz = Dims.N_semiz;
N_d1 = Dims.N_d1; N_d2 = Dims.N_d2; N_d_inner = Dims.N_d_inner; n_a2 = Dims.n_a2;

a2p_idx_base    = ExpAsset_J.a2primeIndex;
a2p_weight_base = ExpAsset_J.a2primeProbs;

if ~isempty(EVpre_flat)
    EV_val = reshape(EVpre_flat, [N_a1*N_a2, N_bothz]);
    % Fast BLAS DGEMM + native implicit-broadcast linear interpolation (zero repelem/repmat)
    if ~Dims.ez_flag && (Dims.exp_flag == 0 || Dims.exp_flag == 1) && length(n_a2) == 1 && max(size(a2p_idx_base, 3), 1) == 1
        EVinf = (EV_val == -Inf);
        if any(EVinf(:))
            EV_clean = EV_val; EV_clean(EVinf) = 0;
            EV_z = EV_clean * pi_bz';
            EV_z(EVinf * (pi_bz' > 0) > 0) = -Inf;
        else
            EV_z = EV_val * pi_bz';
        end
        N_d_exp  = size(a2p_idx_base, 1);
        N_a2_exp = size(a2p_idx_base, 2);
        a1_row   = reshape(vfi_gpu(1:1:N_a1), [1, N_a1, 1]);
        idx_lo   = a1_row + N_a1 * reshape(a2p_idx_base - 1, [N_d_exp, 1, N_a2_exp]);
        idx_hi   = a1_row + N_a1 * reshape(a2p_idx_base,     [N_d_exp, 1, N_a2_exp]);
        Vlower   = reshape(EV_z(idx_lo(:), :), [N_d_exp, N_a1, N_a2_exp, N_bothz]);
        Vupper   = reshape(EV_z(idx_hi(:), :), [N_d_exp, N_a1, N_a2_exp, N_bothz]);
        prob_w   = reshape(a2p_weight_base,    [N_d_exp, 1,    N_a2_exp, 1]);
        if ~any(isinf(EV_z(:)))
            EV_u = prob_w .* Vlower + (1 - prob_w) .* Vupper;
        else
            c_lo = prob_w .* Vlower;
            c_hi = (1 - prob_w) .* Vupper;
            c_lo(repmat(prob_w == 0, [1, N_a1, 1, N_bothz])) = 0;
            c_hi(repmat(prob_w == 1, [1, N_a1, 1, N_bothz])) = 0;
            EV_u = c_lo + c_hi;
            same_v = (Vlower == Vupper);
            if any(same_v(:)); EV_u(same_v) = Vupper(same_v); end
        end
        EV_raw = reshape(EV_u, [N_d_exp, N_a1, 1, N_a2_exp, N_bothz, N_e_interp]);
    else
        EV_raw = interp_expasset_local(EV_val, a2p_idx_base, a2p_weight_base, pi_bz, N_e_interp, Dims, vfoptions);
    end
else
    EV_raw = [];
end

if ~Dims.ez_flag
    EV_coarse = EV_raw;
    N_d_exp  = size(EV_coarse, 1);
    N_a2_exp = size(EV_coarse, 4);
    if keep_compact_d1
        % Keep unexpanded in N_d1, N_d2 (if 1), and N_a2 (if 1) for 12x smaller IPC & L2 cache residency!
        DiscountedEV = df * reshape(EV_coarse, [1, N_d_exp, N_a1, N_a2_exp, N_bothz, N_e_interp]);
        return;
    end
    if N_d_exp == 1 && N_d2 > 1;   EV_coarse = repmat(EV_coarse, [N_d2, 1, 1, 1, 1, 1]); end
    if N_a2_exp == 1 && N_a2 > 1;  EV_coarse = repmat(EV_coarse, [1, 1, 1, N_a2, 1, 1]); end
    if N_d1 > 1;                   EV_coarse = repelem(EV_coarse, N_d1, 1, 1, 1, 1, 1);  end
    DiscountedEV = df * reshape(EV_coarse, [N_d_inner, N_a1, 1, N_a2, N_bothz, N_e_interp]);
    return;
end

% Epstein-Zin + Warm-Glow
sj_j = Dims.sj(j); ezc6_j = Dims.ezc6(j); ezc8_j = Dims.ezc8(j);
if Dims.warmglow
    WG_val  = repmat(WG_j, 1, N_bothz);
    WG_raw  = interp_expasset_local(WG_val, a2p_idx_base, a2p_weight_base, pi_bz, N_e_interp, Dims, vfoptions);
end

if ~isempty(EV_raw)
    temp4 = EV_raw;
    if Dims.warmglow
        becareful = isfinite(temp4) & isfinite(WG_raw);
        temp4(becareful) = (sj_j * temp4(becareful).^ezc8_j + (1 - sj_j) * WG_raw(becareful).^ezc8_j).^ezc6_j;
        temp4((EV_raw == 0) & (WG_raw == 0)) = 0;
    else
        fin_mask = isfinite(temp4);
        temp4(fin_mask) = (sj_j * temp4(fin_mask).^ezc8_j).^ezc6_j;
        temp4(EV_raw == 0) = 0;
    end
else
    temp4 = WG_raw;
    fin_mask = isfinite(temp4) & (temp4 ~= 0);
    temp4(fin_mask) = ((1 - sj_j) * temp4(fin_mask).^ezc8_j).^ezc6_j;
    temp4(WG_raw == 0) = 0;
end

EV_coarse = Dims.ezc3 * df * temp4;
EV_coarse(isinf(temp4)) = -Inf;
N_d_exp  = size(EV_coarse, 1);
N_a2_exp = size(EV_coarse, 4);
if N_d_exp == 1 && N_d2 > 1;   EV_coarse = repmat(EV_coarse, [N_d2, 1, 1, 1, 1, 1]); end
if N_a2_exp == 1 && N_a2 > 1;  EV_coarse = repmat(EV_coarse, [1, 1, 1, N_a2, 1, 1]); end
if N_d1 > 1;                   EV_coarse = repelem(EV_coarse, N_d1, 1, 1, 1, 1, 1);  end
DiscountedEV = reshape(EV_coarse, [N_d_inner, N_a1, 1, N_a2, N_bothz, N_e_interp]);
end

function EV_coarse = interp_expasset_local(EV_val, a2p_idx_base, a2p_weight_base, pi_bz, N_e_interp, Dims, vfoptions)
N_a1 = Dims.N_a1; N_bothz = Dims.N_bothz; N_semiz = Dims.N_semiz; n_a2 = Dims.n_a2;
if length(n_a2) == 1
    N_d_exp  = size(a2p_idx_base, 1);
    N_a2_exp = size(a2p_idx_base, 2);
    N_3rd    = max(size(a2p_idx_base, 3), 1);

    if Dims.exp_flag ~= 6 && N_3rd > 1 && N_3rd ~= N_bothz
        a2p_idx_base    = reshape(repmat(reshape(a2p_idx_base, [N_d_exp, N_a2_exp, 1, N_3rd]), 1, 1, N_semiz, 1), [N_d_exp, N_a2_exp, N_bothz]);
        a2p_weight_base = reshape(repmat(reshape(a2p_weight_base, [N_d_exp, N_a2_exp, 1, N_3rd]), 1, 1, N_semiz, 1), [N_d_exp, N_a2_exp, N_bothz]);
        N_3rd = N_bothz;
    end

    a1_base  = repelem(vfi_gpu(1:1:N_a1)', N_d_exp, N_a2_exp, N_3rd);
    idx_lo   = a1_base + N_a1 * repmat(a2p_idx_base - 1, N_a1, 1, 1);
    idx_hi   = a1_base + N_a1 * repmat(a2p_idx_base,     N_a1, 1, 1);
    prob_exp = repmat(a2p_weight_base, N_a1, 1, 1, N_bothz);

    Vlower = reshape(EV_val(idx_lo(:), :), [N_d_exp*N_a1, N_a2_exp, N_3rd, N_bothz]);
    Vupper = reshape(EV_val(idx_hi(:), :), [N_d_exp*N_a1, N_a2_exp, N_3rd, N_bothz]);

    prob_exp(Vlower == Vupper) = 0;
    EV_u = prob_exp .* Vlower + (1 - prob_exp) .* Vupper;
    EV_u(prob_exp == 0) = Vupper(prob_exp == 0);
    EV_u(prob_exp == 1) = Vlower(prob_exp == 1);
else
    N_d_exp  = size(a2p_idx_base, 2);
    N_a2_exp = size(a2p_idx_base, 3);
    N_3rd    = max(size(a2p_idx_base, 4), 1);

    loIdx_1 = reshape(a2p_idx_base(1,:,:,:), [N_d_exp, N_a2_exp, N_3rd]);
    loIdx_2 = reshape(a2p_idx_base(2,:,:,:), [N_d_exp, N_a2_exp, N_3rd]);
    prob_1  = reshape(a2p_weight_base(1,:,:,:), [N_d_exp, N_a2_exp, N_3rd]);
    prob_2  = reshape(a2p_weight_base(2,:,:,:), [N_d_exp, N_a2_exp, N_3rd]);

    if Dims.exp_flag ~= 6 && N_3rd > 1 && N_3rd ~= N_bothz
        loIdx_1 = reshape(repmat(reshape(loIdx_1, [N_d_exp, N_a2_exp, 1, N_3rd]), 1, 1, N_semiz, 1), [N_d_exp, N_a2_exp, N_bothz]);
        loIdx_2 = reshape(repmat(reshape(loIdx_2, [N_d_exp, N_a2_exp, 1, N_3rd]), 1, 1, N_semiz, 1), [N_d_exp, N_a2_exp, N_bothz]);
        prob_1  = reshape(repmat(reshape(prob_1, [N_d_exp, N_a2_exp, 1, N_3rd]), 1, 1, N_semiz, 1), [N_d_exp, N_a2_exp, N_bothz]);
        prob_2  = reshape(repmat(reshape(prob_2, [N_d_exp, N_a2_exp, 1, N_3rd]), 1, 1, N_semiz, 1), [N_d_exp, N_a2_exp, N_bothz]);
        N_3rd = N_bothz;
    end

    a1_base = repelem(vfi_gpu(1:1:N_a1)', N_d_exp, N_a2_exp, N_3rd);
    n_a2_1  = n_a2(1);

    idx_ll = a1_base + N_a1 * repmat(loIdx_1 + n_a2_1*(loIdx_2-1) - 1,     N_a1, 1, 1);
    idx_hl = a1_base + N_a1 * repmat((loIdx_1+1) + n_a2_1*(loIdx_2-1) - 1, N_a1, 1, 1);
    idx_lh = a1_base + N_a1 * repmat(loIdx_1 + n_a2_1*loIdx_2 - 1,         N_a1, 1, 1);
    idx_hh = a1_base + N_a1 * repmat((loIdx_1+1) + n_a2_1*loIdx_2 - 1,     N_a1, 1, 1);

    V_ll = reshape(EV_val(idx_ll(:), :), [N_d_exp*N_a1, N_a2_exp, N_3rd, N_bothz]);
    V_hl = reshape(EV_val(idx_hl(:), :), [N_d_exp*N_a1, N_a2_exp, N_3rd, N_bothz]);
    V_lh = reshape(EV_val(idx_lh(:), :), [N_d_exp*N_a1, N_a2_exp, N_3rd, N_bothz]);
    V_hh = reshape(EV_val(idx_hh(:), :), [N_d_exp*N_a1, N_a2_exp, N_3rd, N_bothz]);

    prb1_full = repmat(prob_1, N_a1, 1, 1, N_bothz);
    prb2_full = repmat(prob_2, N_a1, 1, 1, N_bothz);

    p1_loy = prb1_full; p1_loy(V_ll == V_hl) = 0;
    c_ll = p1_loy .* V_ll; c_ll(isnan(c_ll)) = 0;
    c_hl = (1-p1_loy) .* V_hl; c_hl(isnan(c_hl)) = 0;
    EV_loy = c_ll + c_hl;

    p1_hiy = prb1_full; p1_hiy(V_lh == V_hh) = 0;
    c_lh = p1_hiy .* V_lh; c_lh(isnan(c_lh)) = 0;
    c_hh = (1-p1_hiy) .* V_hh; c_hh(isnan(c_hh)) = 0;
    EV_hiy = c_lh + c_hh;

    p2 = prb2_full; p2(EV_loy == EV_hiy) = 0;
    c_loy = p2 .* EV_loy; c_loy(isnan(c_loy)) = 0;
    c_hiy = (1-p2) .* EV_hiy; c_hiy(isnan(c_hiy)) = 0;
    EV_u = c_loy + c_hiy;
end

if Dims.exp_flag == 6
    pi_u = shiftdim(vfi_gpu(vfoptions.pi_u), -2);
    EV = squeeze(sum(EV_u .* pi_u, 3));
    EV = EV .* shiftdim(pi_bz', -2);
    EV(isnan(EV)) = 0;
    EV_coarse = squeeze(sum(EV, 3));
elseif Dims.exp_flag == 3 || Dims.exp_flag == 4
    N_z = Dims.N_z;
    EV_u = reshape(EV_u, [N_d_exp*N_a1, N_a2_exp, N_z, N_e_interp, N_bothz]);
    pi_shift = reshape(pi_bz, [1, 1, N_z, 1, N_bothz]);
    EV = EV_u .* pi_shift;
    EV(isnan(EV)) = 0;
    EV_coarse = sum(EV, 5);
elseif N_3rd > 1
    EV = EV_u .* shiftdim(pi_bz, -2);
    EV(isnan(EV)) = 0;
    EV_coarse = sum(EV, 4);
else
    EV = reshape(EV_u, [N_d_exp*N_a1, N_a2_exp, N_bothz]) .* shiftdim(pi_bz', -2);
    EV(isnan(EV)) = 0;
    EV_coarse = sum(EV, 3);
end
EV_coarse = reshape(EV_coarse, [N_d_exp, N_a1, 1, N_a2_exp, N_bothz, N_e_interp]);
end

function [V_j, Pol_j, max_d_out] = extract_pol_local(V_fordouter, P_fordouter, N_a, N_bothz, N_e)
[V_j, max_d_out] = max(V_fordouter, [], 4);
lin_idx = vfi_gpu(1:(N_a * N_bothz * N_e))' + (N_a * N_bothz * N_e) * (max_d_out(:) - 1);
Pol_j = reshape(P_fordouter(lin_idx), [1, N_a, N_bothz, N_e]);
end

function slice = get_grid_slice_local(grid_J, idx, j, has_var)
if ~has_var || isempty(grid_J); slice = []; return; end
if strcmp(idx, 'all')
    if ndims(grid_J) >= 3; slice = grid_J(:, :, j); else; slice = grid_J; end
else
    if ndims(grid_J) >= 3; slice = grid_J(idx, :, j); else; slice = grid_J(idx, :); end
end


end

function DiscountedEV = precalc_ev_az_exp_local(EVpre_flat, df, pi_z_j, pi_az_dj, ExpAsset_J, Dims, keep_compact_d1)
if nargin < 7 || isempty(keep_compact_d1); keep_compact_d1 = false; end
% State-contingent semi-exogenous EV contraction for 1-ExpAsset models via pure implicit .* broadcasting.
% pi_az_dj : [N_a1, N_sz, N_sz_next, N_z] conditioned on next-period standard asset a1' and (sz, z).
N_a1 = Dims.N_a1; N_a2 = Dims.N_a2; N_sz = Dims.N_semiz; N_z = max(1, Dims.N_z);
N_bothz = Dims.N_bothz; N_d1 = Dims.N_d1; N_d2 = Dims.N_d2; N_d_inner = Dims.N_d_inner;

a2p_idx_base    = ExpAsset_J.a2primeIndex; % [N_d_exp, N_a2_exp]
a2p_weight_base = ExpAsset_J.a2primeProbs;
N_d_exp  = size(a2p_idx_base, 1);
N_a2_exp = size(a2p_idx_base, 2);

EV_val   = reshape(EVpre_flat, [N_a1 * N_a2, N_sz, N_z]);
EVinf    = (EV_val == -Inf);
EV_clean = EV_val;
EV_clean(EVinf) = 0;

if Dims.has_z
    EV_z = reshape(reshape(EV_clean, [N_a1 * N_a2 * N_sz, N_z]) * pi_z_j', [N_a1, N_a2, 1, N_sz, N_z]);
    has_inf = any(EVinf(:));
    if has_inf
        INF_z = (reshape(double(EVinf), [N_a1 * N_a2 * N_sz, N_z]) * double(pi_z_j' > 0)) > 0;
        INF_z = reshape(INF_z, [N_a1, N_a2, 1, N_sz, N_z]);
    end
else
    EV_z = reshape(EV_clean, [N_a1, N_a2, 1, N_sz, 1]);
    has_inf = any(EVinf(:));
    if has_inf
        INF_z = reshape(EVinf, [N_a1, N_a2, 1, N_sz, 1]);
    end
end

% Contract sz' along dim 4 via implicit .* with pi_az_dj ([N_a1, 1, N_sz, N_sz_next, N_z]):
pi_dev = reshape(vfi_gpu(pi_az_dj), [N_a1, 1, N_sz, N_sz, N_z]);
EV_sz  = sum(EV_z .* pi_dev, 4); % [N_a1, N_a2, N_sz, 1, N_z]
if has_inf
    bad_sz = sum(double(INF_z) .* double(pi_dev > 0), 4) > 0;
    EV_sz(bad_sz) = -Inf;
end
EV_flat = reshape(EV_sz, [N_a1 * N_a2, N_bothz]);

% Linear interpolation along a2' using implicit index broadcasting (zero repelem):
a1_col  = reshape(vfi_gpu(1:1:N_a1), [1, N_a1, 1]);
idx_lo  = a1_col + N_a1 * reshape(a2p_idx_base - 1, [N_d_exp, 1, N_a2_exp]);
idx_hi  = a1_col + N_a1 * reshape(a2p_idx_base,     [N_d_exp, 1, N_a2_exp]);
Vlower  = reshape(EV_flat(idx_lo(:), :), [N_d_exp, N_a1, N_a2_exp, N_bothz]);
Vupper  = reshape(EV_flat(idx_hi(:), :), [N_d_exp, N_a1, N_a2_exp, N_bothz]);
prob_w  = reshape(a2p_weight_base, [N_d_exp, 1, N_a2_exp, 1]);

EV_u = prob_w .* Vlower + (1 - prob_w) .* Vupper;
same_v = (Vlower == Vupper);
if any(same_v(:))
    EV_u(same_v) = Vupper(same_v);
end

if keep_compact_d1
    DiscountedEV = df * reshape(EV_u, [1, N_d_exp, N_a1, N_a2_exp, N_bothz, 1]);
    return;
end
EV_coarse = reshape(EV_u, [1, N_d_exp, N_a1, 1, N_a2_exp, N_bothz, 1]);
if N_d_exp == 1 && N_d2 > 1;  EV_coarse = repmat(EV_coarse, [1, N_d2, 1, 1, 1, 1, 1]); end
if N_a2_exp == 1 && N_a2 > 1; EV_coarse = repmat(EV_coarse, [1, 1, 1, 1, N_a2, 1, 1]); end
if N_d1 > 1;                  EV_coarse = repmat(EV_coarse, [N_d1, 1, 1, 1, 1, 1, 1]); end
DiscountedEV = df * reshape(EV_coarse, [N_d_inner, N_a1, 1, N_a2, N_bothz, 1]);
end
