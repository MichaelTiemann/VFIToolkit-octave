function [V, Policy, Valt, Policyalt] = ValueFnIter_UFHorz_raw(n_d, n_a, n_z, N_j, d_gridvals, a_grid, z_gridvals_J, pi_z_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, vfoptions)

% --- 1. Universal Setup ---
[Dims, Grids] = Setup_UFHorz(n_d, n_a, n_z, N_j, d_gridvals, z_gridvals_J, vfoptions, Parameters);

N_a       = Dims.N_a;
N_bothz   = Dims.N_bothz;
N_e       = Dims.N_e;
N_semiz   = Dims.N_semiz;
N_d_inner = Dims.N_d_inner;
N_d_outer = Dims.N_d_outer;
has_semiz = Dims.has_semiz;
has_e     = Dims.has_e;
has_bothz = Dims.has_bothz;

N_z_iter = Dims.N_z_iter; N_z_slice = Dims.N_z_slice; z_mode = Dims.z_mode; spec_n_bz = Dims.spec_n_bz;
N_e_iter = Dims.N_e_iter; N_e_slice = Dims.N_e_slice; e_mode = Dims.e_mode; spec_n_e  = Dims.spec_n_e;

qh_mode = Dims.qh_mode; % 0 = Standard, 1 = Naive QH, 2 = Sophisticated QH
beta0   = Dims.beta0;
ez_flag = Dims.ez_flag; % 0 = Standard/QH, 1 = Epstein-Zin

if isempty(ReturnFnParamNames)
    ReturnFnParamNames = ReturnFnParamNamesFn(ReturnFn, n_d, n_a, n_z, N_j, vfoptions, Parameters);
end

% --- 2. Preallocate Outputs & Persistent Worker Context ---
% Note that we wrap gpuArray around zeros(...) because zeros(..., 'gpuArray') is hijacked by MATLAB's JIT
V      = vfi_gpu(zeros(N_a, N_bothz, N_e, N_j));
Policy = vfi_gpu(zeros(1, N_a, N_bothz, N_e, N_j));

pool_st = struct('active', false, 'ncores', 0, 'ram_dir', '');
if exist('OCTAVE_VERSION', 'builtin') ~= 0 && exist('vfi_pool', 'file') ~= 0 ...
        && (~isfield(vfoptions, 'in_worker') || ~vfoptions.in_worker)
    pool_st = vfi_pool('status');
end
has_pi_az    = isfield(vfoptions, 'pi_semiz_az') && ~isempty(vfoptions.pi_semiz_az);
is_vec_ret   = vfi_is_vectorized_fn(ReturnFn, ~isa(V, 'gpuArray'));
[unwrapped_fh, can_pool_fn] = vfi_unwrap_fn_for_worker(ReturnFn);
use_pool     = pool_st.active && pool_st.ncores > 1 && can_pool_fn && (N_a * max(1, N_bothz) > 1) && ~ez_flag && qh_mode == 0 && e_mode == 0;
use_cpu_tile = ~use_pool && (exist('OCTAVE_VERSION', 'builtin') ~= 0) && ~isa(V, 'gpuArray') && is_vec_ret && ~ez_flag && qh_mode == 0 && e_mode == 0 && (Dims.slice_elems_1z > 4194304);

if use_pool || use_cpu_tile
    spec_bz_one = ones(1, length(Dims.n_bothz));
    if ~has_bothz; spec_bz_one = 0; end

    S_ctx = struct();
    S_ctx.ReturnFn_fh  = unwrapped_fh;
    S_ctx.is_vec       = is_vec_ret;
    S_ctx.vec_names    = vfi_vectorized_registry('get');
    S_ctx.special_n_d  = Dims.special_n_d;
    S_ctx.spec_bz_one  = spec_bz_one;
    S_ctx.spec_n_e     = Dims.special_n_e;
    S_ctx.d12_gridvals = Grids.d12_gridvals;
    S_ctx.a_gridvals   = CreateGridvals(n_a, gather(a_grid(:)), 1);
    S_ctx.N_d_inner    = N_d_inner;
    S_ctx.N_d_outer    = N_d_outer;
    S_ctx.N_a          = N_a;
    S_ctx.N_e          = N_e;
    if use_pool
        persistent next_raw_ctx_seq
        if isempty(next_raw_ctx_seq); next_raw_ctx_seq = 0; end
        next_raw_ctx_seq = next_raw_ctx_seq + 1;
        ctx_id   = double(getpid()) * 1e6 + next_raw_ctx_seq + rem(now() * 1e8, 1e5);
        ctx_file = sprintf('%s/vfi_ufhorz_raw_ctx.bin', pool_st.ram_dir);
        save('-binary', ctx_file, '-struct', 'S_ctx');
    end
end

if qh_mode > 0
    Valt = vfi_gpu(zeros(N_a, N_bothz, N_e, N_j));
else
    Valt = [];
end
if qh_mode == 1
    Policyalt = vfi_gpu(zeros(1, N_a, N_bothz, N_e, N_j));
else
    Policyalt = [];
end

if qh_mode == 2
    bz_off_soph_full = N_a * reshape(vfi_gpu(0:1:N_z_slice-1), [1, 1, N_z_slice, 1]);
end

if N_d_outer > 1
    V_fordouter = vfi_gpu(zeros(N_a, N_bothz, N_e, N_d_outer));
    P_fordouter = vfi_gpu(zeros(N_a, N_bothz, N_e, N_d_outer));
    if qh_mode > 0
        Valt_fordouter = vfi_gpu(zeros(N_a, N_bothz, N_e, N_d_outer));
    end
    if qh_mode == 1
        Palt_fordouter = vfi_gpu(zeros(N_a, N_bothz, N_e, N_d_outer));
    end
end

% --- 3. Backward Induction Loop (All 6 Strategies Inlined for Buffer Reuse) ---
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
        if Dims.EZoneminusbeta == 1
            ezc1_j = 1 - df;
        elseif Dims.EZoneminusbeta == 2
            ezc1_j = 1 - Dims.sj(j) * df;
        else
            ezc1_j = Dims.ezc1;
        end
        if Dims.warmglow
            WGParamsVec = CreateVectorFromParams(Parameters, Dims.WarmGlowParamNames, j);
            WGraw = CreateWarmGlowFnMatrix_Case1_Disc_Par2(vfoptions.WarmGlowBequestsFn, n_a, a_grid, WGParamsVec);
            WG_j  = WGraw;
            WG_j(isfinite(WGraw)) = (Dims.ezc4 * WGraw(isfinite(WGraw))).^Dims.ezc5(j);
            WG_j(WGraw == 0) = 0; % [N_a, 1]
        else
            WG_j = [];
        end
        has_ev_term = has_cont || Dims.warmglow;
    else
        WG_j = [];
        has_ev_term = has_cont;
    end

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
        EVpre_flat = reshape(EVpre, [N_a, N_bothz]);
    else
        EVpre_flat = [];
    end

    for d_outer_c = 1:N_d_outer
        if N_d_outer > 1
            d_val = reshape(Grids.d12_gridvals(:, d_outer_c, :), [N_d_inner, size(Grids.d12_gridvals, 3)]);
        else
            d_val = Grids.d12_gridvals;
        end

        if has_ev_term
            if has_cont && has_bothz && has_pi_az && ~ez_flag
                j_pz = min(j, size(pi_z_J, 3));
                j_ps = min(j, size(vfoptions.pi_semiz_az, 6));
                d_ps = min(d_outer_c, size(vfoptions.pi_semiz_az, 5));
                DiscountedEV = precalc_ev_az_raw_local(EVpre_flat, df, pi_z_J(:, :, j_pz), ...
                    vfoptions.pi_semiz_az(:, :, :, :, d_ps, j_ps), N_a, N_semiz, Dims.N_z, N_bothz);
            else
                if has_cont && has_bothz
                    if has_semiz
                        if Dims.N_z > 0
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
                DiscountedEV = precalc_ev_local(EVpre_flat, df, pi_bz, N_a, N_bothz, j, Dims, WG_j);
            end
        end

        % --- GNU OCTAVE WORKER POOL & CPU L2/L3 CACHE-TILED FAST-PATH ---
        if use_pool || use_cpu_tile
            bz_all  = get_grid_slice_local(Grids.bothz_gridvals_J, 'all', j, has_bothz);
            e_val   = get_grid_slice_local(vfoptions.e_gridvals_J, 'all', j, has_e);
            N_total = N_a * max(1, N_bothz);
            if use_pool
                n_work = min(pool_st.ncores, N_total);
                edges  = round(linspace(0, N_total, n_work + 1));
                w_args = cell(1, n_work);
                for w = 1:n_work
                    col_start = edges(w) + 1;
                    col_end   = edges(w + 1);
                    z1 = floor((col_start - 1) / N_a) + 1;
                    z2 = floor((col_end   - 1) / N_a) + 1;
                    if has_cont
                        ev_sub = DiscountedEV(:, :, :, z1:z2, 1);
                    else
                        ev_sub = [];
                    end
                    w_args{w} = {ctx_file, ctx_id, d_outer_c, col_start, col_end, ...
                        bz_all, e_val, ReturnFnParamsVec, has_cont, beta0, ev_sub, z1 - 1};
                end
                w_res = vfi_dispatch_chunks('ufhorz_raw_chunk_worker', w_args, pool_st.ram_dir, 2);
                v_all = reshape(cat(2, w_res{:, 1}), [N_a, N_bothz, N_e]);
                p_all = reshape(cat(2, w_res{:, 2}), [1, N_a, N_bothz, N_e]);
            else
                if has_cont; ev_sub = DiscountedEV; else; ev_sub = []; end
                [v_c, p_c] = ufhorz_raw_chunk_worker(S_ctx, 0, d_outer_c, 1, N_total, ...
                    bz_all, e_val, ReturnFnParamsVec, has_cont, beta0, ev_sub, 0);
                v_all = reshape(v_c, [N_a, N_bothz, N_e]);
                p_all = reshape(p_c, [1, N_a, N_bothz, N_e]);
            end

            if N_d_outer == 1
                V(:, :, :, j)         = v_all;
                Policy(1, :, :, :, j) = p_all;
            else
                d_in_idx = rem(p_all - 1, N_d_inner) + 1;
                ap_idx   = ceil(p_all / N_d_inner);
                linear_p = d_in_idx + N_d_inner * (d_outer_c - 1) + (N_d_inner * N_d_outer) * (ap_idx - 1);
                V_fordouter(:, :, :, d_outer_c) = v_all;
                P_fordouter(:, :, :, d_outer_c) = reshape(linear_p, [N_a, N_bothz, N_e]);
            end
            continue;
        end

        l_a = length(n_a);
        n_a_row = max(1, n_a(:)');
        n_dims_rhs = 3 + 2 * l_a;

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
                bz_val = get_grid_slice_local(Grids.bothz_gridvals_J, z_c, j, has_bothz);
            end
            N_z_slice = numel(z_idx);
            if qh_mode == 2
                bz_off_soph = bz_off_soph_full(1, 1, 1:N_z_slice, 1);
            end

            for e_c = 1:N_e_iter
                if e_mode == 0
                    e_idx = 1:N_e;
                    e_val = get_grid_slice_local(vfoptions.e_gridvals_J, 'all', j, has_e);
                else
                    e_idx = e_c;
                    e_val = get_grid_slice_local(vfoptions.e_gridvals_J, e_c, j, has_e);
                end

                if ~ez_flag && qh_mode == 0
                    % Implicit-broadcast path (RM -> EV_slice -> entireRHS -> max)
                    RM = CreateReturnFnMatrix_UDisc(ReturnFn, Dims.special_n_d, n_a, spec_n_bz, spec_n_e, d_val, a_grid, bz_val, e_val, ReturnFnParamsVec, 1, true);
                    if has_cont
                        if z_mode == 0
                            EV_slice = reshape(DiscountedEV, [1, n_a_row, ones(1, l_a), N_z_slice, 1]);
                        else
                            EV_slice = reshape(DiscountedEV(:, :, :, z_idx, 1), [1, n_a_row, ones(1, l_a), N_z_slice, 1]);
                        end
                        entireRHS = RM + EV_slice;
                        clear RM EV_slice;
                    else
                        entireRHS = RM;
                        clear RM;
                    end
                    rhs_sz = ones(1, n_dims_rhs);
                    raw_sz = size(entireRHS);
                    rhs_sz(1:min(n_dims_rhs, numel(raw_sz))) = raw_sz(1:min(n_dims_rhs, numel(raw_sz)));
                    choice_sz = rhs_sz(1 : 1 + l_a);
                    state_sz  = rhs_sz(2 + l_a : n_dims_rhs);
                    full_choice_sz = [N_d_inner, n_a_row];
                    full_state_sz  = [n_a_row, N_z_slice, N_e_slice];

                    [v_tmp, p_tmp] = max(reshape(entireRHS, [prod(choice_sz), state_sz]), [], 1);
                    clear entireRHS;

                    if any(choice_sz ~= full_choice_sz)
                        rem_p    = p_tmp - 1;
                        p_new    = 0 * p_tmp + 1;
                        t_stride = 1;
                        for d_i = 1:numel(full_choice_sz)
                            c_i      = rem(rem_p, choice_sz(d_i));
                            rem_p    = floor(rem_p / choice_sz(d_i));
                            p_new    = p_new + c_i * t_stride;
                            t_stride = t_stride * full_choice_sz(d_i);
                        end
                        p_tmp = p_new;
                    end
                    if any(state_sz ~= full_state_sz)
                        z_pad = vfi_gpu(zeros([1, full_state_sz]));
                        v_tmp = v_tmp + z_pad;
                        p_tmp = p_tmp + z_pad;
                    end
                    v_tmp = reshape(v_tmp, [1, N_a, N_z_slice, N_e_slice]);
                    p_tmp = reshape(p_tmp, [1, N_a, N_z_slice, N_e_slice]);
                else
                    RM = CreateReturnFnMatrix_UDisc(ReturnFn, Dims.special_n_d, n_a, spec_n_bz, spec_n_e, d_val, a_grid, bz_val, e_val, ReturnFnParamsVec, 0, false);
                    RM = reshape(RM, [N_d_inner, N_a, N_a, N_z_slice, N_e_slice]);

                    if ez_flag
                        becareful = isfinite(RM) & (RM ~= 0);
                        if has_ev_term
                            temp2 = RM;
                            temp2(becareful) = RM(becareful).^Dims.ezc2(j);
                            temp2(RM == 0) = -Inf;
                            if z_mode == 0
                                EV_slice = DiscountedEV;
                            else
                                EV_slice = DiscountedEV(:, :, :, z_idx, 1);
                            end
                            entireRHS = ezc1_j * temp2 + EV_slice;
                            clear temp2 EV_slice;
                            temp5 = isfinite(entireRHS) & (entireRHS ~= 0);
                            entireRHS(temp5) = entireRHS(temp5).^Dims.ezc7(j);
                            entireRHS(entireRHS == 0) = -Inf;
                        else
                            entireRHS = RM;
                            entireRHS(becareful) = (ezc1_j * RM(becareful).^Dims.ezc2(j)).^Dims.ezc7(j);
                            entireRHS(RM == 0) = -Inf;
                        end
                        clear RM;
                    elseif has_cont
                        if z_mode == 0
                            EV_slice = DiscountedEV;
                        else
                            EV_slice = DiscountedEV(:, :, :, z_idx, 1);
                        end
                        if qh_mode == 1
                            RHS_alt = RM + EV_slice;
                            [v_alt, p_alt] = max(reshape(RHS_alt, [N_d_inner * N_a, N_a, N_z_slice, N_e_slice]), [], 1);
                            clear RHS_alt;
                            entireRHS = RM + beta0 * EV_slice;
                        else
                            entireRHS = RM + beta0 * EV_slice;
                            ev_offset_z = (z_idx(1) - 1) * N_a;
                        end
                        clear RM EV_slice;
                    else
                        entireRHS = RM;
                        clear RM;
                    end

                    [v_tmp, p_tmp] = max(reshape(entireRHS, [N_d_inner * N_a, N_a, N_z_slice, N_e_slice]), [], 1);
                    clear entireRHS;

                    if qh_mode == 2
                        if has_cont
                            aprime_idx = ceil(p_tmp / N_d_inner);
                            v_alt = v_tmp + (1 - beta0) * DiscountedEV(aprime_idx + bz_off_soph + ev_offset_z);
                        else
                            v_alt = v_tmp;
                        end
                    elseif qh_mode == 1 && ~has_cont
                        v_alt = v_tmp;
                        p_alt = p_tmp;
                    end
                end

                if N_d_outer == 1
                    V(:, z_idx, e_idx, j)         = reshape(v_tmp, [N_a, N_z_slice, N_e_slice]);
                    Policy(1, :, z_idx, e_idx, j) = reshape(p_tmp, [1, N_a, N_z_slice, N_e_slice]);
                    if qh_mode > 0
                        Valt(:, z_idx, e_idx, j) = reshape(v_alt, [N_a, N_z_slice, N_e_slice]);
                    end
                    if qh_mode == 1
                        Policyalt(1, :, z_idx, e_idx, j) = reshape(p_alt, [1, N_a, N_z_slice, N_e_slice]);
                    end
                else
                    d_in_idx = rem(p_tmp - 1, N_d_inner) + 1;
                    ap_idx   = ceil(p_tmp / N_d_inner);
                    linear_p = d_in_idx + N_d_inner * (d_outer_c - 1) + (N_d_inner * N_d_outer) * (ap_idx - 1);

                    V_fordouter(:, z_idx, e_idx, d_outer_c) = reshape(v_tmp, [N_a, N_z_slice, N_e_slice]);
                    P_fordouter(:, z_idx, e_idx, d_outer_c) = reshape(linear_p, [N_a, N_z_slice, N_e_slice]);

                    if qh_mode > 0
                        Valt_fordouter(:, z_idx, e_idx, d_outer_c) = reshape(v_alt, [N_a, N_z_slice, N_e_slice]);
                    end
                    if qh_mode == 1
                        d_in_alt   = rem(p_alt - 1, N_d_inner) + 1;
                        ap_alt     = ceil(p_alt / N_d_inner);
                        linear_alt = d_in_alt + N_d_inner * (d_outer_c - 1) + (N_d_inner * N_d_outer) * (ap_alt - 1);
                        Palt_fordouter(:, z_idx, e_idx, d_outer_c) = reshape(linear_alt, [N_a, N_z_slice, N_e_slice]);
                    end
                end
            end
        end
    end

    if N_d_outer > 1
        [V(:,:,:,j), Policy(:,:,:,:,j), max_d_out] = extract_pol_local(V_fordouter, P_fordouter, N_a, N_bothz, N_e);
        if qh_mode == 2
            lin_idx = vfi_gpu(1:(N_a * N_bothz * N_e))' + (N_a * N_bothz * N_e) * (max_d_out(:) - 1);
            Valt(:,:,:,j) = reshape(Valt_fordouter(lin_idx), [N_a, N_bothz, N_e]);
        elseif qh_mode == 1
            [Valt(:,:,:,j), Policyalt(:,:,:,:,j)] = extract_pol_local(Valt_fordouter, Palt_fordouter, N_a, N_bothz, N_e);
        end
    end
end

end % <--- MAIN FUNCTION ENDS HERE!

% =========================================================================
% LOCAL SUBFUNCTIONS (Small Array Outputs Only)
% =========================================================================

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

function DiscountedEV = precalc_ev_local(EVpre_flat, df, pi_bz, N_a, N_bothz, j, Dims, WG_j)
if ~Dims.ez_flag
    EVinf = (EVpre_flat == -Inf);
    EV_val = EVpre_flat;
    EV_val(EVinf) = -1e250;
    EV_val = EV_val * pi_bz';
    EV_val(EVinf * (pi_bz' > 0) > 0) = -Inf;
    DiscountedEV = df * reshape(EV_val, [1, N_a, 1, N_bothz, 1]);
    return;
end

% Epstein-Zin certainty-equivalent + Warm-Glow bequest aggregation
sj_j = Dims.sj(j);
ezc6_j = Dims.ezc6(j);
ezc8_j = Dims.ezc8(j);

if ~isempty(EVpre_flat)
    EVinf = (EVpre_flat == -Inf);
    EV_val = EVpre_flat;
    EV_val(EVinf) = 0; % In EZ, 0*pi_bz replaces NaN from -Inf*0, while -Inf*positive_prob stays -Inf
    EV = EV_val * pi_bz';
    EV(EVinf * (pi_bz' > 0) > 0) = -Inf;

    temp4 = EV;
    if Dims.warmglow
        WG_rep = repmat(WG_j, 1, N_bothz);
        becareful = isfinite(temp4) & isfinite(WG_rep);
        temp4(becareful) = (sj_j * temp4(becareful).^ezc8_j + (1 - sj_j) * WG_rep(becareful).^ezc8_j).^ezc6_j;
        temp4((EV == 0) & (WG_rep == 0)) = 0;
    else
        fin_mask = isfinite(temp4);
        temp4(fin_mask) = (sj_j * temp4(fin_mask).^ezc8_j).^ezc6_j;
        temp4(EV == 0) = 0;
    end
else
    % Terminal period j == N_j with Warm-Glow bequest only (no V_Jplus1)
    temp4 = WG_j;
    fin_mask = isfinite(temp4) & (temp4 ~= 0);
    temp4(fin_mask) = ((1 - sj_j) * temp4(fin_mask).^ezc8_j).^ezc6_j;
    temp4(WG_j == 0) = 0;
    temp4 = repmat(temp4, 1, N_bothz);
end

DiscountedEV = Dims.ezc3 * df * reshape(temp4, [1, N_a, 1, N_bothz, 1]);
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

function DiscountedEV = precalc_ev_az_raw_local(EVpre_flat, df, pi_z_j, pi_az_dj, N_a, N_sz, N_z, N_bothz)
% State-contingent semi-exogenous EV contraction via pure implicit .* broadcasting (zero repelem).
% EVpre_flat : [N_a, N_sz * N_z] evaluated at (a', sz', z')
% pi_az_dj   : [N_a, N_sz, N_sz_next, N_z] evaluated at (a', sz, sz', z)
N_z_eff = max(1, N_z);
EV_3d   = reshape(EVpre_flat, [N_a, N_sz, N_z_eff]);
EVinf   = (EV_3d == -Inf);
EV_clean = EV_3d;
EV_clean(EVinf) = 0;

if N_z > 0
    % Contract z' first across [N_a * N_sz, N_z] * pi_z_j' -> [N_a, 1, N_sz_next, N_z]
    EV_z = reshape(reshape(EV_clean, [N_a * N_sz, N_z]) * pi_z_j', [N_a, 1, N_sz, N_z]);
    has_inf_z = any(EVinf(:));
    if has_inf_z
        INF_z = (reshape(double(EVinf), [N_a * N_sz, N_z]) * double(pi_z_j' > 0)) > 0;
        INF_z = reshape(INF_z, [N_a, 1, N_sz, N_z]);
    end
else
    EV_z = reshape(EV_clean, [N_a, 1, N_sz, 1]);
    has_inf_z = any(EVinf(:));
    if has_inf_z
        INF_z = reshape(EVinf, [N_a, 1, N_sz, 1]);
    end
end

% Contract sz' via implicit .* against pi_az_dj ([N_a, N_sz, N_sz_next, N_z]):
pi_dev = vfi_gpu(pi_az_dj);
EV_sz  = sum(EV_z .* pi_dev, 3); % [N_a, N_sz, 1, N_z_eff]
if has_inf_z
    bad_sz = sum(double(INF_z) .* double(pi_dev > 0), 3) > 0;
    EV_sz(bad_sz) = -Inf;
end
DiscountedEV = df * reshape(EV_sz, [1, N_a, 1, N_bothz, 1]);
end
