function [Dims, Grids] = Setup_UFHorz(n_d, n_a, n_z, N_j, d_gridvals, z_gridvals_J, vfoptions, Parameters)

% --- 1. Endogenous States (a) & Decisions (d) ---
Dims.N_a = max(prod(n_a), 1);
Dims.N_d = max(prod(n_d), 1);
Dims.n_d = n_d;

% --- 2. Exogenous Shocks (z, semiz, e) ---
Dims.n_z     = n_z;
Dims.n_semiz = vfoptions.n_semiz;
Dims.n_e     = vfoptions.n_e;

Dims.N_z     = max(prod(n_z), 1);
Dims.N_semiz = max(prod(vfoptions.n_semiz), 1);
Dims.N_e     = max(prod(vfoptions.n_e), 1);

Dims.has_z     = prod(n_z) > 0;
Dims.has_semiz = prod(Dims.n_semiz) > 0;
Dims.has_e     = prod(Dims.n_e) > 0;
Dims.has_bothz = Dims.has_semiz || Dims.has_z;

if Dims.has_semiz && Dims.has_z
    Dims.n_bothz = [Dims.n_semiz, Dims.n_z];
elseif Dims.has_semiz
    Dims.n_bothz = Dims.n_semiz;
else
    Dims.n_bothz = Dims.n_z;
end
Dims.N_bothz = Dims.N_semiz * Dims.N_z;

% --- 3. Experience Asset & Risky Asset Flags ---
Dims.exp_flag = 0;
if vfoptions.experienceasset >= 1;      Dims.exp_flag = 1; end
if vfoptions.experienceassetz >= 1;     Dims.exp_flag = 2; end
if vfoptions.experienceassete >= 1;     Dims.exp_flag = 3; end
if vfoptions.experienceassetze >= 1;    Dims.exp_flag = 4; end
if vfoptions.experienceassetsemiz >= 1; Dims.exp_flag = 5; end
if vfoptions.experienceassetu >= 1;     Dims.exp_flag = 6; end

Dims.risky_flag = isfield(vfoptions, 'riskyasset') && vfoptions.riskyasset == 1;

% --- 4. Unpack Splits for Endogenous States and Decisions ---
if Dims.risky_flag
    Dims.n_a1 = vfoptions.n_a1;
    Dims.n_a2 = vfoptions.n_a2;
    Dims.N_a1 = max(prod(Dims.n_a1(Dims.n_a1 > 0)), 1);
    Dims.N_a2 = max(prod(Dims.n_a2(Dims.n_a2 > 0)), 1);

    ref_d = vfoptions.refine_d;
    if length(ref_d) == 3; ref_d = [ref_d, 0]; end
    c1 = ref_d(1); c2 = c1 + ref_d(2); c3 = c2 + ref_d(3);

    if ref_d(1) > 0; Dims.n_d1 = n_d(1:c1);      else; Dims.n_d1 = 0; end
    if ref_d(2) > 0; Dims.n_d2 = n_d(c1+1:c2);   else; Dims.n_d2 = 0; end
    if ref_d(3) > 0; Dims.n_d3 = n_d(c2+1:c3);   else; Dims.n_d3 = 0; end
    if ref_d(4) > 0; Dims.n_d4 = n_d(c3+1:end);  else; Dims.n_d4 = 0; end

    Dims.N_d1 = max(prod(Dims.n_d1(Dims.n_d1 > 0)), 1);
    Dims.N_d2 = max(prod(Dims.n_d2(Dims.n_d2 > 0)), 1);
    Dims.N_d3 = max(prod(Dims.n_d3(Dims.n_d3 > 0)), 1);
    Dims.N_d4 = max(prod(Dims.n_d4(Dims.n_d4 > 0)), 1);

    Dims.n_d13 = [Dims.n_d1(Dims.n_d1 > 0), Dims.n_d3(Dims.n_d3 > 0)];
    if isempty(Dims.n_d13); Dims.n_d13 = 0; end
    Dims.n_d23 = [Dims.n_d2(Dims.n_d2 > 0), Dims.n_d3(Dims.n_d3 > 0)];
    if isempty(Dims.n_d23); Dims.n_d23 = 0; end

    Dims.N_d13 = Dims.N_d1 * Dims.N_d3;
    Dims.N_d23 = Dims.N_d2 * Dims.N_d3;
    Dims.N_d_inner = Dims.N_d13;
    Dims.N_d_outer = Dims.N_d4;
elseif Dims.exp_flag > 0
    l_a2_auto = 1;
    if isfield(vfoptions, 'l_a2') && vfoptions.l_a2 >= 1; l_a2_auto = vfoptions.l_a2; end
    if ~isfield(vfoptions, 'n_a1') || ~isfield(vfoptions, 'n_a2')
        if length(n_a) > l_a2_auto
            vfoptions.n_a1 = n_a(1:end-l_a2_auto);
        else
            vfoptions.n_a1 = 0;
        end
        vfoptions.n_a2 = n_a(end-l_a2_auto+1:end);
    end
    Dims.n_a1 = vfoptions.n_a1;
    Dims.n_a2 = vfoptions.n_a2;
    Dims.N_a1 = max(prod(Dims.n_a1), 1);
    Dims.N_a2 = max(prod(Dims.n_a2), 1);

    if ~isfield(vfoptions, 'n_d1') || ~isfield(vfoptions, 'n_d2')
        l_d2_auto = 1;
        if isfield(vfoptions, 'l_dexperienceasset') && vfoptions.l_dexperienceasset >= 1
            l_d2_auto = vfoptions.l_dexperienceasset;
        end
        l_d3_auto = 0;
        if Dims.has_semiz
            l_d3_auto = 1;
            if isfield(vfoptions, 'l_dsemiz'); l_d3_auto = vfoptions.l_dsemiz; end
        end
        l_d1_auto = length(n_d) - l_d2_auto - l_d3_auto;
        if l_d1_auto > 0
            vfoptions.n_d1 = n_d(1:l_d1_auto);
        else
            vfoptions.n_d1 = 0;
        end
        vfoptions.n_d2 = n_d(max(1, l_d1_auto)+ (l_d1_auto > 0) : length(n_d) - l_d3_auto);
        if l_d1_auto <= 0
            vfoptions.n_d2 = n_d(1 : length(n_d) - l_d3_auto);
        end
        if l_d3_auto > 0
            vfoptions.n_d3 = n_d(end - l_d3_auto + 1 : end);
        else
            vfoptions.n_d3 = 0;
        end
    end

    Dims.n_d1 = vfoptions.n_d1;
    Dims.n_d2 = vfoptions.n_d2;
    Dims.N_d1 = max(prod(Dims.n_d1), 1);
    Dims.N_d2 = max(prod(Dims.n_d2), 1);
    if isfield(vfoptions, 'n_d3') && prod(vfoptions.n_d3) > 0
        Dims.n_d3 = vfoptions.n_d3;
        Dims.N_d3 = max(prod(Dims.n_d3), 1);
    else
        Dims.n_d3 = 0;
        Dims.N_d3 = 1;
    end
    Dims.N_d_inner = Dims.N_d1 * Dims.N_d2;
    Dims.N_d_outer = Dims.N_d3;
else
    Dims.n_a1 = n_a;
    Dims.n_a2 = 0;
    Dims.N_a1 = Dims.N_a;
    Dims.N_a2 = 1;

    if isfield(vfoptions, 'n_d1') && isfield(vfoptions, 'n_d2')
        Dims.n_d1 = vfoptions.n_d1;
        Dims.n_d2 = vfoptions.n_d2;
    elseif Dims.has_semiz
        l_dsemiz = 1;
        if isfield(vfoptions, 'l_dsemiz'); l_dsemiz = vfoptions.l_dsemiz; end
        if length(n_d) > l_dsemiz
            Dims.n_d1 = n_d(1:end-l_dsemiz);
        else
            Dims.n_d1 = 0;
        end
        Dims.n_d2 = n_d(end-l_dsemiz+1:end);
    else
        Dims.n_d1 = n_d;
        Dims.n_d2 = 0;
    end
    Dims.N_d1 = max(prod(Dims.n_d1), 1);
    Dims.N_d2 = max(prod(Dims.n_d2), 1);
    Dims.n_d3 = 0;
    Dims.N_d3 = 1;
    Dims.N_d_inner = Dims.N_d1;
    Dims.N_d_outer = Dims.N_d2;
end

Dims.has_d1 = prod(Dims.n_d1) > 0;
Dims.has_d2 = prod(Dims.n_d2) > 0;

% --- 5. Special Dimension Vectors for CreateReturnFnMatrix Kernels ---
if Dims.risky_flag
    if Dims.N_d_outer > 1
        Dims.special_n_d = [Dims.n_d13(Dims.n_d13 > 0), ones(1, length(Dims.n_d4))];
    else
        Dims.special_n_d = Dims.n_d13;
    end
elseif isempty(n_d) || n_d(1) == 0
    Dims.special_n_d = 0;
elseif Dims.N_d_outer > 1
    if Dims.exp_flag > 0
        l_d3 = length(Dims.n_d3);
        if Dims.has_d1
            Dims.special_n_d = [Dims.n_d1, Dims.n_d2, ones(1, l_d3)];
        else
            Dims.special_n_d = [Dims.n_d2, ones(1, l_d3)];
        end
    else
        l_d2 = length(Dims.n_d2);
        if Dims.has_d1
            Dims.special_n_d = [Dims.n_d1, ones(1, l_d2)];
        else
            Dims.special_n_d = ones(1, l_d2);
        end
    end
else
    Dims.special_n_d = n_d;
end

Dims.special_n_z     = n_z;          if ~Dims.has_z;     Dims.special_n_z = 0;     end
Dims.special_n_semiz = Dims.n_semiz; if ~Dims.has_semiz; Dims.special_n_semiz = 0; end
Dims.special_n_e     = Dims.n_e;     if ~Dims.has_e;     Dims.special_n_e = 0;     end
Dims.special_n_bothz = Dims.n_bothz; if ~Dims.has_bothz; Dims.special_n_bothz = 0; end

% --- 6. Divide-and-Conquer Coarse Grid Size (needed for slice memory budgeting) ---
if isfield(vfoptions, 'level1n') && ~isempty(vfoptions.level1n)
    Dims.level1n = vfoptions.level1n(1);
elseif sum(Dims.n_a1) > 0
    Dims.level1n = min(floor(sqrt(Dims.n_a1(1))), Dims.n_a1(1));
else
    Dims.level1n = 1;
end

% --- 6b. Unified Iteration Strategy, Live VRAM Guard & Adaptive z-Chunk Batching (B_z) ---
is_dc_mode = isfield(vfoptions, 'divideandconquer') && (vfoptions.divideandconquer == 1);
if Dims.risky_flag
    slice_1z_e1 = double(Dims.N_d_inner) * double(Dims.N_a1) * double(Dims.N_a);
elseif Dims.exp_flag > 0
    if is_dc_mode
        n_a1_first  = max(1, double(Dims.n_a1(1)));
        n_a1_rest   = double(Dims.N_a1) / n_a1_first;
        slice_1z_e1 = double(Dims.N_d_inner) * double(Dims.N_a1) * (double(Dims.level1n) * n_a1_rest * double(Dims.N_a2));
    else
        slice_1z_e1 = double(Dims.N_d_inner) * double(Dims.N_a1) * double(Dims.N_a);
    end
else
    if is_dc_mode
        n_a_first   = max(1, double(n_a(1)));
        n_a_rest    = double(Dims.N_a) / n_a_first;
        slice_1z_e1 = double(Dims.N_d_inner) * double(Dims.N_a) * (double(Dims.level1n) * n_a_rest);
    else
        slice_1z_e1 = double(Dims.N_d_inner) * double(Dims.N_a) * double(Dims.N_a);
    end
end
Dims.slice_elems_1z = slice_1z_e1 * double(Dims.N_e);

B_z_chunk = Dims.N_bothz;
has_user_bz = isfield(vfoptions, 'z_batch_size') && ~isempty(vfoptions.z_batch_size) && (vfoptions.z_batch_size >= 1);

if has_user_bz && Dims.has_bothz
    B_z_chunk = min(Dims.N_bothz, max(1, round(double(vfoptions.z_batch_size))));
    if vfoptions.lowmemory >= 1 && Dims.has_e
        IterStrategy = 'Chunk_bothz_e';
    else
        IterStrategy = 'Chunk_bothz';
    end
elseif vfoptions.lowmemory == 0
    if Dims.N_bothz > 1
        full_elems = Dims.slice_elems_1z * double(Dims.N_bothz);
        is_cuda_active = (exist('OCTAVE_VERSION', 'builtin') == 0) && ~ismac() ...
            && ~isappdata(0, 'VFI_FORCE_CPU') ...
            && (isa(d_gridvals, 'gpuArray') || isa(z_gridvals_J, 'gpuArray') ...
                || (exist('gpuDeviceCount', 'file') ~= 0 && gpuDeviceCount > 0));
        if is_cuda_active
            if full_elems > 3.2e7
                g_dev         = gpuDevice();
                free_vram     = double(g_dev.AvailableMemory);
                reserve_bytes = 16.0 * double(Dims.N_a) * double(Dims.N_bothz) * double(Dims.N_e) * double(N_j + 2);
                usable_vram   = max(256.0e6, free_vram - reserve_bytes);
                vec_elem_cap  = min(8.5e8, floor(0.85 * usable_vram / 32.0));
                budget_elems  = min(vec_elem_cap, floor(0.75 * usable_vram / 80.0));
                if Dims.slice_elems_1z >= 5e7
                    bz_max    = 1;
                else
                    bz_max    = max(1, min(Dims.N_bothz, floor(budget_elems / max(1.0, Dims.slice_elems_1z))));
                end
                B_z_chunk     = 1;
                for bz_cand = bz_max:-1:1
                    if (bz_cand + mod(Dims.N_bothz, bz_cand)) <= bz_max
                        n_chunks = ceil(Dims.N_bothz / bz_cand);
                        bz_bal   = ceil(Dims.N_bothz / n_chunks);
                        if (bz_bal + mod(Dims.N_bothz, bz_bal)) <= bz_max
                            B_z_chunk = bz_bal;
                        else
                            B_z_chunk = bz_cand;
                        end
                        break;
                    end
                end
            end
        else
            % Host CPU fallback cap (256 MB ReturnMatrix per chunk when non-pooled loops execute)
            if full_elems > 3.2e7
                bz_max    = max(1, min(Dims.N_bothz, floor(3.2e7 / max(1.0, Dims.slice_elems_1z))));
                n_chunks  = ceil(Dims.N_bothz / bz_max);
                B_z_chunk = ceil(Dims.N_bothz / n_chunks);
            end
        end
    end
    IterStrategy = 'Chunk_bothz';
elseif vfoptions.lowmemory == 1
    is_cuda_lm1 = (exist('OCTAVE_VERSION', 'builtin') == 0) && ~ismac() ...
        && ~isappdata(0, 'VFI_FORCE_CPU') ...
        && (isa(d_gridvals, 'gpuArray') || isa(z_gridvals_J, 'gpuArray') ...
            || (exist('gpuDeviceCount', 'file') ~= 0 && gpuDeviceCount > 0));
    if is_cuda_lm1 && (Dims.slice_elems_1z >= 5e7)
        if Dims.has_e; IterStrategy = 'Loop_bothz_e';
        else;          IterStrategy = 'Loop_bothz'; end
    elseif Dims.has_e; IterStrategy = 'Loop_e';
    elseif Dims.has_semiz && Dims.has_z; IterStrategy = 'Loop_z_parallel_semiz';
    else; IterStrategy = 'Loop_bothz'; end
elseif vfoptions.lowmemory == 2
    if Dims.has_e && Dims.has_semiz && Dims.has_z; IterStrategy = 'Loop_z_parallel_semiz_e';
    elseif Dims.has_e; IterStrategy = 'Loop_bothz_e';
    elseif Dims.has_semiz && Dims.has_z; IterStrategy = 'Loop_bothz';
    else; error('Invalid lowmemory=2 for this shock combination.'); end
elseif vfoptions.lowmemory == 3
    if Dims.has_e && Dims.has_semiz && Dims.has_z; IterStrategy = 'Loop_bothz_e';
    else; error('Invalid lowmemory=3 for this shock combination.'); end
end

% Collapse Chunk_bothz cleanly to Full (B_z == N_bothz) or Loop_bothz (B_z == 1)
if strcmp(IterStrategy, 'Chunk_bothz')
    if B_z_chunk >= Dims.N_bothz
        IterStrategy = 'Full';
    elseif B_z_chunk <= 1
        IterStrategy = 'Loop_bothz';
    end
elseif strcmp(IterStrategy, 'Chunk_bothz_e')
    if B_z_chunk >= Dims.N_bothz
        IterStrategy = 'Loop_e';
    elseif B_z_chunk <= 1
        IterStrategy = 'Loop_bothz_e';
    end
end

ones_z  = ones(1, length(n_z));
ones_bz = ones(1, length(Dims.n_bothz)); if ~Dims.has_bothz; ones_bz = 0; end
Dims.z_batch_size = Dims.N_bothz;

switch IterStrategy
    case 'Full'
        Dims.N_z_iter = 1;            Dims.N_z_slice = Dims.N_bothz; Dims.z_mode = 0; Dims.spec_n_bz = Dims.special_n_bothz;
        Dims.N_e_iter = 1;            Dims.N_e_slice = Dims.N_e;     Dims.e_mode = 0; Dims.spec_n_e  = Dims.special_n_e;
        Dims.z_batch_size = Dims.N_bothz;
    case 'Chunk_bothz'
        Dims.N_z_iter = ceil(Dims.N_bothz / B_z_chunk); Dims.N_z_slice = B_z_chunk; Dims.z_mode = 3; Dims.spec_n_bz = Dims.special_n_bothz;
        Dims.N_e_iter = 1;            Dims.N_e_slice = Dims.N_e;     Dims.e_mode = 0; Dims.spec_n_e  = Dims.special_n_e;
        Dims.z_batch_size = B_z_chunk;
    case 'Chunk_bothz_e'
        Dims.N_z_iter = ceil(Dims.N_bothz / B_z_chunk); Dims.N_z_slice = B_z_chunk; Dims.z_mode = 3; Dims.spec_n_bz = Dims.special_n_bothz;
        Dims.N_e_iter = Dims.N_e;     Dims.N_e_slice = 1;            Dims.e_mode = 1; Dims.spec_n_e  = ones(1, length(Dims.n_e));
        Dims.z_batch_size = B_z_chunk;
    case 'Loop_e'
        Dims.N_z_iter = 1;            Dims.N_z_slice = Dims.N_bothz; Dims.z_mode = 0; Dims.spec_n_bz = Dims.special_n_bothz;
        Dims.N_e_iter = Dims.N_e;     Dims.N_e_slice = 1;            Dims.e_mode = 1; Dims.spec_n_e  = ones(1, length(Dims.n_e));
        Dims.z_batch_size = Dims.N_bothz;
    case 'Loop_z_parallel_semiz'
        Dims.N_z_iter = Dims.N_z;     Dims.N_z_slice = Dims.N_semiz; Dims.z_mode = 1; Dims.spec_n_bz = [Dims.n_semiz, ones_z];
        Dims.N_e_iter = 1;            Dims.N_e_slice = Dims.N_e;     Dims.e_mode = 0; Dims.spec_n_e  = Dims.special_n_e;
        Dims.z_batch_size = Dims.N_semiz;
    case 'Loop_z_parallel_semiz_e'
        Dims.N_z_iter = Dims.N_z;     Dims.N_z_slice = Dims.N_semiz; Dims.z_mode = 1; Dims.spec_n_bz = [Dims.n_semiz, ones_z];
        Dims.N_e_iter = Dims.N_e;     Dims.N_e_slice = 1;            Dims.e_mode = 1; Dims.spec_n_e  = ones(1, length(Dims.n_e));
        Dims.z_batch_size = Dims.N_semiz;
    case 'Loop_bothz'
        Dims.N_z_iter = Dims.N_bothz; Dims.N_z_slice = 1;            Dims.z_mode = 2; Dims.spec_n_bz = ones_bz;
        Dims.N_e_iter = 1;            Dims.N_e_slice = Dims.N_e;     Dims.e_mode = 0; Dims.spec_n_e  = Dims.special_n_e;
        Dims.z_batch_size = 1;
    case 'Loop_bothz_e'
        Dims.N_z_iter = Dims.N_bothz; Dims.N_z_slice = 1;            Dims.z_mode = 2; Dims.spec_n_bz = ones_bz;
        Dims.N_e_iter = Dims.N_e;     Dims.N_e_slice = 1;            Dims.e_mode = 1; Dims.spec_n_e  = ones(1, length(Dims.n_e));
        Dims.z_batch_size = 1;
end

% --- 7. Synthesized Grids (d12_gridvals, bothz_gridvals_J, ExpAsset & RiskyAsset grids) ---
if Dims.risky_flag
    d_grid = vfi_gpu(vfoptions.d_grid(:));
    s1 = sum(Dims.n_d1(Dims.n_d1 > 0));
    s2 = s1 + sum(Dims.n_d2(Dims.n_d2 > 0));
    s3 = s2 + sum(Dims.n_d3(Dims.n_d3 > 0));

    d1_grid = d_grid(1:s1);
    d2_grid = d_grid(s1+1:s2);
    d3_grid = d_grid(s2+1:s3);
    d4_grid = d_grid(s3+1:end);

    Grids.d23_grid = [d2_grid; d3_grid];
    if Dims.N_d4 > 1
        n_d134 = [Dims.n_d13(Dims.n_d13 > 0), Dims.n_d4];
        d134_gv = CreateGridvals(n_d134, [d1_grid; d3_grid; d4_grid], 1);
        Grids.d12_gridvals = reshape(d134_gv, [Dims.N_d_inner, Dims.N_d_outer, size(d134_gv, 2)]);
    else
        Grids.d12_gridvals = CreateGridvals(Dims.n_d13, [d1_grid; d3_grid], 1);
    end

    if sum(Dims.n_a1) > 0
        if sum(Dims.n_a1) > 0; Grids.a1_gridvals = CreateGridvals(Dims.n_a1, vfi_gpu(vfoptions.a1_grid), 1); else; Grids.a1_gridvals = vfi_gpu([]); end
    else
        Grids.a1_gridvals = vfi_gpu([]);
    end
    Grids.a2_grid     = vfi_gpu(vfoptions.a2_grid(:));
    Grids.a2_gridvals = CreateGridvals(Dims.n_a2, Grids.a2_grid, 1);
    Grids.u_gridvals  = CreateGridvals(vfoptions.n_u, vfi_gpu(vfoptions.u_grid), 1);
    Dims.N_u          = max(prod(vfoptions.n_u), 1);

    l_d23_len = length(Dims.n_d23(Dims.n_d23 > 0));
    l_u_len   = length(vfoptions.n_u(vfoptions.n_u > 0));
    temp_args = getAnonymousFnInputNames(vfoptions.aprimeFn);
    if length(temp_args) > (l_d23_len + l_u_len)
        Dims.aprimeFnParamNames = temp_args(l_d23_len + l_u_len + 1 : end);
    else
        Dims.aprimeFnParamNames = {};
    end
elseif Dims.N_d_outer > 1 && ~isempty(d_gridvals)
    Grids.d12_gridvals = reshape(d_gridvals, [Dims.N_d_inner, Dims.N_d_outer, size(d_gridvals, 2)]);
else
    Grids.d12_gridvals = d_gridvals;
end

if Dims.has_semiz && Dims.has_z
    rep_semiz = repmat(vfoptions.semiz_gridvals_J, [Dims.N_z, 1, 1]);
    rep_z     = repelem(z_gridvals_J, Dims.N_semiz, 1);
    Grids.bothz_gridvals_J = [rep_semiz, rep_z];
elseif Dims.has_semiz
    Grids.bothz_gridvals_J = vfoptions.semiz_gridvals_J;
else
    Grids.bothz_gridvals_J = z_gridvals_J;
end

if Dims.exp_flag > 0
    if sum(Dims.n_a1) > 0; Grids.a1_gridvals = CreateGridvals(Dims.n_a1, vfi_gpu(vfoptions.a1_grid), 1); else; Grids.a1_gridvals = vfi_gpu([]); end
    Grids.a2_gridvals = CreateGridvals(Dims.n_a2, vfi_gpu(vfoptions.a2_grid), 1);
    Grids.d2_gridvals = CreateGridvals(Dims.n_d2, vfi_gpu(vfoptions.d2_grid), 1);
    if Dims.exp_flag == 6
        Grids.u_gridvals = CreateGridvals(vfoptions.n_u, vfi_gpu(vfoptions.u_grid), 1);
    end

    l_d2_len = length(Dims.n_d2); if sum(Dims.n_d2) == 0; l_d2_len = 0; end
    l_a2_len = length(Dims.n_a2); if sum(Dims.n_a2) == 0; l_a2_len = 0; end
    l_z_len  = length(n_z);       if sum(n_z) == 0;       l_z_len = 0;  end
    l_e_len  = length(Dims.n_e);  if sum(Dims.n_e) == 0;  l_e_len = 0;  end
    l_sz_len = length(Dims.n_semiz); if sum(Dims.n_semiz) == 0; l_sz_len = 0; end
    if isfield(vfoptions, 'n_u') && sum(vfoptions.n_u) > 0; l_u_len = length(vfoptions.n_u); else; l_u_len = 0; end

    if Dims.exp_flag == 3 || Dims.exp_flag == 4; num_state_args = l_d2_len + l_a2_len + l_z_len + l_e_len + (l_a2_len >= 2);
    elseif Dims.exp_flag == 2; num_state_args = l_d2_len + l_a2_len + l_z_len + (l_a2_len >= 2);
    elseif Dims.exp_flag == 5; num_state_args = l_d2_len + l_a2_len + l_sz_len + (l_a2_len >= 2);
    elseif Dims.exp_flag == 6; num_state_args = l_d2_len + l_a2_len + l_u_len + (l_a2_len >= 2);
    else; num_state_args = l_d2_len + l_a2_len + (l_a2_len >= 2); end

    temp_args = getAnonymousFnInputNames(vfoptions.aprimeFn);
    if length(temp_args) > num_state_args
        Dims.aprimeFnParamNames = temp_args(num_state_args + 1 : end);
    else
        Dims.aprimeFnParamNames = {};
    end

    if Dims.exp_flag == 3 || Dims.exp_flag == 4
        Dims.N_e_interp = Dims.N_e;
    else
        Dims.N_e_interp = 1;
    end
end

% --- 8. Divide and Conquer (initialized in Step 6 above) ---

% --- 9. Exotic Preferences (Quasi-Hyperbolic & Epstein-Zin) ---
Dims.qh_mode = 0; % 0 = None, 1 = Naive QH, 2 = Sophisticated QH
Dims.beta0   = 1;
Dims.ez_flag = 0;

if nargin >= 8 && ~isempty(Parameters)
    if strcmp(vfoptions.exoticpreferences, 'QuasiHyperbolic')
        if iscell(vfoptions.QHadditionaldiscount)
            Dims.beta0 = prod(CreateVectorFromParams(Parameters, vfoptions.QHadditionaldiscount, 1));
        else
            Dims.beta0 = Parameters.(vfoptions.QHadditionaldiscount);
        end
        if strcmp(vfoptions.quasi_hyperbolic, 'Naive')
            Dims.qh_mode = 1;
        elseif strcmp(vfoptions.quasi_hyperbolic, 'Sophisticated')
            Dims.qh_mode = 2;
        else
            error('vfoptions.quasi_hyperbolic must be Naive or Sophisticated');
        end
    end
    if strcmp(vfoptions.exoticpreferences, 'EpsteinZin')
        Dims.ez_flag = 1;
        if ~isfield(vfoptions, 'EZriskaversion')
            error('When using Epstein-Zin preferences you must declare vfoptions.EZriskaversion');
        end
        if ~isfield(vfoptions, 'EZutils'); vfoptions.EZutils = 1; end
        if vfoptions.EZutils == 1
            if ~isfield(vfoptions, 'EZpositiveutility'); vfoptions.EZpositiveutility = 0; end
        else
            if ~isfield(vfoptions, 'EZeis')
                error('When using traditional Epstein-Zin preferences you must declare vfoptions.EZeis');
            end
        end
        if ~isfield(vfoptions, 'EZoneminusbeta'); vfoptions.EZoneminusbeta = 0; end

        if isfield(vfoptions, 'survivalprobability')
            sj = Parameters.(vfoptions.survivalprobability);
        elseif isfield(vfoptions, 'WarmGlowBequestsFn')
            sj = ones(N_j, 1); sj(end) = 0;
        else
            sj = ones(N_j, 1);
        end
        Dims.sj = sj(:);

        if isfield(vfoptions, 'WarmGlowBequestsFn')
            Dims.warmglow = 1;
            l_a_wg = length(n_a);
            if Dims.risky_flag; l_a_wg = length(Dims.n_a2); end
            temp_wg = getAnonymousFnInputNames(vfoptions.WarmGlowBequestsFn);
            Dims.WarmGlowParamNames = {temp_wg{l_a_wg+1:end}};
        else
            Dims.warmglow = 0;
            Dims.WarmGlowParamNames = {};
        end

        crisk = Parameters.(vfoptions.EZriskaversion);
        if vfoptions.EZutils == 0
            ceis = Parameters.(vfoptions.EZeis);
            ezc1 = 1; ezc2 = 1 - 1./ceis; ezc3 = 1; ezc4 = 1;
            ezc5 = 1 - crisk; ezc6 = (1 - 1./ceis)./(1 - crisk); ezc7 = 1./(1 - 1./ceis);
        else
            ezc1 = 1; ezc2 = 1;
            if vfoptions.EZpositiveutility == 1
                ezc3 = 1; ezc4 = 1; ezc5 = 1 - crisk; ezc6 = 1./(1 - crisk);
            else
                ezc3 = -1; ezc4 = -1; ezc5 = 1 + crisk; ezc6 = 1./(1 + crisk);
            end
            ezc7 = 1;
        end

        if isfield(vfoptions, 'EZmortalityriskaversion')
            mrisk = Parameters.(vfoptions.EZmortalityriskaversion);
            if vfoptions.EZutils == 0
                ezc6 = (1 - 1./ceis)./(1 - mrisk); ezc8 = (1 - mrisk)./(1 - crisk);
            elseif vfoptions.EZpositiveutility == 1
                ezc6 = 1./(1 - mrisk); ezc8 = (1 - mrisk)./(1 - crisk);
            else
                ezc6 = 1./(1 + mrisk); ezc8 = (1 + mrisk)./(1 + crisk);
            end
        else
            ezc8 = 1;
        end

        Dims.ezc1 = ezc1;
        Dims.ezc2 = ezc2(:) .* ones(N_j, 1);
        Dims.ezc3 = ezc3;
        Dims.ezc4 = ezc4;
        Dims.ezc5 = ezc5(:) .* ones(N_j, 1);
        Dims.ezc6 = ezc6(:) .* ones(N_j, 1);
        Dims.ezc7 = ezc7(:) .* ones(N_j, 1);
        Dims.ezc8 = ezc8(:) .* ones(N_j, 1);
        Dims.ezc9 = 1; if Dims.ezc7(1) < 0; Dims.ezc9 = -1; end
        Dims.EZoneminusbeta = vfoptions.EZoneminusbeta;
    end
end

end
