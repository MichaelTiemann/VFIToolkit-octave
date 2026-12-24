function test_ufhorz_zchunk_and_pool_parity()
%TEST_UFHORZ_ZCHUNK_AND_POOL_PARITY Self-contained z-chunk, broadcast & Octave worker-pool parity gate.

t_all = tic;
here = fileparts(mfilename('fullpath'));
vfi_oct_root = fileparts(here);
if exist('OCTAVE_VERSION', 'builtin') ~= 0
    addpath(vfi_oct_root);
    VFIToolkit_Octave_Setup({'FORCE_VECTORIZED'}, true);
    warning('off', 'Octave:divide-by-zero');
end
igw_mat_dir = fullfile(fileparts(vfi_oct_root), 'VFIToolkit-matlab');
if exist(igw_mat_dir, 'dir') == 7 && exist('CreateGridvals', 'file') == 0
    addpath(genpath(fullfile(igw_mat_dir, 'SubCodes')));
end
vfi_vectorized_registry('add', {'FORCE_VECTORIZED'});
cleanup_pool = onCleanup(@() stop_pool_quiet_local());

% 1. Case-1 2-Asset + Bound-1.0 Inline Closure + Omitted-State Broadcast + DC2A (N_z=7, B_z=3 -> [3,3,1])
n_d = [3, 2]; n_a = [11, 4]; n_z = 7; N_j = 4;
d_grid = [linspace(0.1, 0.9, n_d(1))'; linspace(0.0, 0.4, n_d(2))'];
a_grid = [linspace(0.0, 10.0, n_a(1))'; linspace(1.0, 4.0, n_a(2))'];
z_grid = linspace(-0.4, 0.4, n_z)';
pi_z   = toeplitz([0.55, 0.20, 0.10, 0.06, 0.04, 0.03, 0.02]);
pi_z   = pi_z ./ sum(pi_z, 2);
Params = struct('beta', 0.95, 'r', 0.04, 'gamma', 2.0, 'delta_h', 0.08);
cap_th = 1.0;

Ret_2A_Inline = @(d1, d2, a1p, a2p, a1, a2, z, r, gamma) ...
    ((max((1 + r) .* a1 + exp(z) .* cap_th .* d1 - d2 - a1p - 0.35 .* (a2p - 0.95 .* a2), 0)) .^ (1 - gamma)) ./ (1 - gamma) ...
    - 0.25 .* (d1 .^ 2) + 0.1 .* log(a2);
[uw_inline, ok_inline] = vfi_unwrap_fn_for_worker(Ret_2A_Inline);
assert(ischar(uw_inline) && ok_inline, 'Inline scalar-capture closure should unwrap for pool workers.');

Ret_2A_Subfn = @(d1, d2, a1p, a2p, a1, a2, z, r, gamma) ...
    local_crra_2a(d1, d2, a1p, a2p, a1, a2, 1.0, z, r, gamma);
[~, ok_subfn] = vfi_unwrap_fn_for_worker(Ret_2A_Subfn);
assert(~ok_subfn, 'Private file-local subfunction closure must set can_pool = false.');

[V_c1, P_c1] = ValueFnIter_Case1_FHorz(n_d, n_a, n_z, N_j, d_grid, a_grid, z_grid, pi_z, Ret_2A_Inline, Params, {'beta'}, [], struct('lowmemory', 1, 'verbose', 0));
[V_c3, P_c3] = ValueFnIter_Case1_FHorz(n_d, n_a, n_z, N_j, d_grid, a_grid, z_grid, pi_z, Ret_2A_Inline, Params, {'beta'}, [], struct('lowmemory', 0, 'z_batch_size', 3, 'verbose', 0));
[V_cf, P_cf] = ValueFnIter_Case1_FHorz(n_d, n_a, n_z, N_j, d_grid, a_grid, z_grid, pi_z, Ret_2A_Inline, Params, {'beta'}, [], struct('lowmemory', 0, 'z_batch_size', 7, 'verbose', 0));
[V_d3, P_d3] = ValueFnIter_Case1_FHorz(n_d, n_a, n_z, N_j, d_grid, a_grid, z_grid, pi_z, Ret_2A_Inline, Params, {'beta'}, [], struct('lowmemory', 0, 'z_batch_size', 3, 'divideandconquer', 1, 'verbose', 0));

assert_parity_local('Case1 B_z=3 vs B_z=1', V_c3, P_c3, V_c1, P_c1);
assert_parity_local('Case1 Full vs B_z=1',  V_cf, P_cf, V_c1, P_c1);
assert_parity_local('DC2A B_z=3 vs Case1',  V_d3, P_d3, V_c1, P_c1);

Ret_2A_Sing = @(d1, d2, a1p, a2p, a1, a2, z, r, gamma) ...
    local_crra_2a_no_a2(d1, d2, a1p, a2p, a1, a2, 1.0, z, r, gamma);
[V_s1, P_s1] = ValueFnIter_Case1_FHorz(n_d, n_a, n_z, N_j, d_grid, a_grid, z_grid, pi_z, Ret_2A_Sing, Params, {'beta'}, [], struct('lowmemory', 1, 'verbose', 0));
[V_s3, P_s3] = ValueFnIter_Case1_FHorz(n_d, n_a, n_z, N_j, d_grid, a_grid, z_grid, pi_z, Ret_2A_Sing, Params, {'beta'}, [], struct('lowmemory', 0, 'z_batch_size', 3, 'verbose', 0));
assert_parity_local('Case1 Omitted-State B_z=3 vs B_z=1', V_s3, P_s3, V_s1, P_s1);

% 2. 5D Experience-Asset + i.i.d. e + ExpAsset_DC1 + SemiExo pi_semiz_az
n_d_e = [3, 2, 4]; n_a_e = [11, 3, 5];
d_grid_e = [linspace(0.2, 0.8, 3)'; linspace(0.0, 0.3, 2)'; linspace(0.0, 0.6, 4)'];
a_grid_e = [linspace(0.0, 8.0, 11)'; linspace(1.0, 3.0, 3)'; linspace(0.8, 1.6, 5)'];
apFn = @(d_inv, a2, delta_h) (1 - delta_h) .* a2 + d_inv;

Ret_Exp_Inline = @(d1, d2, d3, a1p, h1p, a1, h1, th, z, e, r, gamma) ...
    ((max((1 + r) .* a1 + exp(z + 0.1 .* e) .* th .* d1 - d2 - 0.5 .* d3 - a1p - 0.30 .* (h1p - 0.95 .* h1), 0)) .^ (1 - gamma)) ./ (1 - gamma) ...
    - 0.20 .* (d1 .^ 2) + 0.12 .* log(h1 .* th);

vfo_eb = struct('experienceasset', 1, 'aprimeFn', apFn, 'n_e', 2, 'e_grid', [-0.2; 0.2], 'pi_e', [0.5; 0.5], 'verbose', 0);
vfo_e1 = vfo_eb; vfo_e1.lowmemory = 1;
vfo_e3 = vfo_eb; vfo_e3.lowmemory = 0; vfo_e3.z_batch_size = 3;
vfo_ed = vfo_e3; vfo_ed.divideandconquer = 1;
[V_e1, P_e1] = ValueFnIter_Case1_FHorz(n_d_e, n_a_e, n_z, N_j, d_grid_e, a_grid_e, z_grid, pi_z, Ret_Exp_Inline, Params, {'beta'}, [], vfo_e1);
[V_e3, P_e3] = ValueFnIter_Case1_FHorz(n_d_e, n_a_e, n_z, N_j, d_grid_e, a_grid_e, z_grid, pi_z, Ret_Exp_Inline, Params, {'beta'}, [], vfo_e3);
[V_ed, P_ed] = ValueFnIter_Case1_FHorz(n_d_e, n_a_e, n_z, N_j, d_grid_e, a_grid_e, z_grid, pi_z, Ret_Exp_Inline, Params, {'beta'}, [], vfo_ed);
assert_parity_local('ExpAsset+e B_z=3 vs Loop_e',      V_e3, P_e3, V_e1, P_e1);
assert_parity_local('ExpAsset_DC2A+e B_z=3 vs Loop_e', V_ed, P_ed, V_e1, P_e1);

N_a1_tot = prod(n_a_e(1:2)); N_sz = 2; N_d_sz = 2;
n_d_sz = [3, 4, N_d_sz]; d_grid_sz = [linspace(0.2, 0.8, 3)'; linspace(0.0, 0.6, 4)'; (1:N_d_sz)'];
pi_az = zeros(N_a1_tot, N_sz, N_sz, n_z, N_d_sz, N_j);
for d_k = 1:N_d_sz
    pi_az(:, 1, 1, :, d_k, :) = 1 - 0.25 * d_k; pi_az(:, 1, 2, :, d_k, :) = 0.25 * d_k;
    pi_az(:, 2, 1, :, d_k, :) = 0.15;           pi_az(:, 2, 2, :, d_k, :) = 0.85;
end
Ret_SZ_Inline = @(d1, d_inv, d_sz, a1p, h1p, a1, h1, th, sz, z, r, gamma) ...
    ((max((1 + r) .* a1 + exp(z + 0.15 .* sz) .* th .* d1 - 0.05 .* d_sz - 0.5 .* d_inv - a1p - 0.30 .* (h1p - 0.95 .* h1), 0)) .^ (1 - gamma)) ./ (1 - gamma) ...
    - 0.20 .* (d1 .^ 2) + 0.12 .* log(h1 .* th);
[~, ok_sz] = vfi_unwrap_fn_for_worker(Ret_SZ_Inline);
assert(ok_sz, 'Ret_SZ_Inline must be pool-serializable.');

vfo_sz = struct('experienceasset', 1, 'aprimeFn', apFn, 'n_semiz', N_sz, 'semiz_grid', [0; 1], ...
    'l_dsemiz', 1, 'pi_semiz_az', pi_az, 'lowmemory', 0, 'z_batch_size', 5, 'verbose', 0);
[V_sz0, P_sz0] = ValueFnIter_Case1_FHorz(n_d_sz, n_a_e, n_z, N_j, d_grid_sz, a_grid_e, z_grid, pi_z, Ret_SZ_Inline, Params, {'beta'}, [], vfo_sz);

% 3. Persistent GNU Octave RAMDisk Worker Pool Checks
if exist('OCTAVE_VERSION', 'builtin') ~= 0
    ram_dir = vfi_ramdisk('ensure', 512);
    vfi_pool('ensure', 3, ram_dir);
    [V_cp, P_cp] = ValueFnIter_Case1_FHorz(n_d, n_a, n_z, N_j, d_grid, a_grid, z_grid, pi_z, Ret_2A_Inline, Params, {'beta'}, [], struct('lowmemory', 0, 'verbose', 0));
    assert_parity_local('Case1 Pool(3w) vs Serial', V_cp, P_cp, V_c1, P_c1);

    [V_szp, P_szp] = ValueFnIter_Case1_FHorz(n_d_sz, n_a_e, n_z, N_j, d_grid_sz, a_grid_e, z_grid, pi_z, Ret_SZ_Inline, Params, {'beta'}, [], vfo_sz);
    assert_parity_local('ExpAsset+pi_semiz_az Pool(3w) vs Serial', V_szp, P_szp, V_sz0, P_sz0);

    % Verify local-subfunction closure falls back cleanly in-process without crashing active pool
    [V_sub, P_sub] = ValueFnIter_Case1_FHorz(n_d, n_a, n_z, N_j, d_grid, a_grid, z_grid, pi_z, Ret_2A_Subfn, Params, {'beta'}, [], struct('lowmemory', 0, 'verbose', 0));
    assert_parity_local('Case1 Local-Subfn Fallback vs Pool', V_sub, P_sub, V_cp, P_cp);
end

fprintf('[PASS] test_ufhorz_zchunk_and_pool_parity completed in %.2fs\n', toc(t_all));
end

function F = local_crra_2a(d1, d2, a1p, a2p, a1, a2, th, z, r, gamma)
c = (1 + r) .* a1 + exp(z) .* th .* d1 - d2 - a1p - 0.35 .* (a2p - 0.95 .* a2);
c_pos = max(c, 1e-12);
F = (c_pos .^ (1 - gamma)) ./ (1 - gamma) - 0.25 .* (d1 .^ 2) + 0.1 .* log(a2);
F(c <= 0) = -Inf;
end

function F = local_crra_2a_no_a2(d1, d2, a1p, a2p, a1, ~, th, z, r, gamma)
c = (1 + r) .* a1 + exp(z) .* th .* d1 - d2 - a1p - 0.35 .* a2p;
c_pos = max(c, 1e-12);
F = (c_pos .^ (1 - gamma)) ./ (1 - gamma) - 0.25 .* (d1 .^ 2);
F(c <= 0) = -Inf;
end

function assert_parity_local(lbl, V_a, P_a, V_b, P_b)
va = double(gather(V_a)); vb = double(gather(V_b));
pa = double(gather(P_a)); pb = double(gather(P_b));
v_diff = abs(va - vb);
v_diff(isinf(va) & isinf(vb) & (sign(va) == sign(vb))) = 0;
max_v = max(v_diff(:)); max_p = max(abs(pa(:) - pb(:)));
fprintf('  [CHECK] %-42s | max|dV| = %.3e | max|dPol| = %d\n', lbl, max_v, max_p);
assert(max_v < 1e-13, sprintf('%s failed V parity: %.3e', lbl, max_v));
assert(max_p == 0,    sprintf('%s failed Policy parity: %d', lbl, max_p));
end

function stop_pool_quiet_local()
if exist('OCTAVE_VERSION', 'builtin') ~= 0 && exist('vfi_pool', 'file') ~= 0
    try; vfi_pool('stop'); catch; end
end
end
