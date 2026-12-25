function EV = compute_expected_value_3d(V_next, pi_z, a2primeIndex, a2primeProbs, N_d2, N_a1, N_a2, N_z)
% 1. Contract over zprime FIRST on the compact [N_a, N_z] state space (208 KB in L2 cache!)
if any(isinf(V_next(:)))
    % Exact preservation of 0 * (-Inf) == 0 transition probability semantics
    EV_state = zeros(size(V_next), class(V_next));
    for z_c = 1:N_z
        pz = pi_z(z_c, :);
        nz = (pz ~= 0);
        if any(nz)
            EV_state(:, z_c) = V_next(:, nz) * pz(nz).';
        end
    end
else
    % Single BLAS DGEMM on [N_a, N_z] x [N_z, N_z] -- microsecond execution!
    EV_state = V_next * pi_z.';
end

% 2. Gather [N_d2*N_a1, N_a2, N_z] in 3D (NO 4th zprime dimension needed!)
% Linear index into EV_state([N_a1*N_a2, N_z]): a1' + N_a1*(a2'_idx - 1) + N_a1*N_a2*(z - 1)
z_offset  = reshape((0:N_z-1) * (N_a1 * N_a2), [1, 1, N_z]);
base_low  = N_a1 * (a2primeIndex - 1) + z_offset; % [N_d2, N_a2, N_z]
base_high = base_low + N_a1;                      % [N_d2, N_a2, N_z]

% Expand across a1' = 1:N_a1 via native implicit expansion (zero bsxfun / zero probs_4d allocation)
a1_vec   = reshape(1:N_a1, [1, N_a1, 1, 1]);
idx_low  = reshape(reshape(base_low,  [N_d2, 1, N_a2, N_z]) + a1_vec, [N_d2 * N_a1, N_a2, N_z]);
idx_high = reshape(reshape(base_high, [N_d2, 1, N_a2, N_z]) + a1_vec, [N_d2 * N_a1, N_a2, N_z]);

Vlower = reshape(EV_state(idx_low),  [N_d2, N_a1, N_a2, N_z]);
Vupper = reshape(EV_state(idx_high), [N_d2, N_a1, N_a2, N_z]);
prob_w = reshape(a2primeProbs,       [N_d2, 1,    N_a2, N_z]);

if ~any(isinf(EV_state(:)))
    EV_interp = prob_w .* Vlower + (1 - prob_w) .* Vupper;
else
    c_lo = prob_w .* Vlower;
    c_hi = (1 - prob_w) .* Vupper;
    z_lo = (prob_w == 0) .* ones(1, N_a1, 1, 1);
    z_hi = (prob_w == 1) .* ones(1, N_a1, 1, 1);
    c_lo(z_lo > 0) = 0;
    c_hi(z_hi > 0) = 0;
    EV_interp = c_lo + c_hi;
    same_v = (Vlower == Vupper);
    if any(same_v(:))
        EV_interp(same_v) = Vupper(same_v);
    end
end
EV = reshape(EV_interp, [N_d2 * N_a1, N_a2, N_z]);


end
