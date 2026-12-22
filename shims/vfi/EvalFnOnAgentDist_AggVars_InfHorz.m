function AggVars = EvalFnOnAgentDist_AggVars_InfHorz(StationaryDist, Policy, FnsToEvaluate, Parameters, FnsToEvaluateParamNames, n_d, n_a, n_z, d_grid, a_grid, z_grid, simoptions, varargin)
%EVALFNONAGENTDIST_AGGVARS_INFHORZ Cross-backend wrapper normalizing [N_a, N_z] Policy when n_d == 0, l_a == 1.
%   Stock EvalFnOnAgentDist_AggVars_InfHorz_CPU -> CreateGridvals_Policy requires leading row dimension
%   size(Policy, 1) == l_d + l_a (= 1), whereas uinfhorz/ValueFnIter_InfHorz returns [N_a, N_z].

if ~exist('simoptions', 'var') || isempty(simoptions)
    simoptions = struct();
end

has_d = ~isempty(n_d) && (n_d(1) > 0);
l_a   = length(n_a);
N_a   = prod(n_a);
N_z   = max(1, prod(n_z));

if ~has_d && (l_a == 1) && ~isstruct(StationaryDist) && (numel(Policy) == N_a * N_z) && (size(Policy, 1) ~= 1)
    if prod(n_z) > 0
        Policy = reshape(Policy, [1, n_a, n_z]);
    else
        Policy = reshape(Policy, [1, n_a]);
    end
end

persistent stock_agg_fn
if isempty(stock_agg_fn)
    here_dir = fileparts(mfilename('fullpath'));
    all_hits = which('EvalFnOnAgentDist_AggVars_InfHorz', '-all');
    if ischar(all_hits), all_hits = {all_hits}; end
    for k = 1:numel(all_hits)
        if isempty(strfind(all_hits{k}, here_dir))
            cur_d = pwd();
            cd(fileparts(all_hits{k}));
            stock_agg_fn = @EvalFnOnAgentDist_AggVars_InfHorz;
            cd(cur_d);
            break;
        end
    end
end

AggVars = stock_agg_fn(StationaryDist, Policy, FnsToEvaluate, Parameters, FnsToEvaluateParamNames, ...
    n_d, n_a, n_z, d_grid, a_grid, z_grid, simoptions, varargin{:});
end
