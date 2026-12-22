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
    fn_name  = 'EvalFnOnAgentDist_AggVars_InfHorz';
    here_dir = fileparts(mfilename('fullpath'));
    path_dirs = strsplit(path(), pathsep());
    for k = 1:numel(path_dirs)
        d_k = path_dirs{k};
        if isempty(d_k) || ~isempty(strfind(d_k, here_dir)) %#ok<STREMP>
            continue;
        end
        cand = fullfile(d_k, [fn_name, '.m']);
        if exist(cand, 'file') == 2
            cur_d = pwd();
            c_obj = onCleanup(@() cd(cur_d));
            cd(d_k);
            stock_agg_fn = @EvalFnOnAgentDist_AggVars_InfHorz;
            clear c_obj;
            break;
        end
    end
end

AggVars = stock_agg_fn(StationaryDist, Policy, FnsToEvaluate, Parameters, FnsToEvaluateParamNames, ...
    n_d, n_a, n_z, d_grid, a_grid, z_grid, simoptions, varargin{:});
end
