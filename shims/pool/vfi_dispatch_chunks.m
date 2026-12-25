function results = vfi_dispatch_chunks(worker_fn_name, worker_args_cell, ram_dir, num_outs)
% VFI_DISPATCH_CHUNKS Atomic task dispatcher using temp file + atomic rename.
% Safely waves K tasks across ncores live workers when K > ncores (e.g. 2-worker CI runners).

K = numel(worker_args_cell);
results = cell(K, num_outs);
if K == 0
    return;
end

pool_st = vfi_pool('status');
ncores  = pool_st.ncores;

% Sequential fallback if pool is inactive or single-worker
if ~pool_st.active || ncores <= 1
    for idx = 1:K
        args = worker_args_cell{idx};
        if ~isempty(args) && isa(args{1}, 'function_handle')
            args{1} = resolve_fn_name(args{1});
        end
        tmp_out = cell(1, num_outs);
        [tmp_out{:}] = feval(worker_fn_name, args{:});
        for o = 1:num_outs
            results{idx, o} = tmp_out{o};
        end
    end
    return;
end

func = worker_fn_name;
is_vectorized = true;
vec_names = vfi_vectorized_registry('get'); %#ok<NASGU>

% Dispatch in waves of at most ncores tasks so worker IDs never exceed 1..ncores
for batch_start = 1:ncores:K
    batch_end = min(K, batch_start + ncores - 1);
    B         = batch_end - batch_start + 1;

    for w = 1:B
        task_idx = batch_start + w - 1;
        args = worker_args_cell{task_idx};
        if ~isempty(args) && isa(args{1}, 'function_handle')
            args{1} = resolve_fn_name(args{1});
        end
        temp_in  = sprintf('%s/vfi_worker_%d_in_tmp.bin', ram_dir, w);
        in_file  = sprintf('%s/vfi_worker_%d_in.bin', ram_dir, w);
        out_file = sprintf('%s/vfi_worker_%d_out.bin', ram_dir, w);

        % Ensure any stale input/output files are cleared before dropping new task
        if ~isempty(stat(in_file));  delete(in_file);  end
        if ~isempty(stat(out_file)); delete(out_file); end

        save('-binary', temp_in, 'func', 'args', 'is_vectorized', 'num_outs', 'vec_names');
        rename(temp_in, in_file);
    end

    done   = false(B, 1);
    n_done = 0;
    t_wave = tic;

    while n_done < B
        for w = 1:B
            if ~done(w)
                out_file = sprintf('%s/vfi_worker_%d_out.bin', ram_dir, w);
                if ~isempty(stat(out_file))
                    loaded = false;
                    try
                        data = load('-binary', out_file, 'result');
                        delete(out_file);
                        loaded = true;
                    catch
                        % Retry next poll if file is still mid-rename
                    end

                    if loaded
                        % Propagate worker exceptions OUTSIDE try/catch so we never spin forever
                        if isstruct(data.result) && isfield(data.result, 'message')
                            error('Worker %d exception: %s', w, data.result.message);
                        elseif isa(data.result, 'MException')
                            rethrow(data.result);
                        end

                        task_idx = batch_start + w - 1;
                        for o = 1:num_outs
                            results{task_idx, o} = data.result{o};
                        end
                        done(w) = true;
                        n_done = n_done + 1;
                    end
                end
            end
        end
        if n_done < B
            if toc(t_wave) > 120.0
                error('vfi_dispatch_chunks: timed out (>120s) waiting for worker wave (%d/%d done)', n_done, B);
            end
            pause(0.0003);
        end
    end
end

end
