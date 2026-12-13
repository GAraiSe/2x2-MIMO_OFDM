function replot_from_mat(profiles, show_fig)
% REPLOT_FROM_MAT  Vẽ lại toàn bộ đồ thị 300 dpi từ các file results_*.mat đã có (không cần chạy lại mô phỏng).
%
% Cách chạy trong MATLAB Command Window:
%   replot_from_mat                  % Vẽ lại cả 3 profile ('main', 'flat', 'long'), chỉ lưu PNG
%   replot_from_mat({'main'}, true)  % Vẽ lại riêng 'main' và mở cửa sổ xem trước

    root_dir = fileparts(mfilename('fullpath'));
    addpath(root_dir);
    outdir = fullfile(root_dir, 'results');

    if nargin < 1 || isempty(profiles)
        profiles = {'main', 'flat', 'long'};
    elseif ischar(profiles) || isstring(profiles)
        profiles = {char(profiles)};
    end
    if nargin < 2 || isempty(show_fig)
        show_fig = false;
    end

    for k = 1:numel(profiles)
        p = char(profiles{k});
        mat_path = fullfile(outdir, sprintf('results_%s.mat', p));
        if ~exist(mat_path, 'file')
            fprintf('[SKIP] Khong tim thay: %s\n', mat_path);
            continue;
        end
        fprintf('\n--- Dang ve lai 4 do thi cho profile ''%s'' ---\n', p);
        S = load(mat_path, 'results');
        r = S.results;
        plot_all_results(r.config, r.mmse, r.zf, r.siso, r.constellation, outdir, show_fig);
    end
    fprintf('\nHoan thanh ve lai do thi trong: %s\n', outdir);
end
