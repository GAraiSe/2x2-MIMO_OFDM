function plot_all_results(cfg, mmse_rows, zf_rows, siso_rows, const_data, outdir, show_fig)
% PLOT_ALL_RESULTS  Xuất đủ 4 nhóm đồ thị (300 dpi) tiếng Việt có dấu theo Mục 5 kế hoạch (TV5).
%   1) fig1_ber_ser_<profile>.png       : BER & SER của 2x2 MIMO-OFDM (SFBC-MMSE) + lý thuyết AWGN
%   2) fig2_mimo_vs_siso_<profile>.png  : So sánh 2x2 MIMO-OFDM (SFBC-MMSE) vs 1x1 SISO-OFDM Rayleigh
%   3) fig3_mmse_vs_zf_<profile>.png    : So sánh bộ cân bằng SFBC-MMSE vs SFBC-ZF (có tên kênh)
%   4) fig4_constellation_<profile>.png : Biểu đồ chòm sao 16-QAM trước & sau cân bằng tại 5 dB & 20 dB

    if ~exist(outdir, 'dir')
        mkdir(outdir);
    end
    if show_fig
        vis = 'on';
    else
        vis = 'off';
    end

    eb_vals = [mmse_rows.ebn0_db];
    eb_grid = linspace(min(eb_vals), max(eb_vals), 200);
    [th_ber, th_ser] = theoretical_16qam_awgn(eb_grid);
    delays_str = strjoin(arrayfun(@num2str, cfg.delays, 'UniformOutput', false), ', ');
    prof_tag   = sprintf('kênh ''%s'' (trễ [%s])', cfg.profile, delays_str);

    % ==========================================================================
    % ĐỒ THỊ 1 (BẮT BUỘC): BER & SER của 2x2 MIMO-OFDM (SFBC-MMSE)
    % ==========================================================================
    f1 = figure('Visible', vis, 'Color', 'w', 'Position', [80, 80, 960, 560]);
    hold on; grid on; set(gca, 'YScale', 'log', 'FontName', 'Arial');

    plot_curve_with_markers(mmse_rows, 'ber', 'bit_errors', cfg.MIN_BIT_ERRORS, ...
        [0 0.447 0.741], 'o', '-', 'BER 2×2 MIMO-OFDM (SFBC-MMSE)');
    plot_curve_with_markers(mmse_rows, 'ser', 'sym_errors', cfg.MIN_SYM_ERRORS, ...
        [0.850 0.325 0.098], 's', '-', 'SER 2×2 MIMO-OFDM (SFBC-MMSE)');
    semilogy(eb_grid, th_ber, 'k--', 'LineWidth', 1.2, 'DisplayName', 'BER lý thuyết SISO 16-QAM (AWGN)');
    semilogy(eb_grid, th_ser, 'k:',  'LineWidth', 1.2, 'DisplayName', 'SER lý thuyết SISO 16-QAM (AWGN)');
    yline_compat([min(eb_vals), max(eb_vals)], cfg.BER_TARGET);

    hit_m = ebn0_at_target(mmse_rows, 'ber', cfg.BER_TARGET, cfg.MIN_BIT_ERRORS);
    if ~isnan(hit_m)
        plot(hit_m, cfg.BER_TARGET, 'bp', 'MarkerSize', 11, 'MarkerFaceColor', [0 0.447 0.741], ...
            'DisplayName', sprintf('MMSE đạt BER = %g tại %.2f dB', cfg.BER_TARGET, hit_m));
    end
    add_stat_legend_entries(cfg.MIN_BIT_ERRORS);

    xlabel('E_b/N_0 hữu ích (dB) — không tính năng lượng CP', 'FontSize', 11);
    ylabel('Xác suất lỗi (BER / SER)', 'FontSize', 11);
    title(sprintf('Đồ thị 1: BER & SER hệ 2×2 MIMO-OFDM (16-QAM Gray, SFBC-MMSE) — %s', prof_tag), ...
        'FontSize', 11, 'FontWeight', 'bold');
    ylim([1e-5, 1]);
    xlim([min(eb_vals), max(eb_vals)]);
    legend('Location', 'southwest', 'FontSize', 8.8);
    p1 = fullfile(outdir, sprintf('fig1_ber_ser_%s.png', cfg.profile));
    print(f1, p1, '-dpng', '-r300');
    fprintf('[INFO] Da luu Do thi 1 (BER/SER)      : %s\n', p1);
    if ~show_fig, close(f1); end

    % ==========================================================================
    % ĐỒ THỊ 2 (ĐỘ LỢI PHÂN TẬP): 2x2 MIMO-OFDM (SFBC-MMSE) vs 1x1 SISO-OFDM Rayleigh
    % ==========================================================================
    if ~isempty(siso_rows)
        f2 = figure('Visible', vis, 'Color', 'w', 'Position', [100, 100, 960, 560]);
        hold on; grid on; set(gca, 'YScale', 'log', 'FontName', 'Arial');

        plot_curve_with_markers(mmse_rows, 'ber', 'bit_errors', cfg.MIN_BIT_ERRORS, ...
            [0 0.447 0.741], 'o', '-', '2×2 MIMO-OFDM (SFBC-MMSE, Rayleigh)');
        plot_curve_with_markers(siso_rows, 'ber', 'bit_errors', cfg.MIN_BIT_ERRORS, ...
            [0.850 0.325 0.098], '^', '--', '1×1 SISO-OFDM (Rayleigh)');
        semilogy(eb_grid, th_ber, 'k:', 'LineWidth', 1.3, 'DisplayName', 'Lý thuyết SISO 16-QAM (AWGN)');
        yline_compat([min(eb_vals), max(eb_vals)], cfg.BER_TARGET);

        % Độ lợi phân tập tại BER = 1e-2 (cả 2 hệ đều kẹp ngưỡng) và tại BER = 1e-3
        hit_m2 = ebn0_at_target(mmse_rows, 'ber', 1e-2, cfg.MIN_BIT_ERRORS);
        hit_s2 = ebn0_at_target(siso_rows, 'ber', 1e-2, cfg.MIN_BIT_ERRORS);
        if ~isnan(hit_m2) && ~isnan(hit_s2)
            plot([hit_m2, hit_s2], [1e-2, 1e-2], 'k-', 'LineWidth', 1.8, ...
                'DisplayName', sprintf('Độ lợi tại BER = 10^{-2}: %.2f dB (%.2f vs %.2f dB)', ...
                hit_s2 - hit_m2, hit_m2, hit_s2));
        end

        hit_s = ebn0_at_target(siso_rows, 'ber', cfg.BER_TARGET, cfg.MIN_BIT_ERRORS);
        if ~isnan(hit_m) && ~isnan(hit_s)
            plot([hit_m, hit_s], [cfg.BER_TARGET, cfg.BER_TARGET], 'b-', 'LineWidth', 2.0, ...
                'DisplayName', sprintf('Độ lợi tại BER = 10^{-3}: %.2f dB (%.2f vs %.2f dB)', ...
                hit_s - hit_m, hit_m, hit_s));
        elseif ~isnan(hit_m)
            plot(hit_m, cfg.BER_TARGET, 'bp', 'MarkerSize', 11, 'MarkerFaceColor', [0 0.447 0.741], ...
                'DisplayName', sprintf('Tại BER = 10^{-3}: MIMO %.2f dB vs SISO > %.0f dB (lợi > %.1f dB)', ...
                hit_m, max(eb_vals), max(eb_vals) - hit_m));
        end

        xlabel('E_b/N_0 hữu ích (dB)', 'FontSize', 11);
        ylabel('Xác suất lỗi bit (BER)', 'FontSize', 11);
        title(sprintf('Đồ thị 2: So sánh độ lợi phân tập 2×2 MIMO-OFDM vs 1×1 SISO-OFDM — %s', prof_tag), ...
            'FontSize', 11, 'FontWeight', 'bold');
        ylim([1e-5, 1]);
        xlim([min(eb_vals), max(eb_vals)]);
        legend('Location', 'southwest', 'FontSize', 8.8);
        p2 = fullfile(outdir, sprintf('fig2_mimo_vs_siso_%s.png', cfg.profile));
        print(f2, p2, '-dpng', '-r300');
        fprintf('[INFO] Da luu Do thi 2 (MIMO vs SISO) : %s\n', p2);
        if ~show_fig, close(f2); end
    end

    % ==========================================================================
    % ĐỒ THỊ 3 (SO SÁNH BỘ CÂN BẰNG): SFBC-MMSE vs SFBC-ZF
    % ==========================================================================
    if ~isempty(zf_rows)
        f3 = figure('Visible', vis, 'Color', 'w', 'Position', [120, 120, 1200, 540]);

        % Panel trái: BER
        subplot(1, 2, 1); hold on; grid on; set(gca, 'YScale', 'log', 'FontName', 'Arial');
        plot_curve_with_markers(mmse_rows, 'ber', 'bit_errors', cfg.MIN_BIT_ERRORS, ...
            [0 0.447 0.741], 'o', '-', 'BER SFBC-MMSE');
        plot_curve_with_markers(zf_rows,   'ber', 'bit_errors', cfg.MIN_BIT_ERRORS, ...
            [0.929 0.490 0.192], 's', '--', 'BER SFBC-ZF');
        semilogy(eb_grid, th_ber, 'k--', 'LineWidth', 1.1, 'DisplayName', 'BER lý thuyết SISO-AWGN');
        yline_compat([min(eb_vals), max(eb_vals)], cfg.BER_TARGET);
        add_stat_legend_entries(cfg.MIN_BIT_ERRORS);
        xlabel('E_b/N_0 hữu ích (dB)', 'FontSize', 10.5);
        ylabel('Xác suất lỗi bit (BER)', 'FontSize', 11);
        title(sprintf('So sánh BER: MMSE vs ZF (kênh ''%s'')', cfg.profile), 'FontSize', 10.5, 'FontWeight', 'bold');
        ylim([1e-5, 1]); xlim([min(eb_vals), max(eb_vals)]);
        legend('Location', 'southwest', 'FontSize', 8.5);

        % Panel phải: SER
        subplot(1, 2, 2); hold on; grid on; set(gca, 'YScale', 'log', 'FontName', 'Arial');
        plot_curve_with_markers(mmse_rows, 'ser', 'sym_errors', cfg.MIN_SYM_ERRORS, ...
            [0 0.447 0.741], 'o', '-', 'SER SFBC-MMSE');
        plot_curve_with_markers(zf_rows,   'ser', 'sym_errors', cfg.MIN_SYM_ERRORS, ...
            [0.929 0.490 0.192], 's', '--', 'SER SFBC-ZF');
        semilogy(eb_grid, th_ser, 'k--', 'LineWidth', 1.1, 'DisplayName', 'SER lý thuyết SISO-AWGN');
        add_stat_legend_entries(cfg.MIN_SYM_ERRORS);
        xlabel('E_b/N_0 hữu ích (dB)', 'FontSize', 10.5);
        ylabel('Xác suất lỗi ký tự (SER)', 'FontSize', 11);
        title(sprintf('So sánh SER: MMSE vs ZF (kênh ''%s'')', cfg.profile), 'FontSize', 10.5, 'FontWeight', 'bold');
        ylim([1e-5, 1]); xlim([min(eb_vals), max(eb_vals)]);
        legend('Location', 'southwest', 'FontSize', 8.5);

        add_suptitle(sprintf('Đồ thị 3: So sánh bộ cân bằng SFBC-MMSE và SFBC-ZF — %s', prof_tag));

        p3 = fullfile(outdir, sprintf('fig3_mmse_vs_zf_%s.png', cfg.profile));
        print(f3, p3, '-dpng', '-r300');
        fprintf('[INFO] Da luu Do thi 3 (MMSE vs ZF)   : %s\n', p3);
        if ~show_fig, close(f3); end
    end

    % ==========================================================================
    % ĐỒ THỊ 4 (CHÒM SAO 16-QAM): Trước & sau cân bằng MMSE tại 5 dB và 20 dB
    % ==========================================================================
    if ~isempty(const_data)
        n_c = numel(const_data);
        f4 = figure('Visible', vis, 'Color', 'w', 'Position', [140, 50, 980, 430 * n_c]);

        % 16 điểm chòm sao chuẩn Es = 1
        lv = [-3, -1, 1, 3] / sqrt(10.0);
        [II, QQ] = meshgrid(lv, lv);
        ref_pts = II(:) + 1j * QQ(:);

        for c = 1:n_c
            eb_c = const_data(c).ebn0_db;
            raw  = const_data(c).before_eq(:);
            eq   = const_data(c).after_eq(:);

            % Cột trái: Trước cân bằng
            subplot(n_c, 2, 2*(c-1) + 1); hold on; grid on; axis equal; set(gca, 'FontName', 'Arial');
            plot(real(raw), imag(raw), '.', 'Color', [0.35 0.55 0.85], 'MarkerSize', 5, 'DisplayName', 'Ký hiệu thu');
            plot(real(ref_pts), imag(ref_pts), 'r+', 'MarkerSize', 9, 'LineWidth', 1.6, 'DisplayName', '16 điểm chuẩn (E_s = 1)');
            xlim([-2.2, 2.2]); ylim([-2.2, 2.2]);
            xlabel('Trục đồng pha (I)'); ylabel('Trục vuông pha (Q)');
            title(sprintf('Trước cân bằng (E_b/N_0 = %.0f dB)', eb_c), 'FontWeight', 'bold');
            if c == 1, legend('Location', 'northeast', 'FontSize', 8); end

            % Cột phải: Sau cân bằng MMSE
            subplot(n_c, 2, 2*(c-1) + 2); hold on; grid on; axis equal; set(gca, 'FontName', 'Arial');
            plot(real(eq), imag(eq), '.', 'Color', [0 0.447 0.741], 'MarkerSize', 5, 'DisplayName', 'Sau cân bằng MMSE');
            plot(real(ref_pts), imag(ref_pts), 'r+', 'MarkerSize', 9, 'LineWidth', 1.6, 'DisplayName', '16 điểm chuẩn (E_s = 1)');
            xlim([-1.6, 1.6]); ylim([-1.6, 1.6]);
            xlabel('Trục đồng pha (I)'); ylabel('Trục vuông pha (Q)');
            title(sprintf('Sau cân bằng SFBC-MMSE (E_b/N_0 = %.0f dB)', eb_c), 'FontWeight', 'bold');
            if c == 1, legend('Location', 'northeast', 'FontSize', 8); end
        end

        add_suptitle(sprintf('Đồ thị 4: Biểu đồ chòm sao 16-QAM trước và sau cân bằng SFBC-MMSE — %s', prof_tag));

        p4 = fullfile(outdir, sprintf('fig4_constellation_%s.png', cfg.profile));
        print(f4, p4, '-dpng', '-r300');
        fprintf('[INFO] Da luu Do thi 4 (Chom sao)     : %s\n', p4);
        if ~show_fig, close(f4); end
    end
end


function plot_curve_with_markers(rows, yfield, efield, thr, col, mk, ls, label_txt)
    x   = [rows.ebn0_db];
    y   = [rows.(yfield)];
    err = [rows.(efield)];
    ub  = [rows.ub95_zero];

    ok     = err > 0;
    enough = ok & (err >= thr);
    few    = ok & (err < thr);
    zero   = ~ok;

    if any(ok)
        semilogy(x(ok), y(ok), ls, 'Color', col, 'LineWidth', 1.8, 'DisplayName', label_txt);
    end
    if any(enough)
        semilogy(x(enough), y(enough), mk, 'Color', col, 'MarkerFaceColor', col, ...
            'MarkerSize', 6, 'HandleVisibility', 'off');
    end
    if any(few)
        semilogy(x(few), y(few), mk, 'Color', col, 'MarkerFaceColor', 'w', ...
            'MarkerSize', 6, 'LineWidth', 1.4, 'HandleVisibility', 'off');
    end
    if any(zero)
        semilogy(x(zero), ub(zero), 'v', 'Color', col, 'MarkerFaceColor', 'w', ...
            'MarkerSize', 7, 'LineWidth', 1.4, 'HandleVisibility', 'off');
    end
end


function add_stat_legend_entries(thr)
    plot(NaN, NaN, 'o', 'Color', [0.45 0.45 0.45], 'MarkerFaceColor', 'w', 'LineWidth', 1.3, ...
        'DisplayName', sprintf('Marker rỗng: < %d lỗi (kém tin cậy)', thr));
    plot(NaN, NaN, 'v', 'Color', [0.45 0.45 0.45], 'MarkerFaceColor', 'w', 'LineWidth', 1.3, ...
        'DisplayName', '▽: 0 lỗi, cận trên 95% theo số khối');
end


function add_suptitle(txt)
    if exist('sgtitle', 'file')
        sgtitle(txt, 'FontSize', 12, 'FontWeight', 'bold', 'FontName', 'Arial');
    end
end


function yline_compat(xlims, yval)
    semilogy(xlims, [yval, yval], ':', 'Color', [0.45 0.45 0.45], 'LineWidth', 1.0, ...
        'HandleVisibility', 'off');
end


function hit = ebn0_at_target(rows, field, target, thr)
% Nội suy tuyến tính log10(BER) theo dB giữa 2 điểm liên tiếp đủ lỗi kẹp ngưỡng.
    hit = NaN;
    efield = 'bit_errors';
    if strcmp(field, 'ser'), efield = 'sym_errors'; end
    for k = 1:(numel(rows) - 1)
        lo = rows(k); hi = rows(k + 1);
        if lo.(field) >= target && hi.(field) < target && hi.(field) > 0 && ...
                lo.(efield) >= thr && hi.(efield) >= thr
            x0 = lo.ebn0_db; x1 = hi.ebn0_db;
            y0 = log10(lo.(field)); y1 = log10(hi.(field));
            hit = x0 + (log10(target) - y0) * (x1 - x0) / (y1 - y0);
            return;
        end
    end
end
