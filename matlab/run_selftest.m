function passed = run_selftest(cfg)
% RUN_SELFTEST  Bo kiem thu tich hop toan he thong 2x2 MIMO-OFDM (Thanh vien 1).
%   Tuong duong `python main.py --selftest`. Sai se bao ro module nao bi loi.
%
% Su dung:
%   passed = run_selftest()                % Profile mac dinh 'main'
%   passed = run_selftest(config('long'))  % Profile tuy chon

    root_dir = fileparts(mfilename('fullpath'));
    addpath(fullfile(root_dir, 'tx'), fullfile(root_dir, 'channel'), fullfile(root_dir, 'rx'));

    if nargin < 1 || isempty(cfg)
        cfg = config('main');
    end

    fprintf('%s\n', repmat('=', 1, 78));
    fprintf('KIEM THU TICH HOP (MATLAB) - profile ''%s''\n', cfg.profile);
    fprintf('%s\n', repmat('=', 1, 78));

    rng(cfg.RANDOM_SEED, 'twister');
    n_fail = 0;

    % ==========================================================================
    % 1. MODEM 16-QAM GRAY (Thanh vien 2 / 4)
    % ==========================================================================
    fprintf('[TEST] Modem 16-QAM Gray (Thanh vien 2/4)\n');
    bits16 = zeros(64, 1);
    for k = 1:16
        v = k - 1;
        bits16(4*(k-1)+1 : 4*k) = [bitget(v,4); bitget(v,3); bitget(v,2); bitget(v,1)];
    end
    s16 = qam16_mod(bits16);
    % Quy uoc Gray: 00->-3, 01->-1, 11->+1, 10->+3
    lvl = [-3, -1, 3, 1];
    B16 = reshape(bits16, 4, 16);
    expect16 = (lvl(2*B16(1,:)+B16(2,:)+1) + 1j*lvl(2*B16(3,:)+B16(4,:)+1)).' / sqrt(10.0);

    n_fail = n_fail + report_check('16-QAM: du 16 diem phan biet', ...
        numel(unique(round(s16, 9))) == 16, '');
    es_meas = mean(abs(s16).^2);
    n_fail = n_fail + report_check('16-QAM: Es = 1', ...
        abs(es_meas - 1.0) < 1e-9, sprintf('Es = %.6f', es_meas));
    n_fail = n_fail + report_check('16-QAM: dung quy uoc Gray (00,01,11,10 <-> -3,-1,1,3)', ...
        max(abs(s16 - expect16)) < 1e-12, '');
    n_fail = n_fail + report_check('16-QAM: demod(mod(bit)) == bit', ...
        isequal(qam16_demod(s16), bits16), '');

    % ==========================================================================
    % 2. SFBC + OFDM (Thanh vien 2 / 4)
    % ==========================================================================
    fprintf('[TEST] SFBC + OFDM (Thanh vien 2/4)\n');
    n_blk = cfg.N_OFDM_PER_FRAME;
    bits = gen_bit(cfg.BITS_PER_FRAME);
    s = reshape(qam16_mod(bits), cfg.N_FFT, n_blk);
    X = sfbc_encode(s);

    n_fail = n_fail + report_check('SFBC: shape (N_FFT, n, 2)', ...
        isequal(size(X), [cfg.N_FFT, n_blk, 2]), sprintf('(%d, %d, %d)', size(X,1), size(X,2), size(X,3)));
    p_sfbc_mat = sum(abs(X).^2, 3);
    p_sfbc = mean(p_sfbc_mat(:));
    n_fail = n_fail + report_check('SFBC: tong cong suat 2 anten = 1 / song mang', ...
        abs(p_sfbc - 1.0) < 0.05, sprintf('%.4f', p_sfbc));

    s1 = s(1, :); s2 = s(2, :);
    ok_ala = max(abs(X(1, :, 1) - s1/sqrt(2))) < 1e-12 && ...
             max(abs(X(2, :, 1) + conj(s2)/sqrt(2))) < 1e-12 && ...
             max(abs(X(1, :, 2) - s2/sqrt(2))) < 1e-12 && ...
             max(abs(X(2, :, 2) - conj(s1)/sqrt(2))) < 1e-12;
    n_fail = n_fail + report_check('SFBC: dung ma tran [s1, -s2*; s2, s1*]/sqrt(2)', ok_ala, '');

    x = ofdm_mod(X, cfg.N_CP);
    blk = cfg.N_FFT + cfg.N_CP;
    n_fail = n_fail + report_check('OFDM: shape (n*(N_FFT+N_CP), 2)', ...
        isequal(size(x), [n_blk * blk, 2]), sprintf('(%d, %d)', size(x,1), size(x,2)));
    p_time = mean(sum(abs(x).^2, 2));
    n_fail = n_fail + report_check('OFDM: cong suat thoi gian tong 2 anten = 1 / mau (IFFT ortho)', ...
        abs(p_time - 1.0) < 0.05, sprintf('%.4f', p_time));
    xb = reshape(x, blk, n_blk, 2);
    cp_diff = xb(1:cfg.N_CP, :, :) - xb(end - cfg.N_CP + 1 : end, :, :);
    n_fail = n_fail + report_check('OFDM: CP = N_CP mau cuoi cua phan huu ich', ...
        max(abs(cp_diff(:))) < 1e-12, '');
    Y_rt = ofdm_demod(x, cfg.N_FFT, cfg.N_CP);
    rt_err = max(abs(Y_rt(:) - X(:)));
    n_fail = n_fail + report_check('OFDM: ofdm_demod(ofdm_mod(X)) == X', ...
        rt_err < 1e-9, sprintf('sai so toi da %.2e', rt_err));

    % ==========================================================================
    % 3. KENH RAYLEIGH + AWGN (Thanh vien 3)
    % ==========================================================================
    fprintf('[TEST] Kenh Rayleigh + AWGN (Thanh vien 3)\n');
    zeros_tx = complex(zeros(n_blk * blk, 2));
    snr10 = cfg.ebn0_to_snr_db(10.0);
    n0_10 = cfg.snr_db_to_n0(snr10);
    [y_noise, ~] = rayleigh_awgn_channel(zeros_tx, snr10, cfg.N_FFT, cfg.N_CP, cfg.delays, cfg.powers, 2);
    ratio = mean(abs(y_noise).^2, 1) / n0_10;
    n_fail = n_fail + report_check('Kenh: phuong sai nhieu moi anten thu = N0 danh dinh', ...
        all(abs(ratio - 1.0) < 0.08), sprintf('do/N0 = [%.3f, %.3f]', ratio(1), ratio(2)));

    % Kiem tra E|H_ij|^2 = 1 tren ca 4 lien ket (20 khung = 2000 khoi)
    H_acc = zeros(2, 2);
    H_first = [];
    for m = 1:20
        [~, Hm] = rayleigh_awgn_channel(zeros_tx, snr10, cfg.N_FFT, cfg.N_CP, cfg.delays, cfg.powers, 2);
        if m == 1
            H_first = Hm;
        end
        for r = 1:2
            for t = 1:2
                tmp = Hm(:, :, r, t);
                H_acc(r, t) = H_acc(r, t) + mean(abs(tmp(:)).^2);
            end
        end
    end
    per_link = H_acc / 20.0;
    n_fail = n_fail + report_check('Kenh: E|H_ij|^2 = 1 tren ca 4 lien ket', ...
        all(abs(per_link(:) - 1.0) < 0.12), ...
        sprintf('[[%.3f, %.3f], [%.3f, %.3f]]', per_link(1,1), per_link(1,2), per_link(2,1), per_link(2,2)));
    n_fail = n_fail + report_check('Kenh: moi khoi OFDM co hien thuc kenh doc lap', ...
        max(abs(H_first(:, 1, 1, 1) - H_first(:, 2, 1, 1))) > 1e-6, '');

    % Tich chap mien thoi gian + bo CP + FFT == H*X mien tan so
    [y_clean, H_clean] = rayleigh_awgn_channel(x, 300.0, cfg.N_FFT, cfg.N_CP, cfg.delays, cfg.powers, 2);
    Y_clean = ofdm_demod(y_clean, cfg.N_FFT, cfg.N_CP);
    Y_freq = complex(zeros(cfg.N_FFT, n_blk, 2));
    for r = 1:2
        Y_freq(:, :, r) = H_clean(:, :, r, 1) .* X(:, :, 1) + H_clean(:, :, r, 2) .* X(:, :, 2);
    end
    conv_err = max(abs(Y_clean(:) - Y_freq(:)));
    n_fail = n_fail + report_check('Kenh: tich chap thoi gian + bo CP + FFT == H*X mien tan so', ...
        conv_err < 1e-6, sprintf('sai so toi da %.2e', conv_err));

    % ==========================================================================
    % 4. BO THU SFBC-MMSE / ZF (Thanh vien 4)
    % ==========================================================================
    fprintf('[TEST] Bo thu SFBC-MMSE / ZF (Thanh vien 4)\n');
    err_b = 0; err_s = 0;
    for rep = 1:2
        b_rep = gen_bit(cfg.BITS_PER_FRAME);
        s_rep = reshape(qam16_mod(b_rep), cfg.N_FFT, n_blk);
        x_rep = ofdm_mod(sfbc_encode(s_rep), cfg.N_CP);
        [y_rep, H_rep] = rayleigh_awgn_channel(x_rep, 300.0, cfg.N_FFT, cfg.N_CP, cfg.delays, cfg.powers, 2);
        Y_rep = ofdm_demod(y_rep, cfg.N_FFT, cfg.N_CP);
        rb = qam16_demod(sfbc_mmse_decode(Y_rep, H_rep, 1e-12));
        wrong = (b_rep ~= rb);
        err_b = err_b + sum(wrong);
        err_s = err_s + sum(any(reshape(wrong, cfg.K_BITS, []), 1));
    end
    n_fail = n_fail + report_check('Toan chuoi khong nhieu (MMSE): BER = SER = 0', ...
        err_b == 0 && err_s == 0, sprintf('loi bit/ky hieu = %d/%d', err_b, err_s));

    % So sanh vector hoa voi tham chieu doc lap giai bang phep toan ma tran A\rhs
    [y_10, H_10] = rayleigh_awgn_channel(x, snr10, cfg.N_FFT, cfg.N_CP, cfg.delays, cfg.powers, 2);
    Y_10 = ofdm_demod(y_10, cfg.N_FFT, cfg.N_CP);
    est_mmse = sfbc_mmse_decode(Y_10, H_10, n0_10);
    est_zf   = sfbc_zf_decode(Y_10, H_10);
    [ref_mmse, ref_zf] = reference_decoders(Y_10, H_10, n0_10);

    d_mmse = max(abs(est_mmse(:) - ref_mmse(:)));
    d_zf   = max(abs(est_zf(:)   - ref_zf(:)));
    n_fail = n_fail + report_check('MMSE khop tham chieu doc lap tai 10 dB (chia g_i, dau/lien hop)', ...
        d_mmse < 1e-9, sprintf('lech toi da %.2e', d_mmse));
    n_fail = n_fail + report_check('ZF khop tham chieu doc lap tai 10 dB', ...
        d_zf < 1e-9, sprintf('lech toi da %.2e', d_zf));

    % ==========================================================================
    % 5. CHUAN HOA Eb/N0 & LY THUYET SISO-AWGN (Thanh vien 1/5)
    % ==========================================================================
    fprintf('[TEST] Chuan hoa Eb/N0 & ly thuyet SISO-AWGN (Thanh vien 1/5)\n');
    n_awgn_blk = 1500;
    eb_checks = [0.0, 5.0, 10.0];
    for idx = 1:numel(eb_checks)
        eb = eb_checks(idx);
        n0 = cfg.ebn0_to_noise_var(eb);
        b_awgn = gen_bit(n_awgn_blk * cfg.BITS_PER_OFDM_BLOCK);
        s_awgn = reshape(qam16_mod(b_awgn), cfg.N_FFT, n_awgn_blk);
        x_awgn = sqrt(cfg.N_FFT) * ifft(s_awgn, cfg.N_FFT, 1);
        y_awgn = add_awgn(x_awgn, n0);
        z_awgn = fft(y_awgn, cfg.N_FFT, 1) / sqrt(cfg.N_FFT);
        rb_awgn = qam16_demod(z_awgn);
        wrong = (b_awgn ~= rb_awgn);
        ber_m = mean(wrong);
        ser_m = mean(any(reshape(wrong, cfg.K_BITS, []), 1));
        [tb, ts] = theoretical_16qam_awgn(eb);
        tol_s = 4.0 * sqrt(ts * (1.0 - ts) / (n_awgn_blk * cfg.N_FFT));
        tol_b = 5.0 * 1.3 * sqrt(tb * (1.0 - tb) / numel(b_awgn));
        n_fail = n_fail + report_check( ...
            sprintf('SISO-AWGN %4.1f dB: SER, BER khop ly thuyet chinh xac', eb), ...
            abs(ser_m - ts) < tol_s && abs(ber_m - tb) < tol_b, ...
            sprintf('SER %.4e vs %.4e | BER %.4e vs %.4e', ser_m, ts, ber_m, tb));
    end

    fprintf('%s\n', repmat('-', 1, 78));
    passed = (n_fail == 0);
    if passed
        fprintf('KET QUA: TAT CA DAT\n');
    else
        fprintf('KET QUA: %d KIEM TRA KHONG DAT\n', n_fail);
    end
end


function fail_inc = report_check(name, ok, detail)
    if ok
        tag = 'PASS';
        fail_inc = 0;
    else
        tag = 'FAIL';
        fail_inc = 1;
    end
    if isempty(detail)
        fprintf('  [%s] %s\n', tag, name);
    else
        fprintf('  [%s] %s - %s\n', tag, name, detail);
    end
end


function [z_mmse, z_zf] = reference_decoders(Y, H, noise_var)
% Tham chieu doc lap dung truc tiep ma tran 4x2 G va toan tu \ cua MATLAB.
    [n_fft, n_blk, ~] = size(Y);
    z_mmse = complex(zeros(n_fft, n_blk));
    z_zf   = complex(zeros(n_fft, n_blk));
    inv_s2 = 1.0 / sqrt(2.0);
    I2 = eye(2);

    for n = 1:n_blk
        for p = 1:(n_fft / 2)
            a = 2*p - 1;
            b = 2*p;
            yv = [Y(a, n, 1); Y(a, n, 2); conj(Y(b, n, 1)); conj(Y(b, n, 2))];
            G = [ H(a, n, 1, 1),        H(a, n, 1, 2); ...
                  H(a, n, 2, 1),        H(a, n, 2, 2); ...
                  conj(H(b, n, 1, 2)), -conj(H(b, n, 1, 1)); ...
                  conj(H(b, n, 2, 2)), -conj(H(b, n, 2, 1)) ] * inv_s2;

            GhG = G' * G;
            Ghy = G' * yv;

            % MMSE + chia gain g_i = Re([W G]_ii)
            A = GhG + noise_var * I2;
            s_tilde = A \ Ghy;
            WG = A \ GhG;
            g = real(diag(WG));
            zm = s_tilde ./ g;
            z_mmse(a, n) = zm(1);
            z_mmse(b, n) = zm(2);

            % ZF
            zz = GhG \ Ghy;
            z_zf(a, n) = zz(1);
            z_zf(b, n) = zz(2);
        end
    end
end
