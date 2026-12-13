function rows = simulate_siso_rayleigh(cfg, ebn0_list, max_frames, min_frames)
% SIMULATE_SISO_RAYLEIGH  Mo phong doi chung 1x1 SISO-OFDM 16-QAM tren kenh Rayleigh (Thanh vien 5).
%   Dung chung profile kenh, N_FFT, N_CP, chuan hoa Es = 1 va N0 voi he 2x2 MIMO-OFDM
%   de so sanh cong bang do loi phan tap (Do thi 2 trong ke hoach muc 5).
%
% Dau ra:
%   rows : struct array voi cac truong (ebn0_db, frames, blocks, bit_errors, sym_errors, ber, ser, ub95_zero)

    n_pts = numel(ebn0_list);
    rows = repmat(struct( ...
        'ebn0_db', 0, 'snr_db', 0, 'noise_var', 0, 'frames', 0, 'blocks', 0, ...
        'bits', 0, 'syms', 0, 'bit_errors', 0, 'sym_errors', 0, ...
        'ber', 0, 'ser', 0, 'ub95_zero', NaN), 1, n_pts);

    n_ofdm = cfg.N_OFDM_PER_FRAME;
    n_fft  = cfg.N_FFT;
    n_cp   = cfg.N_CP;

    for idx = 1:n_pts
        ebn0_db   = ebn0_list(idx);
        snr_db    = cfg.ebn0_to_snr_db(ebn0_db);
        noise_var = cfg.snr_db_to_n0(snr_db);

        % Seed tach biet cho SISO theo (RANDOM_SEED, profile, Eb/N0)
        seed_pt = mod(cfg.RANDOM_SEED + 7919 + sum(double(cfg.profile)) * 97 + round(ebn0_db * 100) * 13, 2^31 - 1);
        rng(seed_pt, 'twister');

        be_tot = 0;
        se_tot = 0;
        frames = 0;
        t0 = tic;

        while frames < max_frames
            frames = frames + 1;
            tx_bits = gen_bit(cfg.BITS_PER_FRAME);
            tx_syms = reshape(qam16_mod(tx_bits), n_fft, n_ofdm);       % Es = 1 (1 anten)
            tx_time = ofdm_mod(tx_syms, n_cp);                          % (n*(N_FFT+N_CP) x 1)
            [rx_time, H] = rayleigh_awgn_channel(tx_time, snr_db, n_fft, n_cp, cfg.delays, cfg.powers, 1);
            rx_grid = ofdm_demod(rx_time, n_fft, n_cp);                 % (N_FFT x n_ofdm)

            % Can bang 1-tap cho 1x1 SISO: MMSE sau hieu chinh gain g = |H|^2/(|H|^2+N0)
            % trung khit ZF: z = (H* .* Y) / |H|^2 = Y ./ H
            H_mat = reshape(H, n_fft, n_ofdm);
            est = (conj(H_mat) .* rx_grid) ./ max(abs(H_mat).^2, 1e-30);
            rx_bits = qam16_demod(est);

            wrong = (tx_bits ~= rx_bits);
            be_tot = be_tot + sum(wrong);
            se_tot = se_tot + sum(any(reshape(wrong, cfg.K_BITS, []), 1));

            if frames >= min_frames && be_tot >= cfg.MIN_BIT_ERRORS && se_tot >= cfg.MIN_SYM_ERRORS
                break;
            end
        end

        n_blocks = frames * n_ofdm;
        n_bits   = n_blocks * cfg.BITS_PER_OFDM_BLOCK;
        n_syms   = n_blocks * n_fft;

        r.ebn0_db    = ebn0_db;
        r.snr_db     = snr_db;
        r.noise_var  = noise_var;
        r.frames     = frames;
        r.blocks     = n_blocks;
        r.bits       = n_bits;
        r.syms       = n_syms;
        r.bit_errors = be_tot;
        r.sym_errors = se_tot;
        r.ber        = be_tot / n_bits;
        r.ser        = se_tot / n_syms;
        if be_tot == 0
            r.ub95_zero = 1.0 - 0.05 ^ (1.0 / n_blocks);
        else
            r.ub95_zero = NaN;
        end
        rows(idx) = r;

        fprintf('Eb/N0 = %5.1f dB | SISO | khung = %3d | BER = %.3e | SER = %.3e | loi bit/ky hieu = %d/%d | %.1fs\n', ...
            ebn0_db, frames, r.ber, r.ser, be_tot, se_tot, toc(t0));
    end
end
