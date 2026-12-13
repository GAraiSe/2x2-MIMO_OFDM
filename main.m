function results = main(varargin)
% MAIN  Dieu phoi mo phong De 8 (MATLAB): 2x2 MIMO-OFDM | 16-QAM Gray | SFBC | MMSE & ZF
%
% CACH CHAY TRONG MATLAB COMMAND WINDOW (hoac nhan nut Run trong Editor):
%   main                                      % Selftest -> Sweep day du 'main' + SISO + 4 do thi + CSV
%   main('selftest')                          % Chi chay kiem thu tich hop roi dung
%   main('quick')                             % Chay thu nhanh (3 diem Eb/N0, 20 khung) + 4 do thi
%   main('profile', 'flat')                   % Kenh phang doi chung ('main' | 'flat' | 'long')
%   main('profile', 'long', 'show', false)    % Luu anh 300 dpi khong mo cua so do thi
%   main('profile', 'main', 'max_frames', 100, 'run_siso', true, 'use_zf', true)
%


    % Tu dong them duong dan tx/, channel/, rx/ tuong doi theo vi tri file main.m
    root_dir = fileparts(mfilename('fullpath'));
    addpath(root_dir, fullfile(root_dir, 'tx'), fullfile(root_dir, 'channel'), fullfile(root_dir, 'rx'));

    % Phan tich tham so dau vao (ho tro ca dang rut gon lan cap ten-gia tri)
    opts = parse_options(varargin{:});
    cfg  = config(opts.profile);

    % ==========================================================================
    % 1. KIEM THU TICH HOP
    % ==========================================================================
    if opts.selftest_only
        passed = run_selftest(cfg);
        results = struct('selftest_passed', passed);
        return;
    end
    if ~opts.skip_selftest
        passed = run_selftest(cfg);
        if ~passed
            error('main:SelftestFailed', ...
                'Kiem thu tich hop KHONG DAT - sua module bi bao FAIL truoc khi chay sweep.');
        end
    end

    % ==========================================================================
    % 2. CHOT DANH SACH DIEM Eb/N0 VA SO KHUNG MONTE CARLO
    % ==========================================================================
    if opts.quick
        ebn0_list  = [0.0, 5.0, 10.0, 15.0, 20.0];
        max_frames = 20;
        min_frames = 2;
    else
        ebn0_list  = cfg.EBN0_DB_RANGE;
        max_frames = cfg.MAX_FRAMES;
        min_frames = cfg.MIN_FRAMES;
    end
    if ~isempty(opts.max_frames)
        max_frames = opts.max_frames;
        min_frames = min(min_frames, max_frames);
    end

    fprintf('\n%s\n', repmat('=', 1, 78));
    rx_label = 'MMSE';
    if opts.use_zf, rx_label = 'MMSE + ZF'; end
    fprintf('MO PHONG 2x2 MIMO-OFDM | 16-QAM Gray | SFBC | %s\n', rx_label);
    fprintf('N_FFT=%d, N_CP=%d, kenh ''%s'' (tre [%s]), seed=%d\n', ...
        cfg.N_FFT, cfg.N_CP, cfg.profile, num2str(cfg.delays), cfg.RANDOM_SEED);
    fprintf('%d diem Eb/N0, 1 khung = %d khoi OFDM; dung khi >= %d loi bit & %d loi ky hieu (san %d, tran %d khung)\n', ...
        numel(ebn0_list), cfg.N_OFDM_PER_FRAME, cfg.MIN_BIT_ERRORS, cfg.MIN_SYM_ERRORS, min_frames, max_frames);
    fprintf('%s\n', repmat('=', 1, 78));

    t_all = tic;

    % ==========================================================================
    % 3. SWEEP 2x2 MIMO-OFDM (MMSE va ZF tren cung du lieu / kenh / nhieu)
    % ==========================================================================
    [mmse_rows, zf_rows] = run_mimo_sweep(cfg, ebn0_list, max_frames, min_frames, opts.use_zf);

    % ==========================================================================
    % 4. SWEEP DOI CHUNG 1x1 SISO-OFDM RAYLEIGH (phuc vu Do thi 2)
    % ==========================================================================
    siso_rows = [];
    if opts.run_siso
        fprintf('%s\n', repmat('-', 1, 78));
        fprintf('MO PHONG DOI CHUNG: 1x1 SISO-OFDM 16-QAM tren cung kenh ''%s''\n', cfg.profile);
        fprintf('%s\n', repmat('-', 1, 78));
        siso_rows = simulate_siso_rayleigh(cfg, ebn0_list, max_frames, min_frames);
    end

    % ==========================================================================
    % 5. THU MAU CHOM SAO 16-QAM TAI 5 dB VA 20 dB (phuc vu Do thi 4)
    % ==========================================================================
    const_data = capture_constellations(cfg, cfg.CONSTELLATION_EBN0_DB);

    fprintf('%s\n', repmat('=', 1, 78));
    fprintf('HOAN THANH TOAN BO TRONG %.1f GIAY.\n', toc(t_all));
    print_target_summary('MMSE', mmse_rows, cfg);
    if opts.use_zf
        print_target_summary('ZF', zf_rows, cfg);
    end
    if opts.run_siso
        print_target_summary('SISO', siso_rows, cfg);
    end

    % ==========================================================================
    % 6. LUU CSV, JSON, MAT VA XUAT DU 4 NHOM DO THI (300 DPI)
    % ==========================================================================
    outdir = fullfile(root_dir, opts.outdir);
    save_all_outputs(cfg, mmse_rows, zf_rows, siso_rows, outdir);
    plot_all_results(cfg, mmse_rows, zf_rows, siso_rows, const_data, outdir, opts.show);

    results = struct( ...
        'config', cfg, ...
        'mmse', mmse_rows, ...
        'zf', zf_rows, ...
        'siso', siso_rows, ...
        'constellation', const_data);
    save(fullfile(outdir, sprintf('results_%s.mat', cfg.profile)), 'results');
    fprintf('[INFO] Da luu du lieu MAT             : %s\n', ...
        fullfile(outdir, sprintf('results_%s.mat', cfg.profile)));
end


% ==============================================================================
% HAM NOI BO: Sweep 2x2 MIMO-OFDM (MMSE + ZF)
% ==============================================================================
function [mmse_rows, zf_rows] = run_mimo_sweep(cfg, ebn0_list, max_frames, min_frames, use_zf)
    n_pts = numel(ebn0_list);
    tpl = struct( ...
        'profile', cfg.profile, 'receiver', '', 'ebn0_db', 0, 'snr_db', 0, 'noise_var', 0, ...
        'seed', cfg.RANDOM_SEED, 'frames', 0, 'blocks', 0, 'bits', 0, 'syms', 0, ...
        'bit_errors', 0, 'sym_errors', 0, 'ber', 0, 'ser', 0, ...
        'ber_se', NaN, 'ser_se', NaN, 'ub95_zero', NaN);
    mmse_rows = repmat(tpl, 1, n_pts);
    if use_zf
        zf_rows = repmat(tpl, 1, n_pts);
    else
        zf_rows = [];
    end

    n_ofdm = cfg.N_OFDM_PER_FRAME;
    n_fft  = cfg.N_FFT;
    n_cp   = cfg.N_CP;

    for idx = 1:n_pts
        ebn0_db   = ebn0_list(idx);
        snr_db    = cfg.ebn0_to_snr_db(ebn0_db);
        noise_var = cfg.snr_db_to_n0(snr_db);

        % Seed rieng cho tung (profile, Eb/N0) de tai lap chinh xac
        seed_pt = mod(cfg.RANDOM_SEED + sum(double(cfg.profile)) * 131 + round(ebn0_db * 100) * 17, 2^31 - 1);
        rng(seed_pt, 'twister');

        be_m = 0; se_m = 0; be2_m = 0.0; se2_m = 0.0;
        be_z = 0; se_z = 0; be2_z = 0.0; se2_z = 0.0;
        frames = 0;
        t0 = tic;

        while frames < max_frames
            frames = frames + 1;
            tx_bits = gen_bit(cfg.BITS_PER_FRAME);
            tx_syms = reshape(qam16_mod(tx_bits), n_fft, n_ofdm);       % (64 x 100), Es = 1
            tx_grid = sfbc_encode(tx_syms);                             % (64 x 100 x 2)
            tx_time = ofdm_mod(tx_grid, n_cp);                          % (8000 x 2)
            [rx_time, H] = rayleigh_awgn_channel(tx_time, snr_db, n_fft, n_cp, cfg.delays, cfg.powers, 2);
            rx_grid = ofdm_demod(rx_time, n_fft, n_cp);                 % (64 x 100 x 2)

            % Giai ma MMSE
            est_m = sfbc_mmse_decode(rx_grid, H, noise_var);
            [bm, sm] = block_errors(tx_bits, qam16_demod(est_m), n_ofdm, cfg.K_BITS);
            be_m = be_m + sum(bm);  se_m = se_m + sum(sm);
            be2_m = be2_m + sum(bm .^ 2);  se2_m = se2_m + sum(sm .^ 2);

            % Giai ma ZF (tuy chon, chay tren CUNG du lieu/kenh/nhieu)
            if use_zf
                est_z = sfbc_zf_decode(rx_grid, H);
                [bz, sz] = block_errors(tx_bits, qam16_demod(est_z), n_ofdm, cfg.K_BITS);
                be_z = be_z + sum(bz);  se_z = se_z + sum(sz);
                be2_z = be2_z + sum(bz .^ 2);  se2_z = se2_z + sum(sz .^ 2);
            end

            done_m = (be_m >= cfg.MIN_BIT_ERRORS && se_m >= cfg.MIN_SYM_ERRORS);
            done_z = (~use_zf) || (be_z >= cfg.MIN_BIT_ERRORS && se_z >= cfg.MIN_SYM_ERRORS);
            if frames >= min_frames && done_m && done_z
                break;
            end
        end

        elapsed = toc(t0);
        mmse_rows(idx) = pack_row(cfg, 'MMSE', ebn0_db, snr_db, noise_var, frames, be_m, se_m, be2_m, se2_m);
        print_row(mmse_rows(idx), cfg, elapsed);
        if use_zf
            zf_rows(idx) = pack_row(cfg, 'ZF', ebn0_db, snr_db, noise_var, frames, be_z, se_z, be2_z, se2_z);
            print_row(zf_rows(idx), cfg, elapsed);
        end
    end
end


function [be_blk, se_blk] = block_errors(tx_bits, rx_bits, n_blocks, k_bits)
    wrong = reshape(tx_bits ~= rx_bits, [], n_blocks);          % (256 x n_blocks)
    be_blk = sum(wrong, 1);                                     % 1 x n_blocks
    wrong_sym = reshape(wrong, k_bits, [], n_blocks);           % (4 x 64 x n_blocks)
    se_blk = reshape(sum(any(wrong_sym, 1), 2), 1, n_blocks);   % 1 x n_blocks
end


function r = pack_row(cfg, rx_name, ebn0_db, snr_db, noise_var, frames, be, se, be2, se2)
    assert(se <= be && be <= cfg.K_BITS * se, 'Vi pham bat dang thuc SER/4 <= BER <= SER.');
    n_blocks = frames * cfg.N_OFDM_PER_FRAME;
    n_bits   = n_blocks * cfg.BITS_PER_OFDM_BLOCK;
    n_syms   = n_blocks * cfg.N_FFT;

    r.profile    = cfg.profile;
    r.receiver   = rx_name;
    r.ebn0_db    = ebn0_db;
    r.snr_db     = snr_db;
    r.noise_var  = noise_var;
    r.seed       = cfg.RANDOM_SEED;
    r.frames     = frames;
    r.blocks     = n_blocks;
    r.bits       = n_bits;
    r.syms       = n_syms;
    r.bit_errors = be;
    r.sym_errors = se;
    r.ber        = be / n_bits;
    r.ser        = se / n_syms;
    r.ber_se     = std_err_blocks(be, be2, n_blocks, cfg.BITS_PER_OFDM_BLOCK);
    r.ser_se     = std_err_blocks(se, se2, n_blocks, cfg.N_FFT);
    if be == 0
        r.ub95_zero = 1.0 - 0.05 ^ (1.0 / n_blocks);
    else
        r.ub95_zero = NaN;
    end
end


function se_val = std_err_blocks(s1, s2, n_blocks, per_blk)
    if n_blocks < 2
        se_val = NaN;
        return;
    end
    v = max((s2 - (s1 * s1) / n_blocks) / (n_blocks - 1), 0.0);
    se_val = sqrt(v / n_blocks) / per_blk;
end


function print_row(r, cfg, elapsed)
    flag = '';
    if r.bit_errors < cfg.MIN_BIT_ERRORS || r.sym_errors < cfg.MIN_SYM_ERRORS
        flag = '  <-- IT LOI';
    end
    fprintf('Eb/N0 = %5.1f dB | %-4s | khung = %3d | BER = %.3e | SER = %.3e | loi bit/ky hieu = %d/%d | %.1fs%s\n', ...
        r.ebn0_db, r.receiver, r.frames, r.ber, r.ser, r.bit_errors, r.sym_errors, elapsed, flag);
end


function print_target_summary(name, rows, cfg)
    hit = NaN;
    for k = 1:(numel(rows) - 1)
        lo = rows(k); hi = rows(k + 1);
        if lo.ber >= cfg.BER_TARGET && hi.ber < cfg.BER_TARGET && hi.ber > 0 && ...
                lo.bit_errors >= cfg.MIN_BIT_ERRORS && hi.bit_errors >= cfg.MIN_BIT_ERRORS
            hit = lo.ebn0_db + (log10(cfg.BER_TARGET) - log10(lo.ber)) * ...
                (hi.ebn0_db - lo.ebn0_db) / (log10(hi.ber) - log10(lo.ber));
            break;
        end
    end
    if ~isnan(hit)
        fprintf('  [%s] Eb/N0 tai BER = %g: %.2f dB (noi suy log giua 2 diem du loi)\n', ...
            name, cfg.BER_TARGET, hit);
    else
        fprintf('  [%s] Eb/N0 tai BER = %g: chua kep duoc nguong bang 2 diem du loi\n', ...
            name, cfg.BER_TARGET);
    end
end


function const_data = capture_constellations(cfg, ebn0_points)
% Thu 25 khoi OFDM (= 1600 ky hieu 16-QAM) truoc va sau can bang MMSE cho Do thi 4.
    n_blk_c = 25;
    n_c = numel(ebn0_points);
    const_data = repmat(struct('ebn0_db', 0, 'before_eq', [], 'after_eq', []), 1, n_c);
    for idx = 1:n_c
        eb = ebn0_points(idx);
        snr_db = cfg.ebn0_to_snr_db(eb);
        n0 = cfg.snr_db_to_n0(snr_db);
        rng(cfg.RANDOM_SEED + 9900 + round(eb * 10), 'twister');

        bits = gen_bit(n_blk_c * cfg.BITS_PER_OFDM_BLOCK);
        s = reshape(qam16_mod(bits), cfg.N_FFT, n_blk_c);
        x = ofdm_mod(sfbc_encode(s), cfg.N_CP);
        [y, H] = rayleigh_awgn_channel(x, snr_db, cfg.N_FFT, cfg.N_CP, cfg.delays, cfg.powers, 2);
        Y = ofdm_demod(y, cfg.N_FFT, cfg.N_CP);
        z = sfbc_mmse_decode(Y, H, n0);

        const_data(idx).ebn0_db   = eb;
        const_data(idx).before_eq = Y(:, :, 1);     % Tin hieu thu tai anten 1 sau FFT (truoc can bang)
        const_data(idx).after_eq  = z;              % Tin hieu sau can bang SFBC-MMSE
    end
end


function save_all_outputs(cfg, mmse_rows, zf_rows, siso_rows, outdir)
    if ~exist(outdir, 'dir')
        mkdir(outdir);
    end

    % 1. Luu CSV bang so lieu (MMSE, ZF va SISO)
    csv_path = fullfile(outdir, sprintf('ber_ser_%s.csv', cfg.profile));
    fid = fopen(csv_path, 'w');
    fprintf(fid, 'profile,receiver,ebn0_db,snr_db,noise_var,seed,frames,blocks,bits,syms,bit_errors,sym_errors,ber,ser,ber_se,ser_se,ub95_zero,ber_awgn_theory,ser_awgn_theory\n');

    all_sets = {mmse_rows};
    if ~isempty(zf_rows),   all_sets{end+1} = zf_rows;   end
    if ~isempty(siso_rows), all_sets{end+1} = siso_rows; end

    for s_idx = 1:numel(all_sets)
        rows = all_sets{s_idx};
        for k = 1:numel(rows)
            r = rows(k);
            [tb, ts] = theoretical_16qam_awgn(r.ebn0_db);
            rx_name = 'SISO';
            if isfield(r, 'receiver') && ~isempty(r.receiver), rx_name = r.receiver; end
            ber_se = NaN; if isfield(r, 'ber_se'), ber_se = r.ber_se; end
            ser_se = NaN; if isfield(r, 'ser_se'), ser_se = r.ser_se; end
            fprintf(fid, '%s,%s,%.2f,%.2f,%.6e,%d,%d,%d,%d,%d,%d,%d,%.6e,%.6e,%.6e,%.6e,%.6e,%.6e,%.6e\n', ...
                cfg.profile, rx_name, r.ebn0_db, r.snr_db, r.noise_var, cfg.RANDOM_SEED, ...
                r.frames, r.blocks, r.bits, r.syms, r.bit_errors, r.sym_errors, ...
                r.ber, r.ser, ber_se, ser_se, r.ub95_zero, tb, ts);
        end
    end
    fclose(fid);
    fprintf('[INFO] Da luu bang so lieu CSV        : %s\n', csv_path);

    % 2. Luu JSON ban chup cau hinh
    json_path = fullfile(outdir, sprintf('config_used_%s.json', cfg.profile));
    snap = struct( ...
        'M', cfg.M, 'K_BITS', cfg.K_BITS, 'N_TX', cfg.N_TX, 'N_RX', cfg.N_RX, ...
        'N_FFT', cfg.N_FFT, 'N_CP', cfg.N_CP, 'N_OFDM_PER_FRAME', cfg.N_OFDM_PER_FRAME, ...
        'profile', cfg.profile, 'delays', cfg.delays, 'powers', cfg.powers, ...
        'EBN0_DB_RANGE', cfg.EBN0_DB_RANGE, 'BER_TARGET', cfg.BER_TARGET, ...
        'MAX_FRAMES', cfg.MAX_FRAMES, 'MIN_FRAMES', cfg.MIN_FRAMES, ...
        'MIN_BIT_ERRORS', cfg.MIN_BIT_ERRORS, 'MIN_SYM_ERRORS', cfg.MIN_SYM_ERRORS, ...
        'RANDOM_SEED', cfg.RANDOM_SEED, 'matlab_version', version, ...
        'timestamp', datestr(now, 'yyyy-mm-ddTHH:MM:SS'));
    fid_j = fopen(json_path, 'w');
    fprintf(fid_j, '%s\n', jsonencode(snap));
    fclose(fid_j);
    fprintf('[INFO] Da luu cau hinh JSON           : %s\n', json_path);
end


function opts = parse_options(varargin)
    opts.profile       = 'main';
    opts.selftest_only = false;
    opts.skip_selftest = false;
    opts.quick         = false;
    opts.max_frames    = [];
    opts.use_zf        = true;
    opts.run_siso      = true;
    opts.outdir        = 'results';
    opts.show          = true;

    % Chuyen chuoi string ("...") ve char ('...') de tuong thich moi ban MATLAB
    for i_arg = 1:numel(varargin)
        if isstring(varargin{i_arg})
            varargin{i_arg} = char(varargin{i_arg});
        end
    end

    if numel(varargin) == 1 && ischar(varargin{1})
        arg = lower(varargin{1});
        switch arg
            case 'selftest'
                opts.selftest_only = true;
                return;
            case 'quick'
                opts.quick = true;
                return;
            case {'main', 'flat', 'long'}
                opts.profile = arg;
                return;
        end
    end

    k = 1;
    while k <= numel(varargin)
        key = lower(varargin{k});
        if k == numel(varargin)
            error('main:MissingValue', 'Thieu gia tri cho tham so ''%s''.', key);
        end
        val = varargin{k + 1};
        switch key
            case 'profile',       opts.profile       = val;
            case 'selftest',      opts.selftest_only = logical(val);
            case 'skip_selftest', opts.skip_selftest = logical(val);
            case 'quick',         opts.quick         = logical(val);
            case 'max_frames',    opts.max_frames    = double(val);
            case 'use_zf',        opts.use_zf        = logical(val);
            case 'run_siso',      opts.run_siso      = logical(val);
            case 'outdir',        opts.outdir        = val;
            case 'show',          opts.show          = logical(val);
            otherwise
                error('main:UnknownOption', 'Tham so khong hop le: ''%s''.', key);
        end
        k = k + 2;
    end
end
