function cfg = config(profile)
% CONFIG  Tham so dung chung cho du an 2x2 MIMO-OFDM (De 8)
%   2x2 MIMO-OFDM | 16-QAM Gray | SFBC Alamouti | MMSE & ZF | Rayleigh + AWGN
%
% Su dung:
%   cfg = config()          % Dung profile mac dinh 'main'
%   cfg = config('flat')    % Kenh Rayleigh phang doi chung
%   cfg = config('long')    % Kenh chon loc tan so manh
%
% Quy uoc chuan hoa:
%   - 16-QAM Gray: I, Q thuoc {-3, -1, +1, +3}/sqrt(10) -> Es = 1 (4 bit/ky hieu).
%   - MIMO 2x2 SFBC: moi anten phat nhan 1/sqrt(2) -> tong cong suat phat = 1.
%   - OFDM: IFFT/FFT truc giao (sqrt(N)*ifft va fft/sqrt(N)) bao toan nang luong.
%   - H_ij[k]: DFT thong thuong (khong chia sqrt(N)) cua dap ung xung h_ij.
%   - Eb/N0 huu ich (khong tinh CP): SNR_dB = Eb/N0_dB + 10*log10(4), N0 = 10^(-SNR_dB/10).

    if nargin < 1 || isempty(profile)
        profile = 'main';
    elseif isstring(profile)
        profile = char(profile);
    end

    % ==========================================================================
    % 1. DIEU CHE & MIMO
    % ==========================================================================
    cfg.M          = 16;                        % 16-QAM vuong, ma Gray
    cfg.K_BITS     = log2(cfg.M);               % 4 bit / ky hieu
    cfg.NORM_QAM16 = 1.0 / sqrt(10.0);          % Es = 1

    cfg.N_TX       = 2;
    cfg.N_RX       = 2;
    cfg.NORM_MIMO  = 1.0 / sqrt(cfg.N_TX);      % Tong cong suat 2 anten = 1

    % ==========================================================================
    % 2. OFDM
    % ==========================================================================
    cfg.N_FFT            = 64;                  % Phai chan de ghep cap SFBC
    cfg.N_CP             = 16;                  % N_FFT / 4 >= d_max (chong ISI)
    cfg.N_OFDM_PER_FRAME = 100;                 % So khoi OFDM / 1 khung Monte Carlo

    % Dai luong dan xuat
    cfg.N_PAIRS             = cfg.N_FFT / 2;                            % 32 cap song mang
    cfg.BITS_PER_OFDM_BLOCK = cfg.N_FFT * cfg.K_BITS;                   % 256 bit / khoi
    cfg.SYMS_PER_FRAME      = cfg.N_OFDM_PER_FRAME * cfg.N_FFT;         % 6400 ky hieu / khung
    cfg.BITS_PER_FRAME      = cfg.SYMS_PER_FRAME * cfg.K_BITS;          % 25600 bit / khung
    cfg.CP_OVERHEAD_DB      = 10.0 * log10(1.0 + cfg.N_CP / cfg.N_FFT); % ~0.97 dB

    % ==========================================================================
    % 3. PROFILE KENH DA DUONG RAYLEIGH (tong cong suat tap = 1)
    % ==========================================================================
    cfg.CHANNEL_PROFILES.main = struct( ...
        'delays', [0, 1, 2, 3], ...
        'powers', [0.25, 0.25, 0.25, 0.25], ...
        'desc',   'Kenh chinh: 4 tap lien tiep, cong suat deu');

    cfg.CHANNEL_PROFILES.flat = struct( ...
        'delays', 0, ...
        'powers', 1.0, ...
        'desc',   'Rayleigh phang (doi chung: MMSE sau chia g_i == ZF, phan tap bac 4)');

    cfg.CHANNEL_PROFILES.long = struct( ...
        'delays', [0, 5, 10, 15], ...
        'powers', [0.25, 0.25, 0.25, 0.25], ...
        'desc',   'Chon loc tan so manh (|H[2p]| va |H[2p+1]| lech nhau ro)');

    cfg.DEFAULT_PROFILE = 'main';
    cfg.profile         = profile;

    if ~isfield(cfg.CHANNEL_PROFILES, profile)
        error('config:InvalidProfile', ...
            'Profile ''%s'' khong hop le. Chon: ''main'', ''flat'', hoac ''long''.', profile);
    end
    prof = cfg.CHANNEL_PROFILES.(profile);
    cfg.delays = prof.delays;
    cfg.powers = prof.powers;
    cfg.N_TAPS = numel(prof.delays);

    % ==========================================================================
    % 4. TRUC Eb/N0 (dB)
    % ==========================================================================
    ebn0_base         = 0.0:2.5:25.0;
    ebn0_extra        = [10.5, 11.0];           % Them diem kep nguong BER = 1e-3
    cfg.EBN0_DB_RANGE = unique([ebn0_base, ebn0_extra]);
    cfg.BER_TARGET    = 1e-3;
    cfg.CONSTELLATION_EBN0_DB = [5.0, 20.0];    % 2 moc ve bieu do chom sao (Do thi 4)

    % ==========================================================================
    % 5. MONTE CARLO
    % ==========================================================================
    cfg.MAX_FRAMES     = 500;                   % Toi da 500 khung = 50.000 khoi OFDM / diem
    cfg.MIN_FRAMES     = 5;                     % Toi thieu 500 hien thuc kenh doc lap
    cfg.MIN_BIT_ERRORS = 300;                   % Dung som khi CA loi bit VA loi ky hieu dat nguong
    cfg.MIN_SYM_ERRORS = 300;
    cfg.RANDOM_SEED    = 2026;
    cfg.OUTPUT_DIR     = 'results';

    % ==========================================================================
    % 6. HAM QUY DOI Eb/N0 -> SNR -> PHUONG SAI NHIEU N0
    % ==========================================================================
    cfg.ebn0_to_snr_db    = @(ebn0_db) double(ebn0_db) + 10.0 * log10(cfg.K_BITS);
    cfg.snr_db_to_n0      = @(snr_db)  10.0 .^ (-double(snr_db) / 10.0);
    cfg.ebn0_to_noise_var = @(ebn0_db) 10.0 .^ (-(double(ebn0_db) + 10.0 * log10(cfg.K_BITS)) / 10.0);

    % ==========================================================================
    % 7. KIEM TRA TINH HOP LE
    % ==========================================================================
    validate_config(cfg);
end


function validate_config(cfg)
    assert(mod(cfg.N_FFT, 2) == 0, 'N_FFT phai chan de ghep cap SFBC.');
    assert(cfg.N_TX == 2 && cfg.N_RX == 2, 'SFBC Alamouti dinh nghia cho he 2x2.');
    assert(cfg.M == 16 && cfg.K_BITS == 4, 'Cau hinh danh cho 16-QAM (4 bit/ky hieu).');

    d = cfg.delays;
    w = cfg.powers;
    assert(numel(d) == numel(w), 'delays va powers phai cung do dai.');
    assert(abs(sum(w) - 1.0) < 1e-12, 'Tong cong suat tap phai bang 1.');
    assert(numel(unique(d)) == numel(d) && min(d) >= 0, 'delays phai khac nhau va khong am.');
    assert(cfg.N_CP >= max(d), 'N_CP (%d) phai >= tre lon nhat (%d) de khong con ISI.', cfg.N_CP, max(d));
    assert(max(d) < cfg.N_FFT, 'Tre lon nhat phai nho hon N_FFT.');
    assert(cfg.MIN_FRAMES >= 2 && cfg.MIN_FRAMES <= cfg.MAX_FRAMES, 'Can 2 <= MIN_FRAMES <= MAX_FRAMES.');
    assert(numel(cfg.EBN0_DB_RANGE) >= 2, 'Can it nhat 2 diem Eb/N0.');
end
