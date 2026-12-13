function z = sfbc_mmse_decode(Y, H, noise_var, es, use_approx_H)
% SFBC_MMSE_DECODE  Giai ma & can bang SFBC-MMSE 2x2 co hieu chinh gain g_i (Thanh vien 4).
%
% Mo hinh tren cap song mang (a = 2p-1, b = 2p):
%   y = [Y1[a]; Y2[a]; conj(Y1[b]); conj(Y2[b])] = G * [s1; s2] + n
%   G = (1/sqrt(2)) * [ H11[a],    H12[a]   ;
%                       H21[a],    H22[a]   ;
%                       H12*[b],  -H11*[b]  ;
%                       H22*[b],  -H21*[b]  ]
%   A = G^H G + (N0 / Es) * I_2
%   s_tilde = A^(-1) G^H y
%   g_i     = Re([A^(-1) G^H G]_ii)
%   z_i     = s_tilde_i / g_i      (khu co chom sao 16-QAM)
%
% Dau vao:
%   Y            : (N_FFT x n_blocks x 2) hoac (N_FFT x 2) cho 1 khoi don
%   H            : (N_FFT x n_blocks x 2 x 2) hoac (N_FFT x 2 x 2)
%   noise_var    : phuong sai nhieu N0 (>= 0)
%   es           : nang luong ky hieu trung binh (mac dinh 1.0)
%   use_approx_H : neu true, dung H[a] thay H[b] de do san loi tren kenh 'long' (mac dinh false)
%
% Dau ra:
%   z : (N_FFT x n_blocks) hoac (N_FFT x 1) — ky hieu sau can bang dua vao qam16_demod

    if nargin < 4 || isempty(es),           es = 1.0;            end
    if nargin < 5 || isempty(use_approx_H), use_approx_H = false; end

    if noise_var < 0
        error('sfbc_mmse_decode:NegativeNoise', 'noise_var (N0) phai >= 0.');
    end
    if es <= 0
        error('sfbc_mmse_decode:InvalidEs', 'es phai > 0.');
    end

    % Chuan hoa ve dang theo lo (N_FFT x n_blocks x 2)
    if ndims(Y) == 2 && size(Y, 2) == 2
        n_fft = size(Y, 1);
        n_blocks = 1;
        Y = reshape(Y, n_fft, 1, 2);
        H = reshape(H, n_fft, 1, 2, 2);
    elseif ndims(Y) == 3 && size(Y, 3) == 2
        [n_fft, n_blocks, ~] = size(Y);
    else
        error('sfbc_mmse_decode:InvalidShape', ...
            'Y phai co shape (N_FFT x n_blocks x 2) hoac (N_FFT x 2).');
    end

    if mod(n_fft, 2) ~= 0
        error('sfbc_mmse_decode:OddSubcarriers', 'N_FFT phai chan.');
    end
    if ~isequal(size(H), [n_fft, n_blocks, 2, 2])
        error('sfbc_mmse_decode:HShapeMismatch', 'H khong khop shape voi Y.');
    end

    a = 1:2:n_fft;
    b = 2:2:n_fft;
    if use_approx_H
        b_ch = a;
    else
        b_ch = b;
    end

    inv_s2 = 1.0 / sqrt(2.0);

    % Vector quan sat y (4 hang, moi hang co size N_PAIRS x n_blocks)
    y1 = Y(a, :, 1);
    y2 = Y(a, :, 2);
    y3 = conj(Y(b, :, 1));
    y4 = conj(Y(b, :, 2));

    % Ma tran kenh tuong duong G (4 x 2)
    g11 =  H(a,    :, 1, 1) * inv_s2;   g12 =  H(a,    :, 1, 2) * inv_s2;
    g21 =  H(a,    :, 2, 1) * inv_s2;   g22 =  H(a,    :, 2, 2) * inv_s2;
    g31 =  conj(H(b_ch, :, 1, 2)) * inv_s2;   g32 = -conj(H(b_ch, :, 1, 1)) * inv_s2;
    g41 =  conj(H(b_ch, :, 2, 2)) * inv_s2;   g42 = -conj(H(b_ch, :, 2, 1)) * inv_s2;

    % P = G^H * G (Hermitian 2x2)
    p11 = real(conj(g11).*g11 + conj(g21).*g21 + conj(g31).*g31 + conj(g41).*g41);
    p22 = real(conj(g12).*g12 + conj(g22).*g22 + conj(g32).*g32 + conj(g42).*g42);
    p12 = conj(g11).*g12 + conj(g21).*g22 + conj(g31).*g32 + conj(g41).*g42;
    p21 = conj(p12);

    % r = G^H * y (2x1)
    r1 = conj(g11).*y1 + conj(g21).*y2 + conj(g31).*y3 + conj(g41).*y4;
    r2 = conj(g12).*y1 + conj(g22).*y2 + conj(g32).*y3 + conj(g42).*y4;

    % A = P + (N0 / Es) * I_2 — nghich dao dong dang 2x2 vector hoa toan lo
    alpha = double(noise_var) / double(es);
    a11 = p11 + alpha;
    a22 = p22 + alpha;
    p12_sq = real(p12 .* p21);
    detA = max(real(a11 .* a22) - p12_sq, 1e-30);

    s1_tilde = ( a22 .* r1 - p12 .* r2) ./ detA;
    s2_tilde = (-p21 .* r1 + a11 .* r2) ./ detA;

    % Hieu chinh gain g_i = Re([A^(-1) * P]_ii) cho 16-QAM
    gain1 = max((a22 .* p11 - p12_sq) ./ detA, 1e-30);
    gain2 = max((a11 .* p22 - p12_sq) ./ detA, 1e-30);

    z = complex(zeros(n_fft, n_blocks));
    z(1:2:end, :) = s1_tilde ./ gain1;
    z(2:2:end, :) = s2_tilde ./ gain2;
end
