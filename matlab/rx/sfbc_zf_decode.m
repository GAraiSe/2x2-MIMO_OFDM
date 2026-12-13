function z = sfbc_zf_decode(Y, H, use_approx_H)
% SFBC_ZF_DECODE  Giai ma & can bang SFBC-ZF (Zero-Forcing) 2x2 (Thanh vien 4).
%   z = (G^H G)^(-1) G^H y  (khong dieu chuan nhieu, W_ZF * G = I_2 => g_i = 1).
%
% Dau vao:
%   Y            : (N_FFT x n_blocks x 2) hoac (N_FFT x 2)
%   H            : (N_FFT x n_blocks x 2 x 2) hoac (N_FFT x 2 x 2)
%   use_approx_H : mac dinh false
%
% Dau ra:
%   z : (N_FFT x n_blocks) hoac (N_FFT x 1)

    if nargin < 3 || isempty(use_approx_H)
        use_approx_H = false;
    end

    if ndims(Y) == 2 && size(Y, 2) == 2
        n_fft = size(Y, 1);
        n_blocks = 1;
        Y = reshape(Y, n_fft, 1, 2);
        H = reshape(H, n_fft, 1, 2, 2);
    elseif ndims(Y) == 3 && size(Y, 3) == 2
        [n_fft, n_blocks, ~] = size(Y);
    else
        error('sfbc_zf_decode:InvalidShape', ...
            'Y phai co shape (N_FFT x n_blocks x 2) hoac (N_FFT x 2).');
    end

    if mod(n_fft, 2) ~= 0
        error('sfbc_zf_decode:OddSubcarriers', 'N_FFT phai chan.');
    end
    if ~isequal(size(H), [n_fft, n_blocks, 2, 2])
        error('sfbc_zf_decode:HShapeMismatch', 'H khong khop shape voi Y.');
    end

    a = 1:2:n_fft;
    b = 2:2:n_fft;
    if use_approx_H
        b_ch = a;
    else
        b_ch = b;
    end

    inv_s2 = 1.0 / sqrt(2.0);

    y1 = Y(a, :, 1);
    y2 = Y(a, :, 2);
    y3 = conj(Y(b, :, 1));
    y4 = conj(Y(b, :, 2));

    g11 =  H(a,    :, 1, 1) * inv_s2;   g12 =  H(a,    :, 1, 2) * inv_s2;
    g21 =  H(a,    :, 2, 1) * inv_s2;   g22 =  H(a,    :, 2, 2) * inv_s2;
    g31 =  conj(H(b_ch, :, 1, 2)) * inv_s2;   g32 = -conj(H(b_ch, :, 1, 1)) * inv_s2;
    g41 =  conj(H(b_ch, :, 2, 2)) * inv_s2;   g42 = -conj(H(b_ch, :, 2, 1)) * inv_s2;

    % P = G^H * G, r = G^H * y
    p11 = real(conj(g11).*g11 + conj(g21).*g21 + conj(g31).*g31 + conj(g41).*g41);
    p22 = real(conj(g12).*g12 + conj(g22).*g22 + conj(g32).*g32 + conj(g42).*g42);
    p12 = conj(g11).*g12 + conj(g21).*g22 + conj(g31).*g32 + conj(g41).*g42;
    p21 = conj(p12);

    r1 = conj(g11).*y1 + conj(g21).*y2 + conj(g31).*y3 + conj(g41).*y4;
    r2 = conj(g12).*y1 + conj(g22).*y2 + conj(g32).*y3 + conj(g42).*y4;

    detP = max(real(p11 .* p22 - p12 .* p21), 1e-30);

    z = complex(zeros(n_fft, n_blocks));
    z(1:2:end, :) = ( p22 .* r1 - p12 .* r2) ./ detP;
    z(2:2:end, :) = (-p21 .* r1 + p11 .* r2) ./ detP;
end
