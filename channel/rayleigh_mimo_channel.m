function [h, H] = rayleigh_mimo_channel(n_blocks, n_rx, n_tx, n_fft, delays, powers)
% RAYLEIGH_MIMO_CHANNEL  Sinh kenh da duong Rayleigh (block fading) & dap ung tan so H (Thanh vien 3).
%
% Mo hinh:
%   h_rt[l] ~ CN(0, P_l), doc lap giua tap, lien ket (r, t) va tung khoi OFDM.
%   H_rt[k] = sum_l h_rt[l] * exp(-j 2 pi k d_l / N_FFT)  (DFT thong thuong, khong chia sqrt(N)).
%
% Dau vao:
%   n_blocks : so khoi OFDM (moi khoi 1 hien thuc kenh doc lap)
%   n_rx     : so anten thu (mac dinh 2)
%   n_tx     : so anten phat (mac dinh 2)
%   n_fft    : kich thuoc FFT (mac dinh 64)
%   delays   : vector do tre tap (don vi: mau)
%   powers   : vector cong suat trung binh cac tap (se chuan hoa tong = 1)
%
% Dau ra:
%   h : (L x n_blocks x n_rx x n_tx)      he so tap mien thoi gian
%   H : (n_fft x n_blocks x n_rx x n_tx)  dap ung tan so CSI hoan hao

    if nargin < 2 || isempty(n_rx),   n_rx = 2;  end
    if nargin < 3 || isempty(n_tx),   n_tx = 2;  end
    if nargin < 4 || isempty(n_fft),  n_fft = 64; end
    if nargin < 5 || isempty(delays)
        [delays, powers] = get_channel_profile('main', n_fft);
    end

    delays = delays(:).';                      % Vector hang (1 x L)
    powers = double(powers(:).');
    if numel(delays) ~= numel(powers)
        error('rayleigh_mimo_channel:LengthMismatch', 'delays va powers phai cung do dai.');
    end
    if any(powers < 0) || min(delays) < 0 || max(delays) >= n_fft
        error('rayleigh_mimo_channel:InvalidPDP', 'powers >= 0 va 0 <= delays < n_fft.');
    end
    powers = powers / sum(powers);

    L = numel(delays);
    p_scale = reshape(sqrt(powers), L, 1, 1, 1);

    % He so Gauss phuc CN(0, P_l) => bien do |h| phan bo Rayleigh
    g = (randn(L, n_blocks, n_rx, n_tx) + 1j * randn(L, n_blocks, n_rx, n_tx)) / sqrt(2.0);
    h = p_scale .* g;

    % DFT thong thuong: E(k, l) = exp(-j 2 pi (k-1) d_l / n_fft)
    k = (0 : n_fft - 1).';
    E = exp(-2j * pi * (k * delays) / n_fft);  % (n_fft x L)
    H = reshape(E * reshape(h, L, []), n_fft, n_blocks, n_rx, n_tx);
end
