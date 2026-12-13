function Y = ofdm_demod(rx_time, n_fft, n_cp)
% OFDM_DEMOD  Giai dieu che OFDM phia thu: bo CP + FFT truc giao (Thanh vien 4).
%
% Dau vao:
%   rx_time : (n_blocks*(n_fft+n_cp) x n_rx) chuoi mau thu mien thoi gian
%   n_fft   : kich thuoc FFT (mac dinh 64)
%   n_cp    : do dai CP (mac dinh 16)
%
% Dau ra:
%   Y : (n_fft x n_blocks x n_rx) luoi tan so (hoac n_fft x n_blocks neu n_rx == 1)
%
% Chuan hoa:
%   Chia sqrt(n_fft) sau fft() de tuong duong norm='ortho' => bao toan N0 (Parseval).

    if nargin < 2 || isempty(n_fft), n_fft = 64; end
    if nargin < 3 || isempty(n_cp),  n_cp  = 16; end

    if n_fft <= 0 || n_cp < 0
        error('ofdm_demod:InvalidParams', 'n_fft phai > 0 va n_cp phai >= 0.');
    end

    [ns, n_rx] = size(rx_time);
    blk = n_fft + n_cp;
    if ns == 0 || mod(ns, blk) ~= 0
        error('ofdm_demod:InvalidLength', ...
            'So mau thu (%d) phai la boi duong cua N_FFT + N_CP = %d.', ns, blk);
    end

    n_blocks = ns / blk;
    rx_blocks = reshape(rx_time, blk, n_blocks, n_rx);
    rx_no_cp  = rx_blocks(n_cp + 1 : n_cp + n_fft, :, :);
    Y = fft(rx_no_cp, n_fft, 1) / sqrt(n_fft);
end
