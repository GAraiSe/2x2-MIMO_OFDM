function [y, H] = rayleigh_awgn_channel(x, snr_db, n_fft, n_cp, delays, powers, n_rx)
% RAYLEIGH_AWGN_CHANNEL  Khoi kenh Rayleigh da duong + AWGN hoan chinh (Thanh vien 3).
%   Ho tro ca 2x2 MIMO (n_tx=2, n_rx=2) lan 1x1 SISO (n_tx=1, n_rx=1).
%
% Dau vao:
%   x      : (n_blocks*(n_fft+n_cp) x n_tx) tin hieu phat mien thoi gian da chen CP
%   snr_db : Es/N0 (dB) voi Es = 1 => N0 = 10^(-snr_db/10) (khong phu thuoc fading)
%   n_fft  : kich thuoc FFT (mac dinh 64)
%   n_cp   : do dai CP (mac dinh 16)
%   delays : vector do tre tap (mac dinh [0, 1, 2, 3])
%   powers : vector cong suat tap (mac dinh [0.25, 0.25, 0.25, 0.25])
%   n_rx   : so anten thu (mac dinh bang n_tx)
%
% Dau ra:
%   y : (n_blocks*(n_fft+n_cp) x n_rx)  tin hieu thu (tich chap that + overlap-add ISI + AWGN)
%   H : (n_fft x n_blocks x n_rx x n_tx) dap ung tan so kenh tung khoi (CSI hoan hao)

    if nargin < 3 || isempty(n_fft),  n_fft = 64; end
    if nargin < 4 || isempty(n_cp),   n_cp = 16;  end
    if nargin < 5 || isempty(delays)
        [delays, powers] = get_channel_profile('main', n_fft);
    end

    [ns, n_tx] = size(x);
    if nargin < 7 || isempty(n_rx)
        n_rx = n_tx;
    end

    blk = n_fft + n_cp;
    if mod(ns, blk) ~= 0 || ns == 0
        error('rayleigh_awgn_channel:InvalidLength', ...
            'So mau cua x (%d) phai la boi duong cua N_FFT + N_CP = %d.', ns, blk);
    end
    n_blocks = ns / blk;

    % 1. Sinh n_blocks hien thuc kenh doc lap (block fading)
    [h, H] = rayleigh_mimo_channel(n_blocks, n_rx, n_tx, n_fft, delays, powers);

    % 2. Cat thanh tung khoi, dem d_max so 0 de giu tron duoi tich chap
    dmax = max(delays);
    L = numel(delays);
    xb = reshape(x, blk, n_blocks, n_tx);
    if dmax > 0
        xb_pad = [xb; complex(zeros(dmax, n_blocks, n_tx))];
    else
        xb_pad = xb;
    end

    % 3. Tich chap tung khoi voi kenh cua chinh khoi do (vector hoa tren tat ca khoi)
    yb = complex(zeros(blk + dmax, n_blocks, n_rx));
    for l = 1:L
        d = delays(l);
        xs = xb_pad(1 : blk + dmax - d, :, :);
        for r = 1:n_rx
            acc = complex(zeros(blk + dmax - d, n_blocks));
            for t = 1:n_tx
                h_rt = reshape(h(l, :, r, t), 1, n_blocks);
                acc = acc + xs(:, :, t) .* h_rt;
            end
            yb(d + 1 : end, :, r) = yb(d + 1 : end, :, r) + acc;
        end
    end

    % 4. Overlap-add duoi tich chap khoi truoc sang dau khoi sau (mo phong dung ISI)
    y_blk = yb(1:blk, :, :);
    if dmax > 0 && n_blocks > 1
        y_blk(1:dmax, 2:end, :) = y_blk(1:dmax, 2:end, :) + yb(blk + 1 : blk + dmax, 1:end-1, :);
    end
    y = reshape(y_blk, ns, n_rx);

    % 5. Cong AWGN voi N0 = 10^(-snr_db/10) doc lap tren moi anten thu
    n0 = 10.0 ^ (-double(snr_db) / 10.0);
    y = add_awgn(y, n0);
end
