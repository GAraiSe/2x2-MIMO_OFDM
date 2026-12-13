function x = ofdm_mod(X, n_cp)
% OFDM_MOD  Dieu che OFDM phia phat: IFFT truc giao + chen tien to vong CP (Thanh vien 2).
%
% Dau vao:
%   X    : luoi tan so kich thuoc (N_FFT x n_blocks x N_TX) hoac (N_FFT x n_blocks) cho SISO
%   n_cp : do dai Cyclic Prefix (mac dinh 16)
%
% Dau ra:
%   x    : chuoi mau mien thoi gian kich thuoc (n_blocks*(N_FFT+n_cp) x N_TX)
%
% Chuan hoa:
%   MATLAB ifft chia cho N_FFT; nhan them sqrt(N_FFT) de tuong duong norm='ortho'
%   => bao toan nang luong giua mien tan so va mien thoi gian (E|x|^2 = E|X|^2).

    if nargin < 2 || isempty(n_cp)
        n_cp = 16;
    end
    if n_cp < 0 || n_cp ~= floor(n_cp)
        error('ofdm_mod:InvalidCP', 'n_cp phai la so nguyen khong am.');
    end

    n_fft = size(X, 1);
    if n_cp > n_fft
        error('ofdm_mod:CPTooLong', 'n_cp (%d) khong duoc lon hon N_FFT (%d).', n_cp, n_fft);
    end

    if ndims(X) == 2
        n_blocks = size(X, 2);
        n_tx = 1;
        X = reshape(X, n_fft, n_blocks, 1);
    else
        n_blocks = size(X, 2);
        n_tx = size(X, 3);
    end

    % IFFT truc giao theo truc 1 (truc song mang con)
    x_time = sqrt(n_fft) * ifft(X, n_fft, 1);

    % Chen CP: chep n_cp mau cuoi len dau moi khoi OFDM
    if n_cp > 0
        x_cp = [x_time(end - n_cp + 1 : end, :, :); x_time];
    else
        x_cp = x_time;
    end

    % Noi lien tiep cac khoi thanh chuoi mau cho tung anten phat: (n_blocks*(N_FFT+n_cp) x N_TX)
    x = reshape(x_cp, n_blocks * (n_fft + n_cp), n_tx);
end
