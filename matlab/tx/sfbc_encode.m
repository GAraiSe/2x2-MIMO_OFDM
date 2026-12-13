function X = sfbc_encode(s)
% SFBC_ENCODE  Ma hoa SFBC Alamouti 2x2 tren tung cap song mang lien ke (Thanh vien 2).
%
% Cong thuc tren cap song mang (a = 2p-1, b = 2p) trong chi so 1-based MATLAB:
%   Anten 1 (X(..., 1)):  s1/sqrt(2)  tai a,  -conj(s2)/sqrt(2) tai b
%   Anten 2 (X(..., 2)):  s2/sqrt(2)  tai a,   conj(s1)/sqrt(2) tai b
%
% Ho tro ca hai kieu dau vao:
%   - 1 khoi OFDM : s co kich thuoc (N_FFT x 1)         -> X co kich thuoc (N_FFT x 2)
%   - Lo n khoi   : s co kich thuoc (N_FFT x n_blocks)  -> X co kich thuoc (N_FFT x n_blocks x 2)

    if isvector(s) && size(s, 2) == 1
        single_block = true;
    elseif ndims(s) == 2
        single_block = false;
    else
        error('sfbc_encode:InvalidShape', 's phai la vector cot (N_FFT x 1) hoac ma tran (N_FFT x n_blocks).');
    end

    [n_fft, n_blocks] = size(s);
    if mod(n_fft, 2) ~= 0
        error('sfbc_encode:OddSubcarriers', 'So song mang con N_FFT (%d) phai chan.', n_fft);
    end

    s1 = s(1:2:end, :);                        % Ky hieu le (chi so 1, 3, 5, ...)
    s2 = s(2:2:end, :);                        % Ky hieu chan (chi so 2, 4, 6, ...)

    X = complex(zeros(n_fft, n_blocks, 2));
    X(1:2:end, :, 1) =  s1;
    X(2:2:end, :, 1) = -conj(s2);
    X(1:2:end, :, 2) =  s2;
    X(2:2:end, :, 2) =  conj(s1);

    X = X / sqrt(2.0);

    if single_block
        X = reshape(X, n_fft, 2);              % (N_FFT x 2) cho 1 khoi don
    end
end
