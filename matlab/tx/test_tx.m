function test_tx()
% TEST_TX  Kiem thu doc lap module phia phat (tx/) cua Thanh vien 2.
% Chay tu thu muc matlab/:  addpath('tx'); test_tx

    rng(2026, 'twister');
    n_fft = 64;
    n_cp  = 16;
    n_blk = 100;

    % 1. Kiem tra 16-QAM Gray du 16 diem & Es = 1
    idx = (0:15).';
    bits16 = zeros(64, 1);
    for k = 1:16
        v = idx(k);
        bits16(4*(k-1)+1 : 4*k) = [bitget(v,4); bitget(v,3); bitget(v,2); bitget(v,1)];
    end
    s16 = qam16_mod(bits16);
    assert(numel(unique(round(s16, 9))) == 16, '16-QAM phai co du 16 diem phan biet.');
    assert(abs(mean(abs(s16).^2) - 1.0) < 1e-12, '16-QAM phai co Es = 1.');

    % 2. Kiem tra luong 1 khoi (1-D)
    bits1 = gen_bit(n_fft * 4);
    s1 = qam16_mod(bits1);
    X1 = sfbc_encode(s1);
    assert(isequal(size(X1), [n_fft, 2]), 'SFBC 1 khoi phai co shape (N_FFT, 2).');
    assert(all(isfinite(X1(:))), 'SFBC khong duoc co NaN/Inf.');

    % 3. Kiem tra luong nhieu khoi (2-D -> 3-D) + OFDM
    bits = gen_bit(n_blk * n_fft * 4);
    s = reshape(qam16_mod(bits), n_fft, n_blk);
    X = sfbc_encode(s);
    assert(isequal(size(X), [n_fft, n_blk, 2]), 'SFBC lo phai co shape (N_FFT, n_blk, 2).');

    p_freq_mat = sum(abs(X).^2, 3);
    p_freq = mean(p_freq_mat(:));
    assert(abs(p_freq - 1.0) < 0.05, 'Tong cong suat 2 anten phai ~ 1.');

    % Kiem tra chinh xac ma tran Alamouti
    assert(max(abs(X(1, :, 1) - s(1, :) / sqrt(2))) < 1e-12);
    assert(max(abs(X(2, :, 1) - (-conj(s(2, :)) / sqrt(2)))) < 1e-12);
    assert(max(abs(X(1, :, 2) - s(2, :) / sqrt(2))) < 1e-12);
    assert(max(abs(X(2, :, 2) - (conj(s(1, :)) / sqrt(2)))) < 1e-12);

    x = ofdm_mod(X, n_cp);
    assert(isequal(size(x), [n_blk * (n_fft + n_cp), 2]), 'ofdm_mod sai kich thuoc.');
    p_time = mean(sum(abs(x).^2, 2));
    assert(abs(p_time - 1.0) < 0.05, 'Cong suat mien thoi gian phai ~ 1 (IFFT ortho).');

    xb = reshape(x, n_fft + n_cp, n_blk, 2);
    cp_diff = xb(1:n_cp, :, :) - xb(end-n_cp+1:end, :, :);
    assert(max(abs(cp_diff(:))) < 1e-12, ...
        'CP phai trung voi n_cp mau cuoi cua phan huu ich.');

    fprintf('[OK] test_tx: gen_bit -> qam16_mod -> sfbc_encode -> ofdm_mod dat toan bo.\n');
end
