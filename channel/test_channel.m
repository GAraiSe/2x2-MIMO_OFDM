function test_channel()
% TEST_CHANNEL  Kiem thu doc lap module kenh (channel/) cua Thanh vien 3.
% Chay tu thu muc matlab/:  addpath('tx', 'channel', 'rx'); test_channel

    rng(2026, 'twister');
    n_fft = 64;
    n_cp  = 16;

    % 1. Kiem tra 3 profile va tuong quan tan so ly thuyet
    [~, p_m, c_m] = get_channel_profile('main', n_fft, 1);
    [~, p_f, c_f] = get_channel_profile('flat', n_fft, 1);
    [~, p_l, c_l] = get_channel_profile('long', n_fft, 1);
    assert(abs(sum(p_m) - 1) < 1e-12 && abs(c_m - 0.994) < 1e-3);
    assert(abs(sum(p_f) - 1) < 1e-12 && abs(c_f - 1.000) < 1e-12);
    assert(abs(sum(p_l) - 1) < 1e-12 && abs(c_l - 0.855) < 1e-3);
    fprintf('[OK] Test 1: Profile kenh & tuong quan ke (0.994 / 1.000 / 0.855).\n');

    % 2. Thong ke kenh Rayleigh: E|H|^2 = 1, E|H| ~ sqrt(pi)/2 = 0.8862
    [d, p] = get_channel_profile('main', n_fft);
    [~, H] = rayleigh_mimo_channel(5000, 2, 2, n_fft, d, p);
    e_pow = mean(abs(H(:)).^2);
    e_amp = mean(abs(H(:)));
    assert(abs(e_pow - 1.0) < 0.03, 'E|H|^2 phai ~ 1.');
    assert(abs(e_amp - sqrt(pi)/2) < 0.015, 'E|H| phai ~ sqrt(pi)/2 (phan bo Rayleigh).');
    fprintf('[OK] Test 2: Thong ke Rayleigh (E|H|^2 = %.4f, E|H| = %.4f ~ 0.8862).\n', e_pow, e_amp);

    % 3. Phuong sai nhieu AWGN bao toan qua FFT ortho
    n0 = 0.025;
    w = add_awgn(complex(zeros(n_fft, 2000)), n0);
    W = fft(w, n_fft, 1) / sqrt(n_fft);
    assert(abs(mean(abs(w(:)).^2) / n0 - 1.0) < 0.02);
    assert(abs(mean(abs(W(:)).^2) / n0 - 1.0) < 0.02);
    fprintf('[OK] Test 3: AWGN dung phuong sai N0 o ca hai mien (Parseval).\n');

    % 4. Tich chap mien thoi gian + CP du dai == H*X mien tan so; CP ngan gay ISI
    n_blk = 40;
    X = (randn(n_fft, n_blk, 2) + 1j * randn(n_fft, n_blk, 2)) / 2.0;
    x_time = sqrt(n_fft) * ifft(X, n_fft, 1);
    x_cp = reshape([x_time(end-n_cp+1:end, :, :); x_time], n_blk*(n_fft+n_cp), 2);

    [dl, pl] = get_channel_profile('long', n_fft);
    [y, Hl] = rayleigh_awgn_channel(x_cp, 300.0, n_fft, n_cp, dl, pl, 2);
    yb = reshape(y, n_fft + n_cp, n_blk, 2);
    Y = fft(yb(n_cp+1:end, :, :), n_fft, 1) / sqrt(n_fft);

    Y_ref = complex(zeros(n_fft, n_blk, 2));
    for r = 1:2
        Y_ref(:, :, r) = Hl(:, :, r, 1) .* X(:, :, 1) + Hl(:, :, r, 2) .* X(:, :, 2);
    end
    err_long = max(abs(Y(:) - Y_ref(:)));
    assert(err_long < 1e-9, 'CP = 16 >= d_max = 15 thi Y phai trung H*X.');

    % CP ngan = 8 < 15 -> phai co ISI ro ret
    n_cp_short = 8;
    x_cp_s = reshape([x_time(end-n_cp_short+1:end, :, :); x_time], n_blk*(n_fft+n_cp_short), 2);
    [y_s, Hl_s] = rayleigh_awgn_channel(x_cp_s, 300.0, n_fft, n_cp_short, dl, pl, 2);
    yb_s = reshape(y_s, n_fft + n_cp_short, n_blk, 2);
    Y_s = fft(yb_s(n_cp_short+1:end, :, :), n_fft, 1) / sqrt(n_fft);
    Y_ref_s = complex(zeros(n_fft, n_blk, 2));
    for r = 1:2
        Y_ref_s(:, :, r) = Hl_s(:, :, r, 1) .* X(:, :, 1) + Hl_s(:, :, r, 2) .* X(:, :, 2);
    end
    err_isi = max(abs(Y_s(:) - Y_ref_s(:)));
    assert(err_isi > 1e-2, 'CP ngan hon d_max phai gay ISI.');
    fprintf('[OK] Test 4: CP = 16 -> Y == H*X (lech %.2e); CP = 8 -> ISI ro (lech %.2e).\n', err_long, err_isi);
end
