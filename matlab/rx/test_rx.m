function test_rx()
% TEST_RX  Kiem thu doc lap module phia thu (rx/) noi vong kin voi tx/ va channel/ (Thanh vien 4).
% Chay tu thu muc matlab/:  addpath('tx', 'channel', 'rx'); test_rx

    rng(2026, 'twister');
    n_fft = 64;
    n_cp  = 16;

    % 1. Vong kin 16-QAM Gray du 16 diem & 3 nguong I/Q
    bits16 = zeros(64, 1);
    for k = 1:16
        v = k - 1;
        bits16(4*(k-1)+1 : 4*k) = [bitget(v,4); bitget(v,3); bitget(v,2); bitget(v,1)];
    end
    s16 = qam16_mod(bits16);
    [b_hat, s_hat] = qam16_demod(s16);
    assert(isequal(b_hat, bits16), 'Sai anh xa Gray so voi tx/qam16_mod.');
    assert(max(abs(s_hat - s16)) < 1e-12, 's_hat khong khop s16.');

    probe = [-2.01; -1.99; -0.01; 0.01; 1.99; 2.01] / sqrt(10.0);
    bp = reshape(qam16_demod(probe + 1j * probe), 4, 6).';
    expect_2b = [0 0; 0 1; 0 1; 1 1; 1 1; 1 0];
    assert(isequal(bp(:, 1:2), expect_2b) && isequal(bp(:, 3:4), expect_2b), 'Sai nguong quyet dinh I/Q.');
    fprintf('[OK] Test 1: qam16_demod khop 100%% 16 diem Gray & 3 nguong quyet dinh.\n');

    % 2. ofdm_demod khoi phuc X & bao toan N0
    n_blk = 200;
    X = (randn(n_fft, n_blk, 2) + 1j * randn(n_fft, n_blk, 2)) / sqrt(2.0);
    x = ofdm_mod(X, n_cp);
    Y = ofdm_demod(x, n_fft, n_cp);
    assert(isequal(size(Y), [n_fft, n_blk, 2]) && max(abs(Y(:) - X(:))) < 1e-12);
    n0 = 0.025;
    W = ofdm_demod(add_awgn(complex(zeros(n_blk*(n_fft+n_cp), 2)), n0), n_fft, n_cp);
    ratio = mean(abs(W(:)).^2) / n0;
    assert(abs(ratio - 1.0) < 0.04, 'Sai phuong sai nhieu sau FFT ortho.');
    fprintf('[OK] Test 2: ofdm_demod chuan shape & bao toan N0 (do/N0 = %.4f).\n', ratio);

    % 3. Kenh chon loc manh ('long') khong nhieu -> BER = SER = 0 (ca MMSE va ZF)
    n_blk3 = 25;
    bits = gen_bit(n_blk3 * n_fft * 4);
    s = reshape(qam16_mod(bits), n_fft, n_blk3);
    x3 = ofdm_mod(sfbc_encode(s), n_cp);
    [dl, pl] = get_channel_profile('long', n_fft);
    [y3, H3] = rayleigh_awgn_channel(x3, 300.0, n_fft, n_cp, dl, pl, 2);
    Y3 = ofdm_demod(y3, n_fft, n_cp);
    z_mmse = sfbc_mmse_decode(Y3, H3, 1e-12);
    z_zf   = sfbc_zf_decode(Y3, H3);
    assert(max(abs(z_mmse(:) - s(:))) < 1e-8 && max(abs(z_zf(:) - s(:))) < 1e-8);
    assert(isequal(qam16_demod(z_mmse), bits) && isequal(qam16_demod(z_zf), bits));
    fprintf('[OK] Test 3: Kenh chon loc manh khong nhieu -> BER = SER = 0 (MMSE & ZF).\n');

    % 4. Kenh phang ('flat') co nhieu 5 dB -> MMSE sau chia g_i trung khit ZF
    [df, pf] = get_channel_profile('flat', n_fft);
    ebn0_db = 5.0;
    snr_db  = ebn0_db + 10.0 * log10(4.0);
    n0_5    = 10.0 ^ (-snr_db / 10.0);
    [yf, Hf] = rayleigh_awgn_channel(x3, snr_db, n_fft, n_cp, df, pf, 2);
    Yf = ofdm_demod(yf, n_fft, n_cp);
    diff_flat = max(abs(sfbc_mmse_decode(Yf, Hf, n0_5) - sfbc_zf_decode(Yf, Hf)), [], 1);
    assert(max(diff_flat) < 1e-12, 'Kenh phang MMSE phai trung ZF.');
    fprintf('[OK] Test 4: Kenh phang 5 dB -> MMSE trung khit ZF (lech toi da %.2e).\n', max(diff_flat));

    % 5. Kiem nhanh BER kenh 'main' 5 dB & san loi use_approx_H tren kenh 'long' 15 dB
    n_blk5 = 400;
    bits5 = gen_bit(n_blk5 * n_fft * 4);
    s5 = reshape(qam16_mod(bits5), n_fft, n_blk5);
    x5 = ofdm_mod(sfbc_encode(s5), n_cp);

    [dm, pm] = get_channel_profile('main', n_fft);
    [ym, Hm] = rayleigh_awgn_channel(x5, snr_db, n_fft, n_cp, dm, pm, 2);
    Ym = ofdm_demod(ym, n_fft, n_cp);
    ber_m = mean(bits5 ~= qam16_demod(sfbc_mmse_decode(Ym, Hm, n0_5)));
    assert(ber_m > 0.015 && ber_m < 0.030, 'BER 5 dB kenh main lech bat thuong.');

    snr_15 = 15.0 + 10.0 * log10(4.0);
    n0_15  = 10.0 ^ (-snr_15 / 10.0);
    [yl, Hl] = rayleigh_awgn_channel(x5, snr_15, n_fft, n_cp, dl, pl, 2);
    Yl = ofdm_demod(yl, n_fft, n_cp);
    ber_exact  = mean(bits5 ~= qam16_demod(sfbc_mmse_decode(Yl, Hl, n0_15, 1.0, false)));
    ber_approx = mean(bits5 ~= qam16_demod(sfbc_mmse_decode(Yl, Hl, n0_15, 1.0, true)));
    assert(ber_exact < 0.005 && ber_approx > 0.10, 'Co use_approx_H khong tai hien san loi.');
    fprintf('[OK] Test 5: Kenh main 5 dB BER = %.4f | Kenh long 15 dB exact = %.5f vs approx = %.4f.\n', ...
        ber_m, ber_exact, ber_approx);
    fprintf('\nTat ca 5 test phan thu (rx/) deu dat.\n');
end
