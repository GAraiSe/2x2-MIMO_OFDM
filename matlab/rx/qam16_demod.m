function [bits, s_hat] = qam16_demod(s)
% QAM16_DEMOD  Giai dieu che cung 16-QAM vuong ma Gray (Thanh vien 4).
%
% Khop nguoc 1-1 voi tx/qam16_mod.m (Es = 1):
%   Nhan truc I, Q voi sqrt(10) -> nguong quyet dinh {-2, 0, +2}:
%     x < -2        -> 00 (-3/sqrt(10))
%     -2 <= x < 0   -> 01 (-1/sqrt(10))
%     0  <= x < +2  -> 11 (+1/sqrt(10))
%     x >= +2       -> 10 (+3/sqrt(10))
%
% Dau vao:
%   s     : mang ky hieu phuc kich thuoc bat ky (tu trai phang theo thu tu cot)
% Dau ra:
%   bits  : vector cot (4*numel(s) x 1) chua bit 0/1
%   s_hat : (tuy chon) vector cot ky hieu quyet dinh cung tren chom sao chuan Es = 1

    s = s(:);
    if isempty(s)
        error('qam16_demod:EmptyInput', 'Mang ky hieu dau vao s khong duoc rong.');
    end

    scale = sqrt(10.0);
    I_s = real(s) * scale;
    Q_s = imag(s) * scale;

    % b0, b2: bit dau (>= 0 -> 1, < 0 -> 0)
    % b1, b3: bit bien do (|x| < 2 -> 1 ung muc +-1, |x| >= 2 -> 0 ung muc +-3)
    b0 = double(I_s >= 0.0);
    b1 = double(abs(I_s) < 2.0);
    b2 = double(Q_s >= 0.0);
    b3 = double(abs(Q_s) < 2.0);

    B = [b0.'; b1.'; b2.'; b3.'];              % 4 x N_syms
    bits = B(:);                               % 4*N_syms x 1

    if nargout >= 2
        I_hat = (2.0 * b0 - 1.0) .* (3.0 - 2.0 * b1);
        Q_hat = (2.0 * b2 - 1.0) .* (3.0 - 2.0 * b3);
        s_hat = (I_hat + 1j * Q_hat) / scale;
    end
end
