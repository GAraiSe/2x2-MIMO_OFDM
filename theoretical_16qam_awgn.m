function [ber, ser] = theoretical_16qam_awgn(ebn0_db)
% THEORETICAL_16QAM_AWGN  Cong thuc chinh xac BER va SER cua 16-QAM Gray tren kenh AWGN.
%   Khong can Communications Toolbox (chi dung ham co ban erfc).
%
% Cong thuc (voi A = sqrt(0.8 * Eb/N0), Q(x) = 0.5 * erfc(x / sqrt(2))):
%   SER = 3*Q(A) - (9/4)*Q(A)^2
%   BER = (3/4)*Q(A) + (1/2)*Q(3A) - (1/4)*Q(5A)

    q_func = @(x) 0.5 * erfc(double(x) / sqrt(2.0));

    gamma_b = 10.0 .^ (double(ebn0_db) / 10.0);
    A = sqrt(0.8 * gamma_b);
    q = q_func(A);

    ser = 3.0 * q - 2.25 * (q .^ 2);
    ber = 0.75 * q + 0.5 * q_func(3.0 * A) - 0.25 * q_func(5.0 * A);
end
