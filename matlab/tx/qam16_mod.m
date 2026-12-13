function s = qam16_mod(bits)
% QAM16_MOD  Dieu che 16-QAM vuong gan ma Gray, chuan hoa cong suat Es = 1 (Thanh vien 2).
%
% Quy uoc anh xa moi truc I, Q (theo ke hoach muc 2.2):
%   2 bit dau (b0, b1) -> truc I;  2 bit sau (b2, b3) -> truc Q
%   00 -> -3,  01 -> -1,  11 -> +1,  10 -> +3  (tat ca nhan 1/sqrt(10))
%
% Dau vao:
%   bits : vector bit 0/1 co do dai chia het cho 4
% Dau ra:
%   s    : vector cot phuc (N_syms x 1), trung binh E[|s|^2] = 1

    bits = bits(:);
    if isempty(bits) || mod(numel(bits), 4) ~= 0 || any(bits ~= 0 & bits ~= 1)
        error('qam16_mod:InvalidBits', 'bits phai la chuoi 0/1 co do dai chia het cho 4.');
    end

    % Bang tra 1-based: chi so = 2*b_msb + b_lsb + 1
    %   00 -> idx 1 -> -3
    %   01 -> idx 2 -> -1
    %   10 -> idx 3 -> +3
    %   11 -> idx 4 -> +1
    lut = [-3, -1, 3, 1];

    B = reshape(bits, 4, []);                  % Moi cot la 1 nhom 4 bit [b0; b1; b2; b3]
    idx_I = 2 * B(1, :) + B(2, :) + 1;
    idx_Q = 2 * B(3, :) + B(4, :) + 1;

    I = lut(idx_I);
    Q = lut(idx_Q);
    s = (I + 1j * Q).' / sqrt(10.0);           % Vector cot (N_syms x 1), luu y dung .' (khong lien hop)
end
