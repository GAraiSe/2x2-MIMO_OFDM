function bits = gen_bit(n_bits)
% GEN_BIT  Sinh chuoi bit nhi phan ngau nhien (0 hoac 1) chia het cho 4 (Thanh vien 2).
%
% Dau vao:
%   n_bits : so nguyen duong chia het cho 4
% Dau ra:
%   bits   : vector cot (n_bits x 1) kieu double chua gia tri 0/1

    if ~isscalar(n_bits) || ~isnumeric(n_bits) || n_bits <= 0 || ...
            n_bits ~= floor(n_bits) || mod(n_bits, 4) ~= 0
        error('gen_bit:InvalidLength', 'n_bits phai la so nguyen duong chia het cho 4.');
    end

    bits = randi([0, 1], n_bits, 1);
end
