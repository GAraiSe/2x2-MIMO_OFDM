function y = add_awgn(x, n0)
% ADD_AWGN  Cong nhieu trang Gauss phuc CN(0, n0) doc lap tren moi mau va moi anten (Thanh vien 3).
%
% Dau vao:
%   x  : mang tin hieu phuc kich thuoc bat ky
%   n0 : phuong sai nhieu phuc N0 (>= 0), moi truc I/Q mang N0/2
% Dau ra:
%   y  : x + w voi E[|w|^2] = n0

    if n0 < 0
        error('add_awgn:NegativeNoise', 'Phuong sai nhieu n0 phai >= 0.');
    end
    if n0 == 0
        y = x;
        return;
    end

    sz = size(x);
    w = sqrt(n0 / 2.0) * (randn(sz) + 1j * randn(sz));
    y = x + w;
end
