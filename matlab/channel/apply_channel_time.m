function y = apply_channel_time(x, h, delays, n0)
% APPLY_CHANNEL_TIME  Tich chap tuyen tinh mien thoi gian cho kenh co dinh (Thanh vien 3).
%
% Cong thuc:
%   y[n, r] = sum_t sum_l h[l, r, t] * x[n - d_l, t] + w[n, r]
%
% Dau vao:
%   x      : (Ns x n_tx)      chuoi mau phat da chen CP
%   h      : (L x n_rx x n_tx) he so tap kenh co dinh tren chuoi x
%   delays : (1 x L)          do tre tap (mau)
%   n0     : phuong sai nhieu AWGN (mac dinh 0)
% Dau ra:
%   y      : (Ns x n_rx)      tin hieu thu (bo duoi tich chap vuot qua Ns)

    if nargin < 4 || isempty(n0)
        n0 = 0.0;
    end

    [ns, n_tx] = size(x);
    L = numel(delays);
    n_rx = size(h, 2);

    if size(h, 1) ~= L || size(h, 3) ~= n_tx
        error('apply_channel_time:ShapeMismatch', 'h phai co shape (L x n_rx x n_tx) khop voi x va delays.');
    end

    y = complex(zeros(ns, n_rx));
    for l = 1:L
        d = delays(l);
        if d >= ns
            continue;
        end
        xs = x(1 : ns - d, :);                 % Dich xuong d mau
        for r = 1:n_rx
            acc = complex(zeros(ns - d, 1));
            for t = 1:n_tx
                acc = acc + xs(:, t) * h(l, r, t);
            end
            y(d + 1 : end, r) = y(d + 1 : end, r) + acc;
        end
    end

    if n0 > 0
        y = add_awgn(y, n0);
    end
end
