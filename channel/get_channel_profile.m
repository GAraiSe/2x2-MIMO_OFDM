function [delays, powers, corr1] = get_channel_profile(name, n_fft, dk)
% GET_CHANNEL_PROFILE  Tra ve PDP (delays, powers) va do tuong quan tan so ly thuyet (Thanh vien 3).
%
% Su dung:
%   [delays, powers]        = get_channel_profile('main')
%   [delays, powers, corr1] = get_channel_profile('long', 64, 1)

    if nargin < 1 || isempty(name)
        name = 'main';
    elseif isstring(name)
        name = char(name);
    end
    if nargin < 2 || isempty(n_fft)
        n_fft = 64;
    end
    if nargin < 3 || isempty(dk)
        dk = 1;
    end

    switch lower(name)
        case 'main'
            delays = [0, 1, 2, 3];
            powers = [0.25, 0.25, 0.25, 0.25];
        case 'flat'
            delays = 0;
            powers = 1.0;
        case 'long'
            delays = [0, 5, 10, 15];
            powers = [0.25, 0.25, 0.25, 0.25];
        otherwise
            error('get_channel_profile:InvalidName', ...
                'Profile ''%s'' khong hop le. Chon ''main'', ''flat'', hoac ''long''.', name);
    end

    powers = powers / sum(powers);
    % Do lon tuong quan tan so ly thuyet |R(dk)| = |sum_l P_l * exp(-j 2 pi dk d_l / N_FFT)|
    corr1 = abs(sum(powers .* exp(-2j * pi * dk * delays / n_fft)));
end
