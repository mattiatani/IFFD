function y = apply_Ureg(x, p, D, adj)
% APPLY_UREG Applies U_reg or its transpose U_reg' along the columns of x.
%
% Syntax:
%   y = apply_Ureg(x, p, D)
%   y = apply_Ureg(x, p, D, 'adjoint')
%
% Inputs:
%   x   : vector or matrix of size n_reg x K
%   p   : spline degree (non-negative integer)
%   D   : subset of [0, 1] specifying Dirichlet endpoints (e.g., [], [0], [1], [0, 1])
%   adj : optional string 'adjoint' to apply U_reg' (omit for forward transform)
%
% Output:
%   y   : transformed array of size n_reg x K

if nargin < 4
    is_adj = false;
elseif strcmp(adj, 'adjoint')
    is_adj = true;
else
    error('Invalid fourth argument: omit for the forward transform or pass ''adjoint''.');
end

n_reg = size(x, 1);

if mod(p, 2) == 1  % Odd degree
    if isequal(D, [0, 1]) % n_reg = n - 1
        y = dst1(x);
    elseif isequal(D, 0) % n_reg = n
        if is_adj
            y = dst3(x); % n_reg = n
        else
            y = dst2(x); % n_reg = n + 1
        end
    elseif isequal(D, 1)
        if is_adj
            y = dct3(x);
        else
            y = dct2(x);
        end
    elseif isempty(D)
        assert(n_reg >= 2, 'Input x must have at least two rows for empty D and odd degree.');
        y = dct1(x);
    else
        error('Invalid boundary set D: expected a subset of [0, 1].');
    end
else               % Even degree (n_reg = n in all cases)
    if isequal(D, [0, 1])
        if is_adj
            y = dst2(x);
        else
            y = dst3(x);
        end
    elseif isequal(D, 0)
        y = dst4(x);
    elseif isequal(D, 1)
        y = dct4(x);
    elseif isempty(D)
        if is_adj
            y = dct2(x);
        else
            y = dct3(x);
        end
    else
        error('Invalid boundary set D: expected a subset of [0, 1].');
    end
end
end

%% Local discrete sine and cosine transforms

function y = dst1(x)
% DST1 Discrete Sine Transform of type I:
% y(i,:) = sum_{j=1}^N x(j,:) * sin(i * j * pi / (N + 1))
[N, K] = size(x);
z = [zeros(1, K); x; zeros(1, K); -x(N:-1:1, :)];
F = fft(z, [], 1);
y = -0.5 * imag(F(2:N+1, :));
end

function y = dst2(x)
% DST2 Discrete Sine Transform of type II:
% y(i,:) = sum_{j=1}^N x(j,:) * sin(i * (2*j - 1) * pi / (2*N))
[N, K] = size(x);
z = zeros(4*N, K);
z(2:2:2*N, :)      =  x;
z(4*N:-2:2*N+2, :) = -x;
F = fft(z, [], 1);
y = -0.5 * imag(F(2:N+1, :));
end

function y = dst3(x)
% DST3 Discrete Sine Transform of type III:
% y(i,:) = sum_{j=1}^N x(j,:) * sin((2*i - 1) * j * pi / (2*N))
[N, K] = size(x);
z = [zeros(1, K); x; zeros(N, K); -x; zeros(N-1, K)];
F = fft(z, [], 1);
y = -0.5 * imag(F(2:2:2*N, :));
end

function y = dst4(x)
% DST4 Discrete Sine Transform of type IV:
% y(i,:) = sum_{j=1}^N x(j,:) * sin((2*i - 1) * (2*j - 1) * pi / (4*N))
[N, K] = size(x);
z = zeros(8*N, K);
z(2:2:2*N, :)      = x;
z(4*N:-2:2*N+2, :) = x;
F = fft(z, [], 1);
y = -0.5 * imag(F(2:2:2*N, :));
end

function y = dct1(x)
% DCT1 Discrete Cosine Transform of type I:
% y(i,:) = sum_{j=1}^N x(j,:) * cos((i - 1) * (j - 1) * pi / (N - 1))
[N, ~] = size(x);
z = [x; x(N-1:-1:2, :)];
F = real(fft(z, [], 1));
alt = (-1).^(0:N-1)';
y = 0.5 * (F(1:N, :) + x(1, :) + alt .* x(N, :));
end

function y = dct2(x)
% DCT2 Discrete Cosine Transform of type II:
% y(i,:) = sum_{j=1}^N x(j,:) * cos((i - 1) * (2*j - 1) * pi / (2*N))
[N, K] = size(x);
z = zeros(4*N, K);
z(2:2:2*N, :)      = x;
z(4*N:-2:2*N+2, :) = x;
F = fft(z, [], 1);
y = 0.5 * real(F(1:N, :));
end

function y = dct3(x)
% DCT3 Discrete Cosine Transform of type III:
% y(i,:) = sum_{j=1}^N x(j,:) * cos((2*i - 1) * (j - 1) * pi / (2*N))
[N, K] = size(x);
z = [x; zeros(N, K); -x; zeros(N, K)];
F = fft(z, [], 1);
y = 0.5 * real(F(2:2:2*N, :));
end

function y = dct4(x)
% DCT4 Discrete Cosine Transform of type IV:
% y(i,:) = sum_{j=1}^N x(j,:) * cos((2*i - 1) * (2*j - 1) * pi / (4*N))
[N, K] = size(x);
z = zeros(8*N, K);
z(2:2:2*N, :)      =  x;
z(4*N:-2:2*N+2, :) = -x;
F = fft(z, [], 1);
y = 0.5 * real(F(2:2:2*N, :));
end