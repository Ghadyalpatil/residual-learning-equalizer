function [b, s] = pam4_ber(idx_tx, idx_rx)
% BER (Gray: 00,01,11,10) and SER between two index vectors (0..3).
gray = [0 0; 0 1; 1 1; 1 0];
bt = gray(idx_tx(:) + 1, :);
br = gray(idx_rx(:) + 1, :);
b = mean(bt(:) ~= br(:));
s = mean(idx_tx(:) ~= idx_rx(:));
end
