function smoke_pam4(in_mat, out_mat)
% Read PAM4 symbols + noisy samples from Python, slice, compute BER, write back.
d = load(in_mat);
idx_rx = pam4_slice(d.y);
[b, s] = pam4_ber(d.idx_tx, idx_rx);
ber = b; ser = s; %#ok<NASGU>
save(out_mat, 'idx_rx', 'ber', 'ser', '-v7');
fprintf('MATLAB_OK ber=%.6g ser=%.6g\n', b, s);
end
