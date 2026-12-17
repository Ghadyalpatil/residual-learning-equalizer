function idx = pam4_slice(y)
% Hard decision to nearest PAM4 level index (0..3). Levels -3,-1,1,3.
idx = min(max(floor((y + 4) / 2), 0), 3);
end
