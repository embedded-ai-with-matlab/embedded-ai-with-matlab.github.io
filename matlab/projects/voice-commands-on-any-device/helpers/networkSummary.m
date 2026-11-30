function s = networkSummary(net)
%networkSummary Number of learnable parameters and their memory (float32).
%   s = networkSummary(net) returns a struct with the fields NumLearnables
%   and MemoryKB, counted from the learnable parameters of a dlnetwork.
n = sum(cellfun(@numel,net.Learnables.Value));
s = struct(NumLearnables=n,MemoryKB=4*n/1024);
end
