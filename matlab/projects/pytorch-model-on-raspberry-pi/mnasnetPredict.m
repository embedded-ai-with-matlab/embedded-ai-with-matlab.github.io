function scores = mnasnetPredict(in) %#codegen
%MNASNETPREDICT Entry-point function for code generation.
% Input: one preprocessed image, 224x224x3 single. Output: 1000 class scores.
    persistent net
    if isempty(net)
        net = coder.loadDeepLearningNetwork("models/mnasnet_expanded.mat");
    end
    scores = extractdata(predict(net, dlarray(in,"SSCB")));
end
