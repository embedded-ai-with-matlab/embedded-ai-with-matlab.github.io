function [classIndex,probabilities] = paddyClassify(photo) %#codegen
%paddyClassify Read the disease of a rice plant from one photo.
%   photo is a 640x480x3 uint8 image (height x width x RGB), as the camera of
%   a phone in portrait orientation delivers it. The function resizes the photo
%   to the 224x168 pixels of the network, runs MobileNet-v2, and returns the
%   index of the most likely class (1 to 10) and the 10 class probabilities.
persistent net
if isempty(net)
    net = coder.loadDeepLearningNetwork("mobilenetNet.mat");
end
x = single(imresize(photo,[224 168]));
probabilities = predict(net,x);
[~,classIndex] = max(probabilities);
end
