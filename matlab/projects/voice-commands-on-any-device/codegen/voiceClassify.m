function [classIndex,probabilities] = voiceClassify(audio) %#codegen
%voiceClassify Recognize a voice command in one second of sound.
%   [classIndex,probabilities] = voiceClassify(audio) takes 16000 samples
%   (one second at 16 kHz, values between -1 and 1), computes the log-mel
%   spectrogram, and runs the network. classIndex is the position of the
%   most likely class in classNames, starting at 1.
persistent net
if isempty(net)
    net = coder.loadDeepLearningNetwork("voiceNet.mat");
end
spectrogram = logMelSpectrogram(audio);
probabilities = predict(net,spectrogram);
[~,classIndex] = max(probabilities);
end
