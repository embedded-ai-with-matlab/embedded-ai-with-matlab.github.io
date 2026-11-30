function S = logMelSpectrogram(x) %#codegen
%logMelSpectrogram Log-mel spectrogram of a one-second, 16 kHz sound.
%   S = logMelSpectrogram(x) cuts the 16000 samples of x into 49
%   overlapping frames of 25 ms with a hop of 20 ms, takes the magnitude
%   spectrum of each frame, adds up the energy in 40 mel-spaced bands, and
%   returns the logarithm as a 49-by-40 single matrix. Only base MATLAB
%   functions are used, so the same function runs in MATLAB and in the
%   generated C++ code.
frameLength = 400;
hop = 320;
fftLength = 512;
numBands = 40;
sampleRate = 16000;

persistent window bank
if isempty(window)
    n = (0:frameLength-1)';
    window = single(0.5 - 0.5*cos(2*pi*n/frameLength));
    bank = melFilterBank(numBands,fftLength,sampleRate);
end

x = single(x(:));
numFrames = floor((numel(x) - frameLength)/hop) + 1;
S = zeros(numFrames,numBands,"single");
for k = 1:numFrames
    frame = x((k-1)*hop + (1:frameLength)).*window;
    spectrum = fft(frame,fftLength);
    power = abs(spectrum(1:fftLength/2+1)).^2;
    S(k,:) = (bank*power)';
end
S = log(S + single(1e-6));
end

function bank = melFilterBank(numBands,fftLength,sampleRate)
% Triangular filters, equally spaced on the mel scale from 0 Hz to half the sample rate.
edges = fromMel(linspace(0,toMel(sampleRate/2),numBands + 2));
freqs = (0:fftLength/2)*sampleRate/fftLength;
bank = zeros(numBands,fftLength/2 + 1,"single");
for b = 1:numBands
    lo = edges(b); mid = edges(b+1); hi = edges(b+2);
    up = (freqs - lo)/(mid - lo);
    down = (hi - freqs)/(hi - mid);
    bank(b,:) = single(max(0,min(up,down)));
end
end

function m = toMel(f)
m = 2595*log10(1 + f/700);
end

function f = fromMel(m)
f = 700*(10.^(m/2595) - 1);
end
