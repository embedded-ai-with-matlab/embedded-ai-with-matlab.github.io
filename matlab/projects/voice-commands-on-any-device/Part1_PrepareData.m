%[text] # Part 1: Prepare the Voice Command Data
%[text] This script reads the Speech Commands data set, turns every one-second clip into a log-mel spectrogram, and saves the result so that training starts fast. Download and unzip `speech_commands_v0.01.tar.gz` into `data/raw` first.
%%
clear, clc
rng(0)
addpath(genpath("helpers"))
for f = ["logs" "models" "images"], if ~isfolder(f), mkdir(f), end, end   % folders for the results of all parts
diary(fullfile("logs","Part1.log")), diary on
s = settings; s.matlab.appearance.figure.GraphicsTheme.TemporaryValue = "light";
%%
%[text] ## Choose the Classes
%[text] The ten command words are kept. All other words become one class **unknown**, and short pieces of background noise become the class **silence**. A voice-command device needs both, because most of what it hears is neither a command nor quiet.
commands = ["yes" "no" "up" "down" "left" "right" "on" "off" "stop" "go"];
classNames = [commands "unknown" "silence"];
rawFolder = fullfile("data","raw");
%[text] The data set comes with official lists of validation and test clips. All other clips are used for training. A speaker never appears in more than one list.
readList = @(f) string(splitlines(strtrim(fileread(fullfile(rawFolder,f)))));
valList = readList("validation_list.txt");
testList = readList("testing_list.txt");
files = dir(fullfile(rawFolder,"*","*.wav"));
word = string({files.folder})';
word = extractAfter(word,rawFolder + filesep);
relPath = word + "/" + string({files.name})';
keep = word ~= "_background_noise_";
word = word(keep); relPath = relPath(keep);
split = repmat("train",numel(word),1);
split(ismember(relPath,valList)) = "val";
split(ismember(relPath,testList)) = "test";
isCommand = ismember(word,commands);
label = repmat("unknown",numel(word),1);
label(isCommand) = word(isCommand);
%[text] There are many more unknown clips than clips of any single command. Keeping all of them would teach the network to answer "unknown" too often, so only about twice as many as one command are kept.
sets = ["train" "val" "test"];
perCommand = struct;
for sp = sets
    perCommand.(sp) = round(mean(arrayfun(@(c) sum(label == c & split == sp),commands)));
end
selected = isCommand;
for sp = sets
    idx = find(~isCommand & split == sp);
    idx = idx(randperm(numel(idx),min(numel(idx),2*perCommand.(sp))));
    selected(idx) = true;
end
relPath = relPath(selected); split = split(selected); label = label(selected);
fprintf("Kept %d clips: %d train, %d validation, %d test\n",numel(label),sum(split=="train"),sum(split=="val"),sum(split=="test"))
%%
%[text] ## Compute the Spectrograms
%[text] Each clip is padded with zeros to exactly one second (16000 samples). `logMelSpectrogram` turns it into a 49 × 40 picture: 49 time steps of 20 ms and 40 mel bands.
numClips = numel(label);
features = zeros(49,40,numClips,"single");
tic
for k = 1:numClips
    [x,fs] = audioread(fullfile(rawFolder,relPath(k)));
    assert(fs == 16000)
    x(end+1:16000) = 0; x = x(1:16000);
    features(:,:,k) = logMelSpectrogram(x);
end
fprintf("Spectrograms: %.1f s\n",toc)
%%
%[text] ## Add the Silence Class
%[text] The background-noise recordings are about a minute long. Each one is cut into one-second pieces at random positions and scaled by a random volume. The first 60% of each recording is used for training, the next 20% for validation, and the last 20% for the test.
noiseFiles = dir(fullfile(rawFolder,"_background_noise_","*.wav"));
noise = cell(1,numel(noiseFiles));
for k = 1:numel(noiseFiles)
    noise{k} = audioread(fullfile(noiseFiles(k).folder,noiseFiles(k).name));
end
range = struct(train=[0 0.6],val=[0.6 0.8],test=[0.8 1]);
silenceFeatures = zeros(49,40,0,"single");
silenceSplit = strings(0,1);
for sp = sets
    for k = 1:perCommand.(sp)
        y = noise{randi(numel(noise))};
        lo = round(range.(sp)(1)*numel(y)) + 1; hi = round(range.(sp)(2)*numel(y)) - 16000;
        start = randi([lo hi]);
        silenceFeatures(:,:,end+1) = logMelSpectrogram(y(start:start+15999)*rand); %#ok<SAGROW>
        silenceSplit(end+1,1) = sp; %#ok<SAGROW>
    end
end
features = cat(3,features,silenceFeatures);
label = [label; repmat("silence",numel(silenceSplit),1)];
split = [split; silenceSplit];
relPath = [relPath; repmat("(background noise)",numel(silenceSplit),1)];
labels = categorical(label,classNames);
%%
%[text] ## Count the Clips
counts = table(classNames',arrayfun(@(c) sum(labels == c & split == "train"),classNames)',arrayfun(@(c) sum(labels == c & split == "val"),classNames)', ...
    arrayfun(@(c) sum(labels == c & split == "test"),classNames)',VariableNames=["Class" "Train" "Validation" "Test"]);
disp(counts)
fig = figure(Theme="light",Position=[100 100 900 420]);
bar(categorical(classNames,classNames),[counts.Train counts.Validation counts.Test],"stacked")
ylabel("Clips"), legend("Train","Validation","Test"), title("Clips per class"), grid on
saveFigure(fig,"clips-per-class")
%%
%[text] ## Look at One Spectrogram per Class
fig = figure(Theme="light",Position=[100 100 1200 520]);
tiledlayout(2,6,TileSpacing="compact")
for c = 1:numel(classNames)
    idx = find(labels == classNames(c) & split == "train",1);
    nexttile, imagesc(features(:,:,idx)'), axis xy, title(classNames(c))
end
colormap(parula), saveFigure(fig,"spectrograms")
%%
%[text] ## Save
save(fullfile("data","features.mat"),"features","labels","split","classNames","relPath","-v7.3")
diary off
