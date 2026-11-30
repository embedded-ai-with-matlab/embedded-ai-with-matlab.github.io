%[text] # Part 3: Generate C++ Code for Any Device
%[text] The trained network runs in MATLAB, but a small device cannot run MATLAB. This script turns the whole recognition into C++ source code with **MATLAB Coder**: the log-mel spectrogram and the network. The code uses no other library, so any computer with a C++ compiler can build it, for example a Raspberry Pi, a laptop, or an Android phone. Run **Part2\_TrainAndTest** first.
%[text] The function to convert is `codegen/voiceClassify.m`. It takes 16000 audio samples and returns the most likely class and the 12 class probabilities.
%%
clear, clc
projectFolder = fileparts(mfilename("fullpath"));
cd(projectFolder)
addpath(fullfile(projectFolder,"helpers"),fullfile(projectFolder,"codegen"),fullfile(projectFolder,"models"))
diary(fullfile("logs","Part3.log")), diary on
load(fullfile("data","features.mat"),"labels","split","classNames","relPath")
rawFolder = fullfile("data","raw");
%%
%[text] ## Run the Function in MATLAB
%[text] Read 300 test clips from the original sound files and let the function classify them. This is the accuracy of the **whole function**, including the spectrogram. The silence clips are cut from the background noise, so only the other 11 classes are used here.
rng(1)
testRows = find(split == "test" & labels ~= "silence");
n = 300;
testRows = testRows(round(linspace(1,numel(testRows),n)));
audio = zeros(16000,n,"single");
for k = 1:n
    x = audioread(fullfile(rawFolder,relPath(testRows(k)))); x(end+1:16000) = 0;
    audio(:,k) = x(1:16000);
end
classMATLAB = zeros(n,1); probMATLAB = zeros(numel(classNames),n,"single");
tic
for k = 1:n, [classMATLAB(k),p] = voiceClassify(audio(:,k)); probMATLAB(:,k) = p(:); end
msPerClipMATLAB = 1000*toc/n
accuracyFunction = 100*mean(classNames(classMATLAB)' == string(labels(testRows)))
%%
%[text] ## Generate a MEX Function and Check It
%[text] A MEX function is the generated C++ code packaged so that MATLAB can call it. If it gives the same answers as the MATLAB function, the conversion is correct. `TargetLibrary="none"` means that the code uses no deep learning library; the weights are written into the source files.
mexCfg = coder.config("mex");
mexCfg.DeepLearningConfig = coder.DeepLearningConfig(TargetLibrary="none");
mexCfg.LargeConstantGeneration = "KeepInSourceFiles";
tic
codegen -config mexCfg voiceClassify -args {zeros(16000,1,"single")} -o voiceClassify_mex -report
mexBuildSeconds = toc
classMEX = zeros(n,1); probMEX = zeros(numel(classNames),n,"single");
tic
for k = 1:n, [classMEX(k),p] = voiceClassify_mex(audio(:,k)); probMEX(:,k) = p(:); end
msPerClipMEX = 1000*toc/n
agreement = 100*mean(classMEX == classMATLAB)
maxDifference = max(abs(probMEX(:) - probMATLAB(:)))
%%
%[text] ## Generate C++ Code for the Device
%[text] Now generate C++ source files for a static library, without a `main` function. The code is generated for a 64-bit processor with the same integer sizes as the Raspberry Pi 5 (ARM, "LP64"), which is also what a 64-bit Linux PC, a Mac, and an Android phone use. OpenMP (multi-threading) is switched off to keep the code simple.
cfg = coder.config("lib");
cfg.TargetLang = "C++";
cfg.GenCodeOnly = true;
cfg.GenerateExampleMain = "DoNotGenerate";
cfg.DeepLearningConfig = coder.DeepLearningConfig(TargetLibrary="none");
cfg.LargeConstantGeneration = "KeepInSourceFiles";
cfg.EnableOpenMP = false;
cfg.HardwareImplementation.ProdHWDeviceType = "ARM Compatible->ARM 64-bit (LP64)";
cfg.HardwareImplementation.TargetHWDeviceType = "ARM Compatible->ARM 64-bit (LP64)";
tic
codegen -config cfg voiceClassify -args {zeros(16000,1,"single")} -d codegen/lib -report
libBuildSeconds = toc
g = [dir(fullfile("codegen","lib","*.cpp")); dir(fullfile("codegen","lib","*.h"))];
sourceFiles = numel(g), sourceMB = sum([g.bytes])/2^20
%%
%[text] ## Save the Results and Test Clips
%[text] Eleven test clips are saved as WAV files, together with the answers of the MATLAB function, so that the program on the device can be checked against MATLAB.
if ~isfolder("testClips"), mkdir("testClips"), end
pick = []; for c = classNames(1:end-1), pick(end+1) = find(string(labels(testRows)) == c,1); end %#ok<SAGROW>
expected = table(strings(0,1),strings(0,1),strings(0,1),VariableNames=["file" "trueWord" "matlabAnswer"]);
for j = pick
    file = string(labels(testRows(j))) + "_" + j + ".wav";
    audiowrite(fullfile("testClips",file),audio(:,j),16000,BitsPerSample=16)
    saved = single(audioread(fullfile("testClips",file)));   % the 16-bit file is what the device reads
    expected(end+1,:) = {file,string(labels(testRows(j))),string(classNames(voiceClassify(saved)))}; %#ok<SAGROW>
end
writetable(expected,fullfile("testClips","expected.csv"))
codegenResults = table(accuracyFunction,msPerClipMATLAB,msPerClipMEX,agreement,maxDifference,sourceFiles,sourceMB,mexBuildSeconds,libBuildSeconds)
writetable(codegenResults,fullfile("logs","codegenResults.csv"))
diary off
