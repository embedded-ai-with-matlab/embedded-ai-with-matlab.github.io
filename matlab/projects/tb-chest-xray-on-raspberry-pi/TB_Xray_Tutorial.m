%[text] # Screen Chest X-rays for Tuberculosis on a Raspberry Pi 5
%[text] In this live script you train a small neural network to tell a normal chest X-ray from one that shows tuberculosis (TB), check it on X-rays it has never seen, and then run it on a Raspberry Pi 5 from a Simulink model. Run the sections one after another with **Run Section**, or use **Run** to go through the whole script. Sliders in Steps 5 and 6 re-run their section as you move them.
%[text] **This is a teaching example, not a medical device.** The network was trained on a public data set and has never been tested on patients. Do not use it to make decisions about anyone's health.
%[text] **What you need:** MATLAB R2025a or later with Deep Learning Toolbox, Statistics and Machine Learning Toolbox, Simulink, Simulink Coder, Embedded Coder, MATLAB Coder, and the Raspberry Pi Blockset. For Step 8 you also need a Raspberry Pi 5 on your network (see "Set up the Raspberry Pi" below). Steps 1 to 7 need no hardware.

%%
%[text] ## Step 1. Get the data
%[text] The data is the *Tuberculosis (TB) Chest X-ray Database* from Kaggle: 3,500 normal X-rays and 700 TB X-rays, each a 512 by 512 PNG. Download it from [kaggle.com/datasets/tawsifurrahman/tuberculosis-tb-chest-xray-dataset](https://www.kaggle.com/datasets/tawsifurrahman/tuberculosis-tb-chest-xray-dataset), unzip it, and place the folder `TB_Chest_Radiography_Database` inside `data/raw/` next to this script. Cite Rahman et al., *IEEE Access* 8, 2020 if you use it.
%[text] Before we trust any data set, we look at what is in it.
projectFolder = fileparts(which("TB_Xray_Tutorial"));
if isempty(projectFolder), projectFolder = pwd; end
cd(projectFolder)
addpath(fullfile(projectFolder,"helpers"))
for f = ["data" "models" "images"]
    if ~isfolder(f), mkdir(f); end
end
rawFolder = fullfile("data","raw","TB_Chest_Radiography_Database");
assert(isfolder(rawFolder), "Download the data set first (see the text above).")
ds = imageDatastore(rawFolder, IncludeSubfolders=true, LabelSource="foldernames", FileExtensions=".png");
ds.Labels = renamecats(ds.Labels, "Tuberculosis", "TB");
classNames = categories(ds.Labels);
table(classNames, countcats(ds.Labels), VariableNames=["Class","Images"])

%%
%[text] ## Step 2. Look at some X-rays
%[text] Pick a class and an image number. A TB X-ray often shows patchy, cloudy areas in the lungs, but the difference can be subtle, and this is exactly the job we want the network to learn.
sampleClass = "TB"; %[control:dropdown:c1d2]{"position":[15,20]}
sampleNumber = 1; %[control:slider:e3f4]{"position":[14,17]}
files = ds.Files(ds.Labels == sampleClass);
sample = imread(files{sampleNumber});
image(sample(:,:,1)), colormap gray, axis image off
title(sampleClass + ", image " + sampleNumber + " of " + numel(files))

%%
%[text] ## Step 3. Prepare the images
%[text] A Raspberry Pi has far less memory and speed than the computer you train on, so we make the images small. Each 512 by 512 image becomes 128 by 128 by averaging every 4 by 4 block of pixels, and the image is stored as one gray value per pixel (0 to 255). A few TB files are stored as color images with a tint, so we first convert those to gray using the standard luminance weights.
%[text] Then we split the images at random into three groups: 70% to train the network, 15% to check progress while training (validation), and 15% to test it at the end. The split keeps the same share of TB in each group.
N = numel(ds.Files);
X = zeros(128,128,1,N,"uint8");
for i = 1:N
    im = double(imread(ds.Files{i}));
    if size(im,3) == 3
        im = 0.299*im(:,:,1) + 0.587*im(:,:,2) + 0.114*im(:,:,3);
    end
    small = squeeze(mean(reshape(im,4,128,4,128),[1 3]));
    X(:,:,1,i) = uint8(round(small));
end
Y = ds.Labels;
fileNames = string(ds.Files);
rng(0)
split = strings(N,1);
for c = 1:numel(classNames)
    idx = find(Y == classNames{c});
    idx = idx(randperm(numel(idx)));
    nTrain = round(0.70*numel(idx));
    nVal   = round(0.15*numel(idx));
    split(idx(1:nTrain)) = "train";
    split(idx(nTrain+1:nTrain+nVal)) = "val";
    split(idx(nTrain+nVal+1:end)) = "test";
end
groupsummary(table(split,Y), ["split","Y"])

%%
%[text] ## Step 4. Define and train the network
%[text] The network is small on purpose. It has four blocks; each block has a convolution that looks for patterns, batch normalization that keeps the numbers well scaled, ReLU, and max pooling that halves the image size. The images shrink from 128 by 128 down to 8 by 8 while the number of feature maps grows from 16 to 128. Global average pooling then turns each of the 128 feature maps into one number, and a final layer turns those into two scores: Normal and TB.
%[text] The input layer also scales the pixels, so on the Raspberry Pi we can feed raw pixel values (0 to 255) without any extra step.
trainPixels = double(X(:,:,:,split == "train"));
pixelMean = mean(trainPixels,"all");
pixelStd  = std(trainPixels,0,"all");
block = @(n) [convolution2dLayer(3,n,Padding="same")
              batchNormalizationLayer
              reluLayer
              maxPooling2dLayer(2,Stride=2)];
layers = [imageInputLayer([128 128 1],Normalization="zscore",Mean=pixelMean,StandardDeviation=pixelStd)
          block(16)
          block(32)
          block(64)
          block(128)
          globalAveragePooling2dLayer
          dropoutLayer(0.3)
          fullyConnectedLayer(2)
          softmaxLayer];
net = dlnetwork(layers);
summary(net)
%[text] About 98 thousand numbers (parameters) are learned, which is under half a megabyte. Only about one X-ray in six shows TB, so a network that always answers "Normal" would already be right 83% of the time. To stop that, the loss gives each TB image five times the weight of a normal one.
Ytrain = Y(split=="train");  Xtrain = X(:,:,:,split=="train");
Yval   = Y(split=="val");     Xval   = X(:,:,:,split=="val");
counts = countcats(Ytrain)';
classWeights = sum(counts) ./ (2*counts);
lossFcn = @(Yp,T) crossentropy(Yp,T,classWeights,WeightsFormat="C");
options = trainingOptions("adam", ...
    InitialLearnRate=1e-3, LearnRateSchedule="cosine", ...
    MaxEpochs=20, MiniBatchSize=64, Shuffle="every-epoch", ...
    ValidationData={Xval,Yval}, ValidationFrequency=46, ...
    Metrics="accuracy", Plots="none", Verbose=false, ExecutionEnvironment="cpu");
%[text] Training takes about four minutes on a laptop CPU.
rng(0)
[net, info] = trainnet(Xtrain, Ytrain, net, lossFcn, options);
%%
%[text] The curves show the loss going down on both the training images and the validation images. If the validation curve went back up while the training curve kept falling, the network would be memorizing the training images instead of learning.
plot(info.TrainingHistory.Iteration, info.TrainingHistory.Loss), hold on
plot(info.ValidationHistory.Iteration, info.ValidationHistory.Loss, "o-"), hold off
legend("Training loss","Validation loss"), xlabel("Iteration"), ylabel("Loss"), grid on
title("Training progress")

%%
%[text] ## Step 5. Test the network
%[text] Now we use the 630 test X-rays, which the network never saw while learning. The network gives every X-ray a TB score between 0 and 1. An X-ray counts as TB when its score is at or above the **threshold**. Move the slider and watch the trade-off: a lower threshold catches more TB cases (higher recall) but raises more false alarms.
Xtest = X(:,:,:,split=="test");  Ytest = Y(split=="test");
scoresTest = minibatchpredict(net, Xtest);
tbScore = scoresTest(:,2);
threshold = 0.5; %[control:slider:a5b6]{"position":[13,17]}
isTB = tbScore >= threshold;
predicted = categorical(classNames(1 + isTB), classNames);
confusionchart(Ytest, predicted);
TP = nnz(isTB & Ytest=="TB");   FN = nnz(~isTB & Ytest=="TB");
FP = nnz(isTB & Ytest=="Normal");   TN = nnz(~isTB & Ytest=="Normal");
metrics = table((TP+TN)/numel(Ytest), TP/(TP+FN), TN/(TN+FP), TP/(TP+FP), ...
    VariableNames=["Accuracy","TB_recall","Normal_recall","TB_precision"])
%[text] **Recall** for TB is the share of TB X-rays the network caught. For screening it is the number to watch, because a missed case is the worst mistake. **Precision** is the share of "TB" answers that were really TB. At threshold 0.5 the test set gives the numbers above.
%[text] **Read these numbers with care.** The split was random, so X-rays from the same hospital and the same patient can sit on both sides of the split. Normal X-rays mostly come from one source (RSNA) and TB X-rays from others, so the network may partly recognize where an image came from. On a new hospital's X-rays the numbers would be lower. This is why a model like this needs a proper clinical study before any real use.

%%
%[text] ## Step 6. Browse the test X-rays
%[text] Move the slider to see single test X-rays with the network's answer.
testNumber = 1; %[control:slider:c7d8]{"position":[13,17]}
testImages = find(split=="test");
image(X(:,:,1,testImages(testNumber))), colormap gray, axis image off
title(sprintf("True: %s | Network: %s (TB score %.1f%%)", string(Ytest(testNumber)), string(predicted(testNumber)), 100*tbScore(testNumber)))

%%
%[text] ## Step 7. Put the network in a Simulink model and check it
%[text] The Raspberry Pi has no X-ray machine, so the demo model carries 40 of the test X-rays (20 normal, 20 TB) inside it and steps through them, one every half second. The model classifies each image with a Deep Learning Toolbox **Predict** block, lights the Pi's LED when it predicts TB, and shows the image number, the correct answer, the prediction and the TB score on displays on your computer.
%[text] First we save the network on its own and pick the 40 demo images.
save(fullfile("models","tbNet.mat"), "net","classNames","pixelMean","pixelStd")
save(fullfile("models","tbNetForSimulink.mat"), "net")
rng(1)
testIdx = find(split=="test");
normalIdx = testIdx(Y(testIdx)=="Normal");  tbIdx = testIdx(Y(testIdx)=="TB");
demoIdx = [normalIdx(randperm(numel(normalIdx),20)); tbIdx(randperm(numel(tbIdx),20))];
demoIdx = demoIdx(randperm(40));
imageBank = single(squeeze(X(:,:,1,demoIdx)));     % 128 x 128 x 40
trueLabel = uint8(Y(demoIdx)=="TB")';               % 1 = TB, 0 = Normal
save(fullfile("data","demoImages.mat"), "imageBank","trueLabel")
%[text] Now build the model. `buildTBModel` creates every block and wire for you; open the model afterwards and click through it. Enter the IP address and user name of your Raspberry Pi here so the model knows where to deploy.
piAddress = "raspberrypi.local";   % IP address or name of your Raspberry Pi
piUser = "pi";                     % user name on the Raspberry Pi
modelName = "TBClassifier";
buildTBModel(modelName, piAddress, piUser)
%[text] The Simulink model has: a counter that counts 0 to 39, a bank holding the 40 images, a selector that picks the image, the Predict block that runs the network, a comparison with the threshold, an LED block with a NOT block in front of it (the Pi 5's LED block drives the LED the opposite way round, so we invert the answer; we checked this by sampling the LED's state file on the Pi), and one display block that shows the image number, the correct answer, the prediction and the TB score together. The block parameter **Default parameter behavior** is set to **Inlined**, which builds the 40 images into the program. With the default (tunable), Simulink would send every pixel to the Pi one message at a time when you connect, which takes about twenty minutes.
%[text] Before touching the Pi, run the model on your computer in normal simulation and compare it with MATLAB. We log the TB score and the prediction for each of the 40 images.
set_param(modelName,"SimulationMode","normal","StopTime","19.5")
scoreBlock = modelName + "/TB score";
portHandles = get_param(scoreBlock,"PortHandles");
set_param(portHandles.Outport(1),"DataLogging","on","Name","tbScore")
set_param(modelName,"SignalLogging","on","SignalLoggingName","logsout")
simOut = sim(modelName);
simScore = squeeze(simOut.logsout.get("tbScore").Values.Data);
matlabScore = minibatchpredict(net, reshape(imageBank,128,128,1,[]));
sameAnswer = nnz((simScore >= 0.5) == (matlabScore(:,2) >= 0.5))
maxScoreDifference = max(abs(simScore - matlabScore(:,2)))
%[text] The simulation and MATLAB agree on every image, and the scores match to within rounding error. Now we switch the model back to run on the Pi.
set_param(portHandles.Outport(1),"DataLogging","off")
set_param(modelName,"SimulationMode","external","StopTime","inf","ReturnWorkspaceOutputs","off")
save_system(modelName)

%%
%[text] ## Step 8. Run it on the Raspberry Pi 5
%[text] **Set up the Raspberry Pi (once).** Install Raspberry Pi OS (64-bit) on the Pi, connect it to your network, and turn on SSH. In MATLAB, open **Add-Ons > Manage Add-Ons**, select **Raspberry Pi Blockset** and run its hardware setup. It installs a small support program on the Pi. After that, this should work:
clear r
r = raspi(piAddress, piUser)
%[text] Now start the model in **External mode** (the same as clicking **Monitor & Tune** in the Simulink toolbar). Simulink generates C++ code, copies it to the Pi, builds it there with the Pi's own compiler, starts it, and connects back to your computer. The first time it takes a minute or two, because the Pi compiles the code; later runs are quicker.
tic
set_param(modelName,"SimulationCommand","start")
elapsedStart = toc
%[text] The model keeps running on the Pi until we stop it in Step 9. The LED lights up for X-rays that the network calls TB. We read the display a few times to see what the Pi is doing.
rto = get_param(modelName+"/Result","RuntimeObject");
readings = zeros(0,4);
while size(readings,1) < 8
    values = double(rto.InputPort(1).Data(:))';      % [image, correct answer, predicted, TB score in percent]
    if isempty(readings) || values(1) ~= readings(end,1)
        readings(end+1,:) = values;
    end
    pause(0.1)
end
array2table(readings, VariableNames=["Image","Truth","Predicted","TB_score_percent"])
%[text] To check the Pi against MATLAB, we collect the answers for many images and compare them with the scores MATLAB gave for the same images. The Pi's answers match MATLAB's.
piScore = nan(40,1);  piPredicted = nan(40,1);  limit = tic;
while nnz(~isnan(piScore)) < 40 && toc(limit) < 120
    values = double(rto.InputPort(1).Data(:));
    img = values(1);
    piScore(img+1) = values(4);  piPredicted(img+1) = values(3);
    pause(0.05)
end
seen = ~isnan(piScore);
imagesChecked = nnz(seen)
sameAsMATLAB = nnz(piPredicted(seen) == double(matlabScore(seen,2) >= 0.5))
largestDifferencePercent = max(abs(piScore(seen) - 100*matlabScore(seen,2)))

%%
%[text] ## Step 9. How fast is it?
%[text] Simulink can time the generated code on the Pi. Turn on **code execution profiling**, run the model for a while, and stop it. Simulink then gives you the measured time of every step.
set_param(modelName,"SimulationCommand","stop")
while ~strcmp(get_param(modelName,"SimulationStatus"),"stopped"), pause(1), end
set_param(modelName,"CodeExecutionProfiling","on","CodeProfilingSaveOptions","AllData")
set_param(modelName,"SimulationCommand","start")
pause(60)
set_param(modelName,"SimulationCommand","stop")
while ~strcmp(get_param(modelName,"SimulationStatus"),"stopped"), pause(1), end
stepTimes = 1e3*executionProfile.Sections(2).ExecutionTimeInSeconds(2:end);
table(median(stepTimes), min(stepTimes), max(stepTimes), numel(stepTimes), ...
    VariableNames=["Median_ms","Fastest_ms","Slowest_ms","Steps"])
%[text] Each step classifies one X-ray, so the median is the time for one image on the Pi 5. The first step is left out because it includes one-time setup.
set_param(modelName,"CodeExecutionProfiling","off")
save_system(modelName)

%%
%[text] ## What you built and what to do next
%[text] You went from a folder of X-ray images to a network running on a Raspberry Pi: you prepared the images, trained a small convolutional network, tested it and saw the trade-off between catching TB and raising false alarms, put it in a Simulink model, checked the model against MATLAB, and ran it on the Pi from Simulink without writing any C++.
%[text] **Ideas to try:** change the threshold in the model and redeploy; add a fifth block to the network and see what happens to accuracy and speed; replace the stored images with images streamed from your computer; or split the data by hospital instead of at random to see how much lower the honest numbers are.

%[appendix]{"version":"1.0"}
%---
%[metadata:view]
%   data: {"layout":"inline"}
%---
%[control:dropdown:c1d2]
%   data: {"defaultValue":"\"TB\"","itemLabels":["Normal","TB"],"items":["\"Normal\"","\"TB\""],"label":"Class","run":"Section"}
%---
%[control:slider:e3f4]
%   data: {"defaultValue":1,"label":"Image number","max":700,"min":1,"run":"Section","runOn":"ValueChanging","step":1}
%---
%[control:slider:a5b6]
%   data: {"defaultValue":0.5,"label":"Threshold","max":1,"min":0,"run":"Section","runOn":"ValueChanging","step":0.01}
%---
%[control:slider:c7d8]
%   data: {"defaultValue":1,"label":"Test image","max":630,"min":1,"run":"Section","runOn":"ValueChanging","step":1}
%---
