%[text] # Part 2: Train and Test the Voice Command Network
%[text] This script trains a small convolutional network (CNN) on the log-mel spectrograms from Part 1 and tests it on clips that it has never seen. Everything the tutorial shows is saved to the folders `models`, `images`, and `logs`. Run **Part1\_PrepareData** first.
%%
clear, clc
rng(0)
addpath(genpath("helpers"))
diary(fullfile("logs","Part2.log")), diary on
s = settings; s.matlab.appearance.figure.GraphicsTheme.TemporaryValue = "light";
load(fullfile("data","features.mat"),"features","labels","split","classNames")
numClasses = numel(classNames);
XTrain = features(:,:,split == "train"); TTrain = labels(split == "train");
XVal = features(:,:,split == "val");     TVal = labels(split == "val");
XTest = features(:,:,split == "test");   TTest = labels(split == "test");
%%
%[text] ## Define the Network
%[text] The input is the 49 × 40 spectrogram, treated as a one-channel image. Three convolution blocks find patterns in time and frequency, global average pooling collapses the remaining picture to one number per filter, and a fully connected layer gives one score per class. The input layer subtracts the mean and divides by the standard deviation of the training spectrograms, and these two numbers are stored in the network.
mu = mean(XTrain,"all"); sigma = std(XTrain,0,"all");
layers = [
    imageInputLayer([49 40 1],Normalization="zscore",Mean=mu,StandardDeviation=sigma)
    convolution2dLayer(3,32,Padding="same")
    batchNormalizationLayer
    reluLayer
    maxPooling2dLayer(2,Stride=2)
    convolution2dLayer(3,64,Padding="same")
    batchNormalizationLayer
    reluLayer
    maxPooling2dLayer(2,Stride=2)
    convolution2dLayer(3,64,Padding="same")
    batchNormalizationLayer
    reluLayer
    globalAveragePooling2dLayer
    dropoutLayer(0.3)
    fullyConnectedLayer(numClasses)
    softmaxLayer];
net0 = dlnetwork(layers);
s0 = networkSummary(net0);
fprintf("%d learnable parameters, %.1f KB\n",s0.NumLearnables,s0.MemoryKB)
fig = plotImageNetworkArchitecture(net0,[49 40 1],"Voice-command CNN on the 49 × 40 log-mel spectrogram");
saveFigure(fig,"architecture")
%%
%[text] ## Train
%[text] People do not say a word at exactly the same moment or at the same volume. During training, every spectrogram is shifted by up to 4 time steps (80 ms) and its loudness is changed by adding a random constant to the log spectrogram. The validation and test spectrograms are not changed.
augment = @(data) augmentSpectrogram(data);
asImages = @(X) reshape(X,49,40,1,[]);
dsTrain = transform(combine(arrayDatastore(asImages(XTrain),IterationDimension=4,OutputType="cell"), ...
    arrayDatastore(TTrain,OutputType="cell")),augment);
dsVal = combine(arrayDatastore(asImages(XVal),IterationDimension=4,OutputType="cell"),arrayDatastore(TVal,OutputType="cell"));
options = trainingOptions("adam",MaxEpochs=20,MiniBatchSize=128,InitialLearnRate=2e-3, ...
    LearnRateSchedule="cosine",ValidationData=dsVal,ValidationFrequency=100,Metrics="accuracy", ...
    Shuffle="every-epoch",OutputNetwork="best-validation",Plots="none",Verbose=true,VerboseFrequency=100);
tic
[net,trainInfo] = trainnet(dsTrain,net0,"crossentropy",options);
trainingSeconds = toc;
fprintf("Training took %.1f minutes\n",trainingSeconds/60)
save(fullfile("models","voiceNet.mat"),"net")
save(fullfile("models","voiceTrainInfo.mat"),"trainInfo","trainingSeconds","options","mu","sigma")
fig = figure(Theme="light",Position=[100 100 900 380]);
tiledlayout(1,2,TileSpacing="compact")
nexttile, plot(trainInfo.TrainingHistory.Iteration,trainInfo.TrainingHistory.Loss), hold on
v = trainInfo.ValidationHistory; plot(v.Iteration,v.Loss,"o-"), xlabel("Iteration"), ylabel("Loss"), legend("Training","Validation"), grid on
nexttile, plot(trainInfo.TrainingHistory.Iteration,trainInfo.TrainingHistory.Accuracy), hold on
plot(v.Iteration,v.Accuracy,"o-"), xlabel("Iteration"), ylabel("Accuracy (%)"), legend("Training","Validation",Location="southeast"), grid on
saveFigure(fig,"training-curves")
%%
%[text] ## Test
%[text] The test clips come from speakers who are in neither the training nor the validation lists.
scores = predict(net,dlarray(asImages(XTest),"SSCB"));
scores = extractdata(scores)';
[~,idx] = max(scores,[],2);
predicted = categorical(classNames(idx),classNames)';
accuracy = 100*mean(predicted == TTest);
cm = confusionmat(TTest,predicted);
recall = diag(cm)./sum(cm,2); precision = diag(cm)./sum(cm,1)'; f1 = 2*precision.*recall./(precision+recall);
fprintf("Test accuracy %.1f%%, macro F1 %.1f\n",accuracy,100*mean(f1))
perClass = table(classNames',100*recall,100*precision,VariableNames=["Class" "Recall" "Precision"]);
disp(perClass)
fig = figure(Theme="light",Position=[100 100 700 620]);
confusionchart(TTest,predicted,Normalization="row-normalized",RowSummary="row-normalized",Title="Voice commands on the test clips");
saveFigure(fig,"confusion-matrix")
fig = figure(Theme="light",Position=[100 100 900 380]);
bar(categorical(classNames,classNames),100*recall), ylabel("Recall (%)"), ylim([0 100]), title("Recall per class"), grid on
saveFigure(fig,"recall-per-class")
%[text] ### Speed in MATLAB
tic, for k = 1:200, predict(net,dlarray(XTest(:,:,k),"SSCB")); end, msPerClip = 1000*toc/200;
fprintf("%.2f ms per clip in MATLAB (one clip at a time)\n",msPerClip)
results = table(accuracy,100*mean(f1),s0.NumLearnables,s0.MemoryKB,trainingSeconds/60,msPerClip, ...
    VariableNames=["TestAccuracy" "MacroF1" "Learnables" "MemoryKB" "TrainingMinutes" "MsPerClipMATLAB"]);
writetable(results,fullfile("logs","results.csv")), disp(results)
diary off

function data = augmentSpectrogram(data)
% Random time shift and loudness change of one training spectrogram.
x = data{1};
x = circshift(x,randi([-4 4]),1);
x = x + single(randn*0.7);
data = {x,data{2}};
end
