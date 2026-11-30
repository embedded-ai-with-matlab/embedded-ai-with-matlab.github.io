%[text] # Paddy Disease Classification
%[text] ## Part 2: Fine-Tune MobileNet-v2
%[text] This script fine-tunes **MobileNet-v2**, a network designed to run on phones, on the paddy photos. MobileNet-v2 was already trained on 1.2 million everyday photos (ImageNet); you adapt it to the 10 paddy classes. This is called **transfer learning**. Everything that the tutorial shows is saved to the folders `models`, `data`, `images`, and `logs`, so you do not have to run the training twice. Run **Part1\_PrepareData** first.
%%
%[text] ## Load the Prepared Data
projectFolder = fileparts(mfilename("fullpath"));
if ~isfolder(fullfile(projectFolder,"helpers"))   % the Live Editor can run a temporary copy of the script
    projectFolder = fileparts(matlab.desktop.editor.getActiveFilename);
end
cd(projectFolder)
addpath(fullfile(projectFolder,"helpers"))
for f = ["models" "images" "logs" "data" "appTestPhotos"], if ~isfolder(f), mkdir(f), end, end
s = settings; s.matlab.appearance.figure.GraphicsTheme.TemporaryValue = "light";   % light figures for the tutorial pages
diary(fullfile("logs","Part2.log")), diary on   % keep a copy of everything that is printed
load(fullfile("data","preparedData.mat"))
numClasses = numel(classNames);
displayNames = strrep(classNames,"_"," ");   % chart labels
rng(0)
runInfo = struct(Started=string(datetime("now")),MATLAB=version,Computer=computer,Cores=feature("numcores"));
%%
%[text] ## Augment the Training Photos
%[text] A photo of a leaf can be taken from any side, a little closer or farther, and with the plant off center. Random rotation, scaling, shifting, and flipping of the training photos teach the network to cope with this, and they make the training set effectively larger. The validation and test photos are not changed.
augmenter = imageDataAugmenter( ...
    RandRotation=[-20 20], ...
    RandScale=[0.9 1.1], ...
    RandXTranslation=[-10 10], ...
    RandYTranslation=[-10 10], ...
    RandXReflection=true, ...
    RandYReflection=true);
dsTrain = augmentedImageDatastore(imageSize,XTrain,labelsTrain,DataAugmentation=augmenter);
dsVal = augmentedImageDatastore(imageSize,XVal,labelsVal);
dsTest = augmentedImageDatastore(imageSize,XTest);
sample = preview(augmentedImageDatastore(imageSize,XTrain(:,:,:,1:6),labelsTrain(1:6),DataAugmentation=augmenter));
fig = figure(Visible="off",Position=[100 100 1300 450]);
tiledlayout(2,6,TileSpacing="none",Padding="compact")
for k = 1:6
    nexttile(k); imshow(XTrain(:,:,:,k))
    nexttile(k+6); imshow(sample.input{k})
end
saveFigure(fig,"augmentation")
%[text] Top row: the original photos; bottom row: one random augmentation of each.
%%
%[text] ## Load MobileNet-v2 and Adapt It
%[text] `imagePretrainedNetwork` loads MobileNet-v2 and replaces its last layer with a new one that has 10 outputs (one per class). It needs the support package **Deep Learning Toolbox Model for MobileNet-v2 Network**. The pretrained network expects 224 × 224 photos and ours are 224 × 168, so the input layer is replaced with one of the new size. It keeps the pixel normalization that MobileNet-v2 was trained with (subtract 128, divide by 128). All the other layers work with any image size.
net0 = imagePretrainedNetwork("mobilenetv2",NumClasses=numClasses);
inLayer = net0.Layers(1);
newInput = imageInputLayer([imageSize 3],Normalization=inLayer.Normalization, ...
    Mean=mean(inLayer.Mean,[1 2]),StandardDeviation=mean(inLayer.StandardDeviation,[1 2]),Name=inLayer.Name);
net0 = dlnetwork(replaceLayer(layerGraph(net0),inLayer.Name,newInput));
summary(net0)
s0 = networkSummary(net0);
fprintf("MobileNet-v2: %d layers, %.2f million learnables, %.1f MB of parameters\n",numel(net0.Layers),s0.NumLearnables/1e6,s0.MemoryKB/1024)
%%
%[text] ## Look at the Network
%[text] MobileNet-v2 has 153 layers, too many to draw one by one. `plotMobileNetBlocks` draws the pretrained part as one box and shows the new last layers separately. The bold outlines mark the two parts that were replaced: the input layer and the classifier. For a layer-by-layer view, use `analyzeNetwork(net0)`.
fig = plotMobileNetBlocks(net0,[imageSize 3],"MobileNet-v2 for 10 paddy classes");
saveFigure(fig,"architecture")
%%
%[text] ## Fine-Tune the Network
%[text] All layers are trained, with a small learning rate that adjusts the pretrained weights gently. The learning rate follows a cosine curve from 0.0003 down to nearly zero, which settles the network at the end. Training runs for 10 epochs. `OutputNetwork="best-validation"` returns the network from the check with the lowest validation loss. A checkpoint is saved after every epoch, so a crash cannot lose the work.
if ~isfolder(fullfile("models","checkpoints")), mkdir(fullfile("models","checkpoints")), end
plotsOption = "training-progress";
if batchStartupOptionUsed, plotsOption = "none"; end   % no window when MATLAB runs without the desktop
options = trainingOptions("adam", ...
    MaxEpochs=10, ...
    MiniBatchSize=32, ...
    InitialLearnRate=3e-4, ...
    LearnRateSchedule="cosine", ...
    ValidationData=dsVal, ...
    ValidationFrequency=100, ...
    Metrics="accuracy", ...
    Shuffle="every-epoch", ...
    OutputNetwork="best-validation", ...
    CheckpointPath=fullfile("models","checkpoints"), ...
    CheckpointFrequency=1, ...
    Plots=plotsOption, ...
    Verbose=true, ...
    VerboseFrequency=50);
tic
[net,trainInfo] = trainnet(dsTrain,net0,"crossentropy",options);
trainingSeconds = toc;
save(fullfile("models","mobilenetNet.mat"),"net")
save(fullfile("models","mobilenetTrainInfo.mat"),"trainInfo","trainingSeconds","options")
fprintf("Training took %.1f minutes\n",trainingSeconds/60)
%[text] The training curves, computed on every mini-batch, and the validation curves, computed on the validation photos:
th = trainInfo.TrainingHistory; vh = trainInfo.ValidationHistory;
fig = figure(Visible="off",Position=[100 100 1100 420]);
tiledlayout(1,2,TileSpacing="compact")
nexttile, plot(th.Iteration,th.Loss), hold on, plot(vh.Iteration,vh.Loss,"o-"), grid on
xlabel("Iteration"), ylabel("Loss"), legend("Training","Validation"), title("Loss")
nexttile, plot(th.Iteration,th.Accuracy), hold on, plot(vh.Iteration,vh.Accuracy,"o-"), grid on
xlabel("Iteration"), ylabel("Accuracy (%)"), legend("Training","Validation",Location="southeast"), title("Accuracy")
saveFigure(fig,"training-curves")
%%
%[text] ## Test the Network
%[text] The test photos were not used for training or for choosing the network. Predict the class of every test photo, and measure the accuracy and the **recall** of each class: the share of the photos of a class that the network finds.
tic
scoresTest = minibatchpredict(net,dsTest);
testSeconds = toc;
predicted = onehotdecode(scoresTest,classNames,2);
cm = confusionmat(labelsTest,predicted);
recall = diag(cm)./sum(cm,2); precision = diag(cm)./max(sum(cm,1)',1);
f1 = 2*precision.*recall./max(precision + recall,eps);
[~,order] = sort(scoresTest,2,"descend");
top3 = mean(any(order(:,1:3) == double(labelsTest),2));
accuracy = 100*mean(predicted == labelsTest);
s1 = networkSummary(net);
results = table("MobileNet-v2",accuracy,100*mean(f1),100*top3,s1.NumLearnables,s1.MemoryKB/1024,trainingSeconds/60, ...
    VariableNames=["Network" "TestAccuracy" "MacroF1" "Top3Accuracy" "Learnables" "MemoryMB" "TrainingMinutes"])
perClass = table(string(classNames(:)),100*recall,100*precision,100*f1,sum(cm,2),VariableNames=["Class" "Recall" "Precision" "F1" "TestPhotos"])
writetable(results,fullfile("data","results.csv")), writetable(perClass,fullfile("data","perClassResults.csv"))
save(fullfile("data","trainingResults.mat"),"results","perClass","cm","scoresTest","predicted","labelsTest","trainingSeconds","testSeconds","runInfo")
%[text] ## Look at the Errors
%[text] Recall for each class, and the confusion matrix. Row = true class, column = predicted class.
fig = figure(Visible="off",Position=[100 100 900 450]);
bar(categorical(displayNames,displayNames),100*recall), ylabel("Recall (%)"), title("Recall per class (MobileNet-v2)"), grid on
saveFigure(fig,"recall-per-class")
fig = figure(Visible="off",Position=[100 100 900 800]);
confusionchart(categorical(labelsTest,classNames,displayNames),categorical(predicted,classNames,displayNames),Normalization="row-normalized",RowSummary="row-normalized",Title="MobileNet-v2 on the test photos");
saveFigure(fig,"confusion-matrix")
wrong = find(predicted ~= labelsTest); rng(2); wrong = wrong(randperm(numel(wrong),min(12,numel(wrong))));
fig = figure(Visible="off",Position=[100 100 1300 650]);
tiledlayout(2,6,TileSpacing="compact",Padding="compact")
for k = wrong'
    nexttile; imshow(XTest(:,:,:,k))
    title("true: " + strrep(string(labelsTest(k)),"_"," ") + newline + "read: " + strrep(string(predicted(k)),"_"," "),FontSize=7)
end
saveFigure(fig,"misclassified")
%%
%[text] ## Look Where the Network Looks
%[text] **Grad-CAM** shows which parts of a photo made the network choose its class: red regions had the most influence. If the heat sits on the diseased leaf, the network looks at the right thing. If it sits on the background, the network may have found a shortcut.
try
    fig = figure(Visible="off",Position=[100 100 1300 650]);
    tiledlayout(2,6,TileSpacing="compact",Padding="compact")
    rng(1)
    for k = randperm(numel(labelsTest),6)
        img = XTest(:,:,:,k);
        [~,c] = max(scoresTest(k,:));
        map = gradCAM(net,single(img),c);
        nexttile; imshow(img); title("true: " + strrep(string(labelsTest(k)),"_"," "),FontSize=8)
        nexttile; imshow(img); hold on; imagesc(map,AlphaData=0.5); colormap jet
        title("read: " + strrep(classNames{c},"_"," "),FontSize=8)
    end
    saveFigure(fig,"gradcam")
catch err
    warning("Grad-CAM failed: %s",err.message)   % the network and the test results are already saved
end
%%
%[text] ## Measure the Speed in MATLAB
%[text] Time the network on single photos, as a phone app would use it.
predict(net,single(XTest(:,:,:,1)));   % the first call warms up
tic, for k = 1:50, predict(net,single(XTest(:,:,:,k))); end
msPerPhotoMATLAB = toc/50*1000
%%
%[text] ## Save Example Photos for the iPhone App
%[text] One test photo of each class is copied from the original data set (480 × 640 pixels, as a phone photo would be) to the folder `appTestPhotos`. The expected answer of MATLAB is saved with them, so that you can compare it with what the app shows.
dataFolder = fullfile("data","raw","paddy-disease-classification");
metaTest = labelsTable(split == 3,:);
exampleRows = table(strings(0,1),strings(0,1),strings(0,1),zeros(0,1),VariableNames=["File" "TrueClass" "MATLABReads" "MATLABConfidence"]);
for c = 1:numClasses
    k = find(labelsTest == classNames(c) & predicted == labelsTest,1);
    if isempty(k), k = find(labelsTest == classNames(c),1); end
    src = fullfile(dataFolder,"train_images",metaTest.label(k),metaTest.image_id(k));
    dst = fullfile("appTestPhotos",classNames(c) + "_" + metaTest.image_id(k));
    copyfile(src,dst)
    exampleRows(end+1,:) = {dst,classNames(c),string(predicted(k)),100*max(scoresTest(k,:))}; %#ok<SAGROW>
end
exampleRows
writetable(exampleRows,fullfile("appTestPhotos","expected.csv"))
runInfo.Finished = string(datetime("now"));
save(fullfile("data","trainingResults.mat"),"runInfo","msPerPhotoMATLAB","exampleRows","-append")
diary off
%[text] Next, open **Part3\_GenerateCode**.
