%[text] # Paddy Disease Classification
%[text] ## Part 1: Prepare the Rice Leaf Photos
%[text] In this tutorial you build an image classifier that looks at a photo of a rice (paddy) plant and tells which disease it has, or whether it is healthy. You do everything in MATLAB: you fine-tune a pretrained network that is small enough for a phone, generate C++ code for it, and run it in an iPhone app.
%[text] The workflow:
%[text] - **Part 1 — Prepare data** (this script)
%[text] - **Part 2 — Fine-tune MobileNet-v2**
%[text] - **Part 3 — Generate C++ code**
%[text] - **Part 4 — Build the iPhone app** \
%[text] The photos come from the **Paddy Doctor** data set: 10,407 labeled photos of rice plants taken in the field, in 10 classes (9 diseases and healthy plants).
%%
%[text] ## Set Up the Project
projectFolder = fileparts(mfilename("fullpath"));
if ~isfolder(fullfile(projectFolder,"helpers"))   % the Live Editor can run a temporary copy of the script
    projectFolder = fileparts(matlab.desktop.editor.getActiveFilename);   % then use the folder of the open script
end
cd(projectFolder)
addpath(fullfile(projectFolder,"helpers"))
for f = ["models" "images" "logs" "data"], if ~isfolder(f), mkdir(f), end, end
s = settings; s.matlab.appearance.figure.GraphicsTheme.TemporaryValue = "light";   % light figures for the tutorial pages
diary(fullfile("logs","Part1.log")), diary on   % keep a copy of everything that is printed
rng(0)
%%
%[text] ## Get the Data Set
%[text] The photos are not part of this repository, and the data set needs a free account to download. Download the Paddy Doctor training data from Kaggle ([paddy-disease-classification](https://www.kaggle.com/competitions/paddy-disease-classification)), and unzip it so that the folder `data/raw/paddy-disease-classification` contains `train.csv` and the folder `train_images`. Check the terms of use of the data set before you use it for anything other than learning.
dataFolder = fullfile(projectFolder,"data","raw","paddy-disease-classification");
assert(isfile(fullfile(dataFolder,"train.csv")), ...
    "Put the Paddy Doctor data in %s (it must contain train.csv and train_images).",dataFolder)
%%
%[text] ## Read the Labels
%[text] `train.csv` lists one photo per row: its name, its disease, the rice variety, and the age of the plant in days.
labelsTable = readtable(fullfile(dataFolder,"train.csv"),TextType="string");
head(labelsTable,5)
classNames = sort(unique(labelsTable.label));
displayNames = strrep(classNames,"_"," ");   % chart labels: MATLAB would read the underscores as subscripts
labels = categorical(labelsTable.label,classNames);
numPhotos = height(labelsTable)
countsPerClass = countcats(labels)'
fig = figure(Visible="off"); bar(categorical(displayNames,displayNames),countsPerClass)
ylabel("Photos"), title("Photos per class"), saveFigure(fig,"photos-per-class")
%[text] The classes are not balanced: *normal* plants are the biggest group, and there are only a few hundred photos of some diseases.
%%
%[text] ## Look at the Photos
%[text] Plot one photo of each class.
fig = figure(Visible="off",Position=[100 100 1300 650]);
tiledlayout(2,5,TileSpacing="compact",Padding="compact")
for c = 1:numel(classNames)
    nexttile
    k = find(labels == classNames(c),1);
    imshow(imread(fullfile(dataFolder,"train_images",labelsTable.label(k),labelsTable.image_id(k))))
    title(strrep(classNames(c),"_"," "))
end
saveFigure(fig,"photo-per-class")
photoInfo = imfinfo(fullfile(dataFolder,"train_images",labelsTable.label(1),labelsTable.image_id(1)));
fprintf("A photo has %d rows (height) and %d columns (width)\n",photoInfo.Height,photoInfo.Width)
%[text] The photos are 480 × 640 pixels and in portrait orientation. Some diseases are easy to see; for others, the signs are small spots that are only a few pixels wide.
%%
%[text] ## Resize the Photos
%[text] The pretrained network of Part 2 takes an input of about 224 × 224 pixels. To keep the proportions of the portrait photos, resize every photo to **224 × 168 pixels** (height × width). The images are kept as `uint8` numbers (0 to 255), which uses a quarter of the memory of `single`.
imageSize = [224 168];
X = zeros([imageSize 3 numPhotos],"uint8");
for k = 1:numPhotos
    file = fullfile(dataFolder,"train_images",labelsTable.label(k),labelsTable.image_id(k));
    X(:,:,:,k) = imresize(imread(file),imageSize);
    if mod(k,2000) == 0, fprintf("read %d of %d photos\n",k,numPhotos), end
end
size(X)
%%
%[text] ## Split the Data
%[text] Split the photos at random into three sets: **70% training**, **15% validation**, and **15% test**. The split is *stratified*, which means that each set has the same share of every class. The network learns from the training set, the validation set steers the training, and the test set is used once at the end.
split = zeros(numPhotos,1);   % 1 = training, 2 = validation, 3 = test
for c = 1:numel(classNames)
    idx = find(labels == classNames(c));
    idx = idx(randperm(numel(idx)));
    nTrain = round(0.70*numel(idx));
    nVal = round(0.15*numel(idx));
    split(idx(1:nTrain)) = 1;
    split(idx(nTrain+1:nTrain+nVal)) = 2;
    split(idx(nTrain+nVal+1:end)) = 3;
end
splitCounts = table(["Training";"Validation";"Test"],[sum(split==1);sum(split==2);sum(split==3)],VariableNames=["Set" "Photos"])
XTrain = X(:,:,:,split==1); labelsTrain = labels(split==1);
XVal = X(:,:,:,split==2); labelsVal = labels(split==2);
XTest = X(:,:,:,split==3); labelsTest = labels(split==3);
%[text] **A caution about this split.** The photos come from a few rice varieties and plant ages, and photos of the same variety and age look alike. A random split puts similar photos in the training and test sets, so the test accuracy is higher than the accuracy you can expect on fields that the network has never seen. This tutorial uses the random split, which is how most published results are measured, so keep this in mind when you compare numbers.
%%
%[text] ## Save the Prepared Data
%[text] `labelsTable` (with the file names, varieties, and ages) and `split` are saved too, so that later scripts can find the original photo of any test photo.
save(fullfile(projectFolder,"data","preparedData.mat"), ...
    "XTrain","labelsTrain","XVal","labelsVal","XTest","labelsTest","classNames","imageSize","labelsTable","split","-v7.3")
writetable(splitCounts,fullfile(projectFolder,"data","splitCounts.csv"))
diary off
