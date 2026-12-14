%[text] # Use a PyTorch Model in MATLAB and Run It on a Raspberry Pi 5
%[text] In this live script you take an image classifier that was built and trained in **PyTorch**, bring it into MATLAB, and use it on 500 photos without writing or running any Python. Then you generate C++ code from it and run it on a Raspberry Pi 5. Run the sections one after another with **Run Section**, or use **Run** to go through the whole script. The controls in Steps 4 and 6 re-run their section as you move them.
%[text] **What you need:** MATLAB R2025a or later with Deep Learning Toolbox, Image Processing Toolbox, MATLAB Coder, and Embedded Coder, plus three add-ons from the Add-On Explorer: **Deep Learning Toolbox Converter for PyTorch Models**, **MATLAB Coder Interface for Deep Learning**, and **Deep Learning Toolbox Model for ResNet-50 Network** (only for the list of class names). For Step 8 you also need a Raspberry Pi 5 on your network. Steps 1 to 7 need no hardware.

%%
%[text] ## Step 1. Get the photos
%[text] The photos come from the *Natural Images* data set on Kaggle: 6,899 pictures in eight folders (airplane, car, cat, dog, flower, fruit, motorbike, person). Download it from [kaggle.com/datasets/prasunroy/natural-images](https://www.kaggle.com/datasets/prasunroy/natural-images), unzip it, and place the folder `natural_images` inside `data/raw/` next to this script.
%[text] We do not need all 6,899 photos. We pick **500**, spread evenly over the eight folders. A fixed random seed makes sure you get the same 500 every time.
projectFolder = fileparts(which("PyTorch_MNASNet_Tutorial"));
if isempty(projectFolder), projectFolder = pwd; end
cd(projectFolder)
addpath(fullfile(projectFolder,"helpers"))
for f = ["data" "models" "images" "pi"]
    if ~isfolder(f), mkdir(f); end
end
rawFolder = fullfile("data","raw","natural_images");
assert(isfolder(rawFolder), "Download the data set first (see the text above).")
allPhotos = imageDatastore(rawFolder, IncludeSubfolders=true, LabelSource="foldernames");
categoryNames = categories(allPhotos.Labels);
table(categoryNames, countcats(allPhotos.Labels), VariableNames=["Category","Photos"])

%%
%[text] 500 does not divide by 8, so four randomly chosen categories give 63 photos and the other four give 62. The photos are copied into `data/selected`, in one folder per category, so the folder name stays the label.
total = 500;
rng(0)
perCategory = floor(total/numel(categoryNames)) * ones(numel(categoryNames),1);
extra = randperm(numel(categoryNames), total - sum(perCategory));
perCategory(extra) = perCategory(extra) + 1;
selectedFolder = fullfile("data","selected");
if isfolder(selectedFolder), rmdir(selectedFolder,"s"); end
for c = 1:numel(categoryNames)
    files = allPhotos.Files(allPhotos.Labels == categoryNames{c});
    files = files(randperm(numel(files), perCategory(c)));
    mkdir(fullfile(selectedFolder, categoryNames{c}))
    for k = 1:numel(files)
        copyfile(files{k}, fullfile(selectedFolder, categoryNames{c}));
    end
end
photos = imageDatastore(selectedFolder, IncludeSubfolders=true, LabelSource="foldernames");
table(categoryNames, countcats(photos.Labels), VariableNames=["Category","Selected"])
%[text] The photos are not all the same size: some are 100 by 100 pixels, some 256 by 256, and a few are much larger. The network wants exactly 224 by 224, so Step 4 has to deal with every size.
sizes = zeros(numel(photos.Files),2);
for k = 1:numel(photos.Files)
    info = imfinfo(photos.Files{k});
    sizes(k,:) = [info.Height info.Width];
end
[u,~,j] = unique(sizes,"rows");
sizeTable = sortrows(table(u(:,1), u(:,2), accumarray(j,1), VariableNames=["Height","Width","Photos"]),"Photos","descend");
head(sizeTable,5)

%%
%[text] ## Step 2. Download and import the PyTorch model
%[text] The model is **MNASNet 1.0**, a small image classifier that was trained in PyTorch on ImageNet, a collection of over a million photos in **1,000 classes** (cat breeds, tools, fruit, vehicles, and so on). MathWorks provides a ready-made copy of the PyTorch file, so we download it straight from MATLAB. The file is 18 MB.
modelFile = matlab.internal.examples.downloadSupportFile("nnet","data/PyTorchModels/mnasnet1_0.pt");
%[text] Now the import itself, one function call. PyTorch stores a batch of images as *[batch, channels, height, width]*. We do not know the batch size in advance, so we write `NaN`, and the model takes 3 color channels of 224 by 224 pixels. The import takes about a minute, so we save the result and load it next time.
cacheFile = fullfile("models","mnasnet_imported.mat");
if isfile(cacheFile)
    load(cacheFile,"net")
else
    net = importNetworkFromPyTorch(modelFile, PyTorchInputSizes=[NaN 3 224 224]);
    save(cacheFile,"net")
end
net
%[text] The result is a `dlnetwork`, MATLAB's own network object. From here on the PyTorch file plays no further role; you can use, test, and deploy `net` like any network you built in MATLAB.

%%
%[text] ## Step 3. Look inside the network
%[text] The top level shows only four items: an input layer and three blocks that hold the real layers. This is how the import keeps the structure of the PyTorch model.
net.Layers
%[text] To see every layer, use the interactive viewer `analyzeNetwork(net)`. It opens in its own window, so it is left out here. We can also count the layers ourselves. `expandLayers` opens the three blocks and returns a network with one flat list of layers. We need this flat form again in Step 7.
netFlat = expandLayers(net);
layerClasses = arrayfun(@(l) string(class(l)), netFlat.Layers);
layerClasses = erase(layerClasses,"nnet.cnn.layer.");
[names,~,j] = unique(layerClasses);
layerCounts = sortrows(table(names, accumarray(j,1), VariableNames=["Layer","Count"]),"Count","descend")
%[text] Every layer is a standard MATLAB layer: convolutions, batch normalization, ReLU, additions for the skip connections, pooling, and one fully connected layer. There are no custom layers, which is what makes code generation possible later. The network has about 4.4 million learnable numbers (parameters), around 18 MB.
numParameters = sum(cellfun(@numel, netFlat.Learnables.Value))
%[text] The expanded network must give the same answer as the original, which we check in Step 4 when we run the first image.

%%
%[text] ## Step 4. Prepare a photo for the network
%[text] A network only works well on photos prepared the way its training photos were. For this PyTorch model the recipe is the standard one for ImageNet models:
%[text] 1. Resize the photo so its **shorter side is 256 pixels**.
%[text] 2. Cut out the **central 224 by 224** square.
%[text] 3. Scale the pixel values to the range 0 to 1.
%[text] 4. For each color, subtract the ImageNet average (0.485, 0.456, 0.406 for red, green, blue) and divide by the ImageNet spread (0.229, 0.224, 0.225).
%[text] The function `helpers/preprocessImage.m` does this. Pick a category and a photo number to see what it does.
previewCategory = "cat"; %[control:dropdown:p1q2]{"position":[19,25]}
previewNumber = 1; %[control:slider:r3s4]{"position":[17,19]}
previewFiles = photos.Files(photos.Labels == previewCategory);
previewFile = previewFiles{min(previewNumber, numel(previewFiles))};
original = imread(previewFile);
x = preprocessImage(original);
tiledlayout(1,2,TileSpacing="compact")
nexttile, imshow(original), title(sprintf("Original, %d × %d", size(original,1), size(original,2)))
nexttile
shown = x .* reshape(single([0.229 0.224 0.225]),1,1,3) + reshape(single([0.485 0.456 0.406]),1,1,3);
imshow(shown), title("What the network sees, 224 × 224")
%[text] The right picture is the prepared photo turned back into normal colors, so that we can look at it. The network itself gets the normalized numbers.
%[text] ### A first test
%[text] Before we trust the import, we test it on a photo that ships with MATLAB and whose content we know: a picture of peppers. The network gives 1,000 raw scores, one per ImageNet class. A function called *softmax* turns them into probabilities that add up to 1.
%[text] The class names come from MATLAB's ResNet-50 package. ResNet-50 was trained on the same ImageNet classes in the same order, and the PyTorch file itself carries no names.
classNames = loadImageNetClasses();
x = preprocessImage(imread("peppers.png"));
scores = extractdata(predict(net, dlarray(x,"SSCB")));
probabilities = extractdata(softmax(dlarray(scores(:),"C")));
[p,idx] = maxk(probabilities,5);
table(classNames(idx), p, VariableNames=["Class","Probability"])
%[text] A bell pepper with over 99% confidence. The import works, and the preprocessing matches what the model expects. The expanded network from Step 3 must agree with the original:
scoresFlat = extractdata(predict(netFlat, dlarray(x,"SSCB")));
maxDifference = max(abs(scores(:) - scoresFlat(:)))

%%
%[text] ## Step 5. Classify the 500 photos
%[text] Now the main loop. For each photo we prepare it, run the network, and keep the five most likely classes with their probabilities. We also time the network call for every photo. The very first call is always slower because MATLAB sets things up, so we run one call before timing.
numPhotos = numel(photos.Files);
predict(net, dlarray(preprocessImage(readimage(photos,1)),"SSCB"));    % warm-up, not timed
top5Index = zeros(numPhotos,5);
top5Probability = zeros(numPhotos,5);
networkMs = zeros(numPhotos,1);        % the network call only
totalMs = zeros(numPhotos,1);          % reading, preparing and the network
for k = 1:numPhotos
    t0 = tic;
    x = preprocessImage(imread(photos.Files{k}));
    t1 = tic;
    scores = extractdata(predict(net, dlarray(x,"SSCB")));
    networkMs(k) = toc(t1)*1000;
    probabilities = extractdata(softmax(dlarray(scores(:),"C")));
    [top5Probability(k,:), top5Index(k,:)] = maxk(probabilities,5);
    totalMs(k) = toc(t0)*1000;
end
%[text] We collect everything in one table with a row per photo.
[~,photoNames] = fileparts(photos.Files);
top5Names = reshape(classNames(top5Index), numPhotos, 5);
results = table(string(photoNames), string(photos.Labels), top5Names(:,1), top5Probability(:,1), ...
    top5Names, top5Probability, networkMs, totalMs, string(photos.Files), ...
    VariableNames=["Photo","Category","Top1","Top1Probability","Top5","Top5Probability","NetworkMs","TotalMs","File"]);
results.Top5Text = join(results.Top5, ", ", 2);
head(results(:,["Photo","Category","Top1","Top1Probability","Top5Text","NetworkMs"]), 10)
%[text] Save the table as a spreadsheet if you want to open it elsewhere.
writetable(results(:,["Photo","Category","Top1","Top1Probability","Top5Text","NetworkMs"]), fullfile("data","results.csv"))
save(fullfile("data","results.mat"),"results")

%%
%[text] ## Step 6. Read the results
%[text] There is one thing to be careful about. The model knows 1,000 ImageNet classes, but our photos have only 8 labels, and the output numbers of the model do not correspond to our folders. There is no "accuracy" to compute without a mapping that we would have to invent. So we ask a simpler question: **for each category, what does the model say, and does it make sense?**
%[text] The table shows the three most frequent top-1 answers for every category, with how many photos gave that answer.
summaryTable = table(Size=[numel(categoryNames) 3], VariableTypes=["string","double","string"], ...
    VariableNames=["Category","MeanProbability","MostFrequentTop1"]);
for c = 1:numel(categoryNames)
    rows = results.Category == categoryNames{c};
    [answers,~,j] = unique(results.Top1(rows));
    counts = accumarray(j,1);
    [counts,order] = sort(counts,"descend");
    answers = answers(order);
    n = min(3,numel(answers));
    summaryTable(c,:) = {string(categoryNames{c}), mean(results.Top1Probability(rows)), join(answers(1:n) + " (" + counts(1:n) + ")", ", ")};
end
summaryTable
%[text] Airplanes, cars, cats, and motorbikes get sensible answers: *airliner*, *sports car*, *tabby*, *moped*. The model is more scattered for flowers and fruit, because ImageNet has no plain "flower" class and names single fruits instead. *Person* is the weakest: ImageNet has no "person" class either, so the model describes what the person wears (*Windsor tie*, *academic gown*), with a much lower probability. This is not a fault of the import. It is what happens when a model meets labels it was never trained on, and it is a good reminder to check what a pretrained model was trained for.
%[text] ### Browse the photos
%[text] Pick a category and a photo number. The bars show the model's five most likely classes.
browseCategory = "dog"; %[control:dropdown:t5u6]{"position":[18,24]}
browseNumber = 1; %[control:slider:v7w8]{"position":[16,18]}
rows = find(results.Category == browseCategory);
k = rows(min(browseNumber, numel(rows)));
tiledlayout(1,2,TileSpacing="compact")
nexttile, imshow(imread(results.File(k))), title(browseCategory + ": " + results.Photo(k), Interpreter="none")
nexttile
barh(flipud(results.Top5Probability(k,:)'), FaceColor=[0.2 0.45 0.75])
yticks(1:5), yticklabels(flipud(results.Top5(k,:)')), xlim([0 1]), xlabel("Probability")
%[text] ### How fast is it?
%[text] Time of the network call alone, one photo at a time, on this computer.
histogram(results.NetworkMs, 30)
xline(median(results.NetworkMs), "r--", sprintf("median %.1f ms", median(results.NetworkMs)))
xlabel("Time per photo (ms)"), ylabel("Photos")
table(mean(results.NetworkMs), median(results.NetworkMs), max(results.NetworkMs), mean(results.TotalMs), ...
    VariableNames=["Mean_ms","Median_ms","Slowest_ms","MeanWithPreparing_ms"])

%%
%[text] ## Step 7. Generate C++ code
%[text] A Raspberry Pi does not run MATLAB, so we turn the network into C++. We write a tiny MATLAB function, `mnasnetPredict`, that takes one prepared photo and returns the 1,000 scores. Open `mnasnetPredict.m` to read it. It is the *entry point* of the generated code.
type mnasnetPredict
%[text] It loads the expanded network, because code generation cannot handle the nested blocks of the imported network. (We found out the hard way: the first try stops with the message *"First expand the network using 'expandLayers'"*.) We save the flat network, then call `codegen`.
net = netFlat;
save(fullfile("models","mnasnet_expanded.mat"),"net")
%[text] We ask for plain C++ without any extra library (`TargetLibrary="none"`), so the code compiles with the standard compiler of any Raspberry Pi. The input is declared as a 224 by 224 by 3 `single` array.
x = preprocessImage(imread("peppers.png"));
cfg = coder.config("lib");
cfg.TargetLang = "C++";
cfg.GenCodeOnly = true;
cfg.GenerateReport = false;
cfg.DeepLearningConfig = coder.DeepLearningConfig(TargetLibrary="none");
codegen -config cfg mnasnetPredict -args {x} -d codegen/lib_cpp
%[text] The folder `codegen/lib_cpp` now holds the C++ code and the network weights. The whole interface is one function:
type(fullfile("codegen","lib_cpp","mnasnetPredict.h"))
generatedFiles = dir(fullfile("codegen","lib_cpp","*"));
generatedFiles = generatedFiles(~[generatedFiles.isdir]);
sizeOfCode = sum([generatedFiles.bytes])/1e6   % megabytes, including the weights

%%
%[text] ## Step 8. Run it on the Raspberry Pi
%[text] **Set up the Raspberry Pi.** Use a Raspberry Pi 5 with Raspberry Pi OS (64-bit), on the same network as your computer, with SSH turned on and a C++ compiler installed (`g++` is part of the standard image). Enter its address and user name.
piAddress = "raspberrypi.local";   % IP address or name of your Raspberry Pi
piUser = "pi";                     % user name on the Raspberry Pi
%[text] **Test images.** We send 20 of the prepared photos to the Pi and keep MATLAB's scores for the same photos, so that we can compare. The images go into one binary file.
rng(3)
testIndex = sort(randperm(numPhotos, 20));
scoresMatlab = zeros(1000, numel(testIndex), "single");
fid = fopen(fullfile("pi","images.bin"), "w");
for k = 1:numel(testIndex)
    x = preprocessImage(imread(photos.Files{testIndex(k)}));
    fwrite(fid, x, "single");
    scoresMatlab(:,k) = extractdata(predict(netFlat, dlarray(x,"SSCB")));
end
fclose(fid);
%[text] **Package the code.** The generated C++ files, the weights, one MATLAB header file (`tmwtypes.h`), and a small test program `pi/main.cpp` go into one archive. Open `pi/main.cpp`: it reads the images, calls `mnasnetPredict` for each one, times the call with a stopwatch, and writes the scores to a file.
stage = fullfile("pi","stage");
if isfolder(stage), rmdir(stage,"s"); end
mkdir(stage)
for pattern = ["*.cpp" "*.h" "*.bin"]
    copyfile(fullfile("codegen","lib_cpp",pattern), stage);
end
copyfile(fullfile(matlabroot,"extern","include","tmwtypes.h"), stage);
copyfile(fullfile("pi","main.cpp"), stage);
copyfile(fullfile("pi","images.bin"), stage);
tar(fullfile("pi","mnasnet_pi.tar"), "*", stage);
%[text] **Copy, build, and run.** Everything now happens on the Pi, started from MATLAB through the `raspi` object. The `g++` line builds the program on the Pi with the Pi's own compiler. The generated code finds its weight files through the variable `CODER_DATA_PATH`.
r = raspi(piAddress, piUser)
workDir = "MATLAB_ws/mnasnet_cpp";
system(r, "rm -rf " + workDir + " && mkdir -p " + workDir);
putFile(r, fullfile("pi","mnasnet_pi.tar"), workDir);
system(r, "cd " + workDir + " && tar xf mnasnet_pi.tar");
tic
buildOutput = system(r, "cd " + workDir + " && g++ -O3 -fopenmp -I. *.cpp -o mnasnet 2>&1");
fprintf("Built on the Pi in %.0f seconds.\n", toc)
runOutput = system(r, "cd " + workDir + " && CODER_DATA_PATH=$PWD/ ./mnasnet images.bin " + numel(testIndex) + " scores.bin")
%[text] **Compare with MATLAB.** Bring the scores back and check that the Pi gives the same answers.
getFile(r, workDir + "/scores.bin", fullfile("pi","scores.bin"));
fid = fopen(fullfile("pi","scores.bin")); scoresPi = fread(fid, [1000 numel(testIndex)], "single"); fclose(fid);
[~,classPi] = max(scoresPi);  [~,classMatlab] = max(scoresMatlab);
agreement = table(sum(classPi == classMatlab), numel(testIndex), max(abs(scoresPi - scoresMatlab),[],"all"), ...
    VariableNames=["SameTop1","Photos","LargestScoreDifference"])
%[text] Last, read the speed and the memory from the program's output. The time is for the network call only, per photo, on the Pi 5.
times = double(extractBetween(string(runOutput), "image " + digitsPattern + ": ", " ms"));
peakMemoryMB = double(extractBetween(string(runOutput), "(VmHWM): ", " kB")) / 1024;
table(median(times), min(times), max(times), peakMemoryMB, ...
    VariableNames=["Median_ms","Fastest_ms","Slowest_ms","PeakMemory_MB"])

%%
%[text] ## What you did and what to do next
%[text] You imported a network that was made in PyTorch, checked it on a known photo, ran it on 500 photos, read its answers critically, and turned it into C++ that runs on a Raspberry Pi 5 with the same answers as in MATLAB. No Python was needed at any step.
%[text] **Ideas to try:** import another PyTorch model from the same MathWorks collection, such as MobileNetV2, and compare speed; use a model you trained yourself, saved with `torch.export`; connect a camera to the Pi and classify live images; install the ARM Compute Library on the Pi and generate code for it to make the Pi run faster.

%[appendix]{"version":"1.0"}
%---
%[metadata:view]
%   data: {"layout":"inline"}
%---
%[control:dropdown:p1q2]
%   data: {"defaultValue":"\"cat\"","itemLabels":["airplane","car","cat","dog","flower","fruit","motorbike","person"],"items":["\"airplane\"","\"car\"","\"cat\"","\"dog\"","\"flower\"","\"fruit\"","\"motorbike\"","\"person\""],"label":"Category","run":"Section"}
%---
%[control:slider:r3s4]
%   data: {"defaultValue":1,"label":"Photo number","max":62,"min":1,"run":"Section","runOn":"ValueChanging","step":1}
%---
%[control:dropdown:t5u6]
%   data: {"defaultValue":"\"dog\"","itemLabels":["airplane","car","cat","dog","flower","fruit","motorbike","person"],"items":["\"airplane\"","\"car\"","\"cat\"","\"dog\"","\"flower\"","\"fruit\"","\"motorbike\"","\"person\""],"label":"Category","run":"Section"}
%---
%[control:slider:v7w8]
%   data: {"defaultValue":1,"label":"Photo number","max":62,"min":1,"run":"Section","runOn":"ValueChanging","step":1}
%---
