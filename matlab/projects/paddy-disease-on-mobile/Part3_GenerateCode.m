%[text] # Paddy Disease Classification
%[text] ## Part 3: Generate C++ Code for the iPhone
%[text] The fine-tuned MobileNet-v2 runs in MATLAB. An iPhone app cannot run MATLAB, so this script turns the network into C++ source code with **MATLAB Coder**. The generated code needs no other library, so Xcode can compile it for the iPhone like any other C++ code. Run **Part2\_TrainMobileNet** first.
%[text] The function to convert is `codegen/paddyClassify.m`. It takes a photo as the phone delivers it (640 × 480 pixels), resizes it to 224 × 168 pixels, runs the network, and returns the most likely class and the 10 class probabilities.
%%
%[text] ## Set Up
projectFolder = fileparts(mfilename("fullpath"));
if ~isfolder(fullfile(projectFolder,"helpers"))   % the Live Editor can run a temporary copy of the script
    projectFolder = fileparts(matlab.desktop.editor.getActiveFilename);
end
cd(projectFolder)
addpath(fullfile(projectFolder,"helpers"),fullfile(projectFolder,"codegen"),fullfile(projectFolder,"models"))
for f = ["logs" "data" "images"], if ~isfolder(f), mkdir(f), end, end
s = settings; s.matlab.appearance.figure.GraphicsTheme.TemporaryValue = "light";   % light figures for the tutorial pages
diary(fullfile("logs","Part3.log")), diary on
load(fullfile("data","preparedData.mat"),"labelsTable","split","classNames")
dataFolder = fullfile("data","raw","paddy-disease-classification");
%%
%[text] ## Run the Function in MATLAB
%[text] Read 300 test photos from the original files (full size, as a phone would deliver them), spread over the test set, and let the function classify them. This is the accuracy of the **whole function**, including the resizing.
testRows = find(split == 3); n = 300;
testRows = testRows(round(linspace(1,numel(testRows),n)));
photos = zeros(640,480,3,n,"uint8");
for k = 1:n
    photos(:,:,:,k) = imread(fullfile(dataFolder,"train_images",labelsTable.label(testRows(k)),labelsTable.image_id(testRows(k))));
end
trueClass = labelsTable.label(testRows);
classMATLAB = zeros(n,1); probMATLAB = zeros(10,n,"single");
tic
for k = 1:n, [classMATLAB(k),p] = paddyClassify(photos(:,:,:,k)); probMATLAB(:,k) = p(:); end
secondsMATLAB = toc;
accuracyFunction = 100*mean(classNames(classMATLAB) == trueClass)
msPerPhotoMATLAB = 1000*secondsMATLAB/n
%%
%[text] ## Generate a MEX Function and Check It
%[text] A MEX function is the generated C++ code packaged so that MATLAB can call it. If it gives the same answers as the MATLAB function, the conversion is correct. `TargetLibrary="none"` means that the code uses no deep learning library. The weights of the network are written into the source files.
mexCfg = coder.config("mex");
mexCfg.DeepLearningConfig = coder.DeepLearningConfig(TargetLibrary="none");
mexCfg.LargeConstantGeneration = "KeepInSourceFiles";
tic
codegen -config mexCfg paddyClassify -args {zeros(640,480,3,"uint8")} -o paddyClassify_mex -report
mexBuildSeconds = toc
classMEX = zeros(n,1); probMEX = zeros(10,n,"single");
tic
for k = 1:n, [classMEX(k),p] = paddyClassify_mex(photos(:,:,:,k)); probMEX(:,k) = p(:); end
msPerPhotoMEX = 1000*toc/n
agreement = 100*mean(classMEX == classMATLAB)
maxDifference = max(abs(probMEX(:) - probMATLAB(:)))
%%
%[text] ## Generate C++ Code for the iPhone
%[text] Now generate the code that goes into the app: C++ source files for a static library, without a `main` function. The iPhone 17 Pro has a 64-bit ARM processor, so the code is generated for that. OpenMP (multi-threading) is switched off to keep the code simple.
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
codegen -config cfg paddyClassify -args {zeros(640,480,3,"uint8")} -d codegen/lib -report
libBuildSeconds = toc
g = [dir(fullfile("codegen","lib","*.cpp")); dir(fullfile("codegen","lib","*.h"))];
sourceFiles = numel(g), sourceMB = sum([g.bytes])/2^20
%%
%[text] ## Save the Results
codegenResults = table(accuracyFunction,msPerPhotoMATLAB,msPerPhotoMEX,agreement,maxDifference,sourceFiles,sourceMB,mexBuildSeconds,libBuildSeconds)
writetable(codegenResults,fullfile("data","codegenResults.csv"))
save(fullfile("data","codegenResults.mat"),"codegenResults","classMATLAB","classMEX","probMATLAB","probMEX","testRows")
diary off
%[text] Next, open **Part4\_BuildIPhoneApp**.
