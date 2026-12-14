function buildTBModel(modelName, piAddress, piUser)
%BUILDTBMODEL Build the Simulink model that classifies X-rays on a Raspberry Pi 5.
%   The model steps through a bank of test X-rays, classifies each one with the
%   trained network, lights the Pi's LED when TB is predicted, and shows the
%   result [image number, correct answer, predicted, TB score in percent] live on your computer through Simulink External mode.
%
%   Needs data/demoImages.mat and models/tbNetForSimulink.mat (made by the tutorial Live Script).

arguments
    modelName (1,1) string = "TBClassifier"
    piAddress (1,1) string = "raspberrypi.local"   % IP address or name of your Raspberry Pi
    piUser (1,1) string = "pi"                    % user name on your Raspberry Pi
end

if bdIsLoaded(modelName), close_system(modelName,0); end
if isfile(modelName+".slx"), delete(modelName+".slx"); end
new_system(modelName); open_system(modelName);
m = modelName;

% Load the image bank when the model opens, so the Constant block can find it
set_param(m, "PreLoadFcn", "load('data/demoImages.mat','imageBank','trueLabel');");
load("data/demoImages.mat","imageBank","trueLabel");        % also needed now
numImages = size(imageBank,3);

% --- Which image is next? A counter that goes 0,1,2,...,numImages-1 and repeats
add_block("simulink/Sources/Counter Limited",m+"/Next image", ...
    "uplimit",string(numImages-1),"tsamp","0.5");

% --- The image bank and the correct answer for each image
add_block("simulink/Sources/Constant",m+"/Image bank","Value","imageBank","OutDataTypeStr","single");
add_block("simulink/Sources/Constant",m+"/Correct answers","Value","trueLabel","OutDataTypeStr","uint8");

% --- Pick image number n out of the bank
add_block("simulink/Signal Routing/Selector",m+"/Pick image");
set_param(m+"/Pick image", ...
    "NumberOfDimensions","3","IndexMode","Zero-based", ...
    "IndexOptionArray",{'Select all','Select all','Index vector (port)'}, ...
    'Indices','{[],[],[]}',"InputPortWidth","-1");

% --- The network
add_block("deeplib/Predict",m+"/Network");
set_param(m+"/Network","Network","Network from MAT-file","NetworkFilePath","models/tbNetForSimulink.mat");

% --- Decide: TB if the TB score is above the threshold
add_block("simulink/Signal Routing/Selector",m+"/TB score", ...
    "NumberOfDimensions","1","IndexMode","One-based","IndexOptionArray",{'Index vector (dialog)'}, ...
    "Indices","2","InputPortWidth","2");
add_block("simulink/Sources/Constant",m+"/Threshold","Value","0.5","OutDataTypeStr","single");
add_block("simulink/Logic and Bit Operations/Relational Operator",m+"/Above threshold","Operator",">=");
add_block("simulink/Signal Attributes/Data Type Conversion",m+"/To number","OutDataTypeStr","uint8");

% --- The right answer for this image
add_block("simulink/Signal Routing/Selector",m+"/Pick answer", ...
    "NumberOfDimensions","1","IndexMode","Zero-based","IndexOptionArray",{'Index vector (port)'}, ...
    "InputPortWidth",string(numImages));

% --- Scale the TB score to a percentage
add_block("simulink/Math Operations/Gain",m+"/Score in percent","Gain","100");

% --- Show it: LED on the Pi, and live displays on your computer (External mode)
add_block("raspberrypiBasiclib/LED",m+"/LED","BoardProperty","Pi 5 Model");
add_block("simulink/Logic and Bit Operations/Logical Operator",m+"/Invert for LED","Operator","NOT");
% The four values go into one vector so they always arrive together
packed = ["Image number","Correct answer","Predicted","TB score (%)"];
for k = 1:4
    add_block("simulink/Signal Attributes/Data Type Conversion",m+"/As double "+k,"OutDataTypeStr","double");
end
add_block("simulink/Signal Routing/Mux",m+"/Pack result","Inputs","4");
add_block("simulink/Sinks/Display",m+"/Result");
set_param(m+"/Result","Format","short");

% --- Wire it up
add_line(m,"Next image/1","Pick image/2");
add_line(m,"Image bank/1","Pick image/1");
add_line(m,"Pick image/1","Network/1");
add_line(m,"Network/1","TB score/1");
add_line(m,"TB score/1","Above threshold/1");
add_line(m,"Threshold/1","Above threshold/2");
add_line(m,"Above threshold/1","To number/1");
add_line(m,"Correct answers/1","Pick answer/1");
add_line(m,"Next image/1","Pick answer/2");
add_line(m,"TB score/1","Score in percent/1");
add_line(m,"Above threshold/1","Invert for LED/1");   % the Pi 5 LED block drives the LED the other way round
add_line(m,"Invert for LED/1","LED/1");
add_line(m,"Next image/1","As double 1/1");
add_line(m,"Pick answer/1","As double 2/1");
add_line(m,"To number/1","As double 3/1");
add_line(m,"As double 1/1","Pack result/1");
add_line(m,"As double 2/1","Pack result/2");
add_line(m,"As double 3/1","Pack result/3");
add_line(m,"Score in percent/1","As double 4/1");
add_line(m,"As double 4/1","Pack result/4");
add_line(m,"Pack result/1","Result/1");

% --- Settings for the Raspberry Pi 5
set_param(m,"HardwareBoard","Raspberry Pi (64bit)");
cs = getActiveConfigSet(m);
buildFolder = "/home/"+piUser+"/MATLAB_ws/tbxray";     % where the Pi keeps the program
codertarget.data.setParameterValue(cs,'BoardParameters.DeviceAddress',char(piAddress));
codertarget.data.setParameterValue(cs,'BoardParameters.BuildDir',char(buildFolder));
codertarget.data.setParameterValue(cs,'BoardParameters.OnlineBuildDir',char(buildFolder));
% Bake the X-ray images into the program. Without this, External mode would
% send every pixel to the Pi one small message at a time (about 20 minutes).
set_param(m,"DefaultParameterBehavior","Inlined");
set_param(m,"SolverType","Fixed-step","Solver","FixedStepDiscrete","FixedStep","0.5","StopTime","inf");
set_param(m,"SimulationMode","external");
Simulink.BlockDiagram.arrangeSystem(m);
save_system(m);
end
