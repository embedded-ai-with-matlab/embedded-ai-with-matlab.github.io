function makeArchitectureFigure
%makeArchitectureFigure Draw the stages of MNASNet 1.0 with the size of the data after each stage.
%   Run it from the tutorial folder (needs models/mnasnet_imported.mat) and
%   it saves images/architecture.png. The sizes are measured by passing a
%   photo through the imported network.
load(fullfile("models","mnasnet_imported.mat"),"net")
inner = net.Layers(2).Network;
x = dlarray(zeros(224,224,3,1,"single"),"SSCB");
stageEnd = ["2" "7" "8" "9" "10" "11" "12" "13" "16"];            % last layer of every stage
sizes = cell(1,numel(stageEnd));
for k = 1:numel(stageEnd)
    y = predict(inner, x, Outputs=stageEnd(k));
    sizes{k} = size(y,1) + "×" + size(y,2) + "×" + size(y,3);
end
blocks = zeros(1,6);
for k = 1:6, blocks(k) = numel(inner.Layers(8+k).Network.Layers); end   % the six stacks are layers 9 to 14 of the inner network
labels = ["Input" "Stem" + newline + "conv 3×3, stride 2" "Separable" + newline + "conv" ...
    "Stack 1" + newline + blocks(1) + " blocks" "Stack 2" + newline + blocks(2) + " blocks" "Stack 3" + newline + blocks(3) + " blocks" ...
    "Stack 4" + newline + blocks(4) + " blocks" "Stack 5" + newline + blocks(5) + " blocks" "Stack 6" + newline + blocks(6) + " block" ...
    "Head" + newline + "conv 1×1" "Average" + newline + "pool" "Fully" + newline + "connected"];
shapes = ["224×224×3" sizes(1:9) "1280" "1000"];
channels = [3 32 16 24 40 80 96 192 320 1280 1280 1000];
colors = [0.55 0.55 0.55; 0.00 0.45 0.74; 0.00 0.45 0.74; repmat([0.85 0.33 0.10],6,1); 0.00 0.45 0.74; 0.64 0.08 0.18; 0.49 0.18 0.56];
fig = figure(Theme="light",Color="w",Position=[100 100 1500 420]);
ax = axes(fig,Position=[0.01 0.02 0.98 0.84]); hold(ax,"on"); axis(ax,"off")
w = 0.7; gap = 0.5; x0 = 0;
for k = 1:numel(labels)
    h = 0.8 + 2.6*sqrt(channels(k)/1280);
    rectangle(ax,Position=[x0 -h/2 w h],FaceColor=colors(k,:),EdgeColor="k",LineWidth=0.5)
    text(ax,x0+w/2,h/2+0.15,labels(k),HorizontalAlignment="center",VerticalAlignment="bottom",FontSize=9,FontWeight="bold")
    text(ax,x0+w/2,-h/2-0.15,shapes(k),HorizontalAlignment="center",VerticalAlignment="top",FontSize=9,Color=[0.3 0.3 0.3])
    if k < numel(labels), plot(ax,[x0+w x0+w+gap],[0 0],"k","LineWidth",0.8), end
    x0 = x0 + w + gap;
end
axis(ax,[-0.3 x0 -2.6 2.6])
title(ax,"MNASNet 1.0 as imported into MATLAB: 156 layers, 4.4 million parameters",FontSize=13)
text(ax,0,-2.55,"Orange: stacks of inverted residual blocks (expand, depthwise conv, project, with a skip connection when the sizes match). Height of a box grows with the number of channels.",FontSize=9,Color=[0.3 0.3 0.3])
saveFigure(fig,"architecture")
end
