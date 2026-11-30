function fig = plotMobileNetBlocks(net,inputSize,titleText)
%plotMobileNetBlocks Draw MobileNet-v2 as one pretrained block plus the new last layers.
%   fig = plotMobileNetBlocks(net,inputSize,titleText) draws the input, the
%   pretrained MobileNet-v2 feature extractor as one wide box, global
%   average pooling, the new fully connected layer, and softmax. Under
%   each box are its output size, found by passing a zero image of size
%   inputSize ([height width channels]) through the network, and its
%   number of learnable parameters. Bold outlines mark the two parts that
%   the tutorial replaces: the input layer and the classifier.

layerNames = string({net.Layers.Name});
learnLayer = string(net.Learnables.Layer);
numLearn = cellfun(@numel,net.Learnables.Value);
iBackbone = find(layerNames == "out_relu");
nBackbone = sum(numLearn(~ismember(learnLayer,["Logits" "global_average_pooling2d_1"])));
nFC = sum(numLearn(learnLayer == "Logits"));

lastNames = ["out_relu" "global_average_pooling2d_1" "Logits" "Logits_softmax"];
X = dlarray(zeros([inputSize 1],"single"),"SSCB");
outputs = cell(1,numel(lastNames));
[outputs{:}] = predict(net,X,Outputs=lastNames);
sizes = [{shapeText(X)} cellfun(@shapeText,outputs,UniformOutput=false)];

blue = [0.00 0.45 0.74]; gray = [0.55 0.55 0.55]; red = [0.64 0.08 0.18]; purple = [0.49 0.18 0.56]; cyan = [0.30 0.75 0.93];
labels = ["Input" "MobileNet-v2" "Global average" + newline + "pooling" "Fully" + newline + "connected" "Softmax"];
widths = [1.3 5.2 1.6 1.4 1.3];
heights = [1.6 2.6 1.6 1.2 1.2];
colors = {gray blue red purple cyan};
bold = [true false false true false];
details = ["" "Pretrained on ImageNet" + newline + "first convolution," + newline + "17 bottleneck blocks," + newline + "last convolution" + newline + iBackbone + " layers" "" "New: 10 outputs" ""];
params = ["" sprintf("%.2f million parameters",nBackbone/1e6) "" sprintf("%.1f thousand parameters",nFC/1e3) ""];

fig = figure(Theme="light",Color="w",Position=[100 100 1300 420]);
ax = axes(fig,Position=[0.01 0.02 0.98 0.86]);
hold(ax,"on")
axis(ax,"off")
gap = 0.6; x = 0;
for k = 1:5
    h = heights(k);
    rectangle(ax,Position=[x -h/2 widths(k) h],FaceColor=colors{k},EdgeColor="k",LineWidth=0.5 + 2.5*bold(k));
    if k == 2
        text(ax,x + widths(k)/2,0,labels(k) + newline + details(k),HorizontalAlignment="center",FontSize=13,Color="w",FontWeight="bold")
    else
        text(ax,x + widths(k)/2,h/2 + 0.12,labels(k),HorizontalAlignment="center",VerticalAlignment="bottom",FontSize=12,FontWeight="bold")
        if details(k) ~= ""
            text(ax,x + widths(k)/2,0,details(k),HorizontalAlignment="center",FontSize=11,Color="w",FontWeight="bold")
        end
    end
    text(ax,x + widths(k)/2,-h/2 - 0.12,sizes{k} + newline + params(k),HorizontalAlignment="center",VerticalAlignment="top",FontSize=12,Color=[0.25 0.25 0.25])
    if k < 5, plot(ax,[x + widths(k), x + widths(k) + gap],[0 0],"k",LineWidth=1.5), end
    x = x + widths(k) + gap;
end
axis(ax,[-0.2 x -2.6 2.2])
legend(ax,patch(ax,NaN,NaN,"w",EdgeColor="k",LineWidth=2.5,DisplayName="Replaced for the new task"),Location="southoutside",Box="off",FontSize=12)
title(ax,titleText,FontSize=14)
hold(ax,"off")
end

function txt = shapeText(y)
c = size(y,finddim(y,"C"));
s = finddim(y,"S");
if numel(s) == 2 && prod(size(y,s)) > 1
    txt = size(y,s(1)) + "×" + size(y,s(2)) + "×" + c;
else
    txt = string(c);
end
end
