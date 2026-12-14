function makeOverviewFigure
%makeOverviewFigure Draw the seven-stage overview of the digit recognition tutorial.
%   Run it from the project folder. It uses the digit images that come with
%   Deep Learning Toolbox and saves images/overview.png.
s = settings; s.matlab.appearance.figure.GraphicsTheme.TemporaryValue = "light";
C.navy = [0.06 0.19 0.35]; C.blue = [0.00 0.45 0.74]; C.orange = [0.85 0.33 0.10]; C.purple = [0.49 0.18 0.56];
C.dark = [0.13 0.15 0.18]; C.paper = [0.95 0.95 0.95]; C.green = [0.20 0.55 0.25]; C.red = [0.64 0.08 0.18]; C.text = [0.12 0.14 0.18]; C.soft = [0.30 0.33 0.38];
cardX = @(i) 10 + (i-1)*200; cw = 176; bodyTop = 176;
[fig,ax] = newCanvas(1400,580);
text(ax,700,46,"End-to-End Workflow: Reading Handwritten Digits on a Raspberry Pi 5",HorizontalAlignment="center",VerticalAlignment="middle",FontSize=23,FontWeight="bold",Color=C.text)
nl = newline;
titles = {"Digit" + nl + "images","Prepare" + nl + "data","Train the" + nl + "CNN","Prune and" + nl + "project","Quantize","Generate" + nl + "C++ code","Run on" + nl + "the Pi 5"};
for i = 1:7, cardFrame(ax,cardX(i),cw,i,titles{i},C), end
for i = 1:6, patch(ax,[cardX(i)+cw+4 cardX(i+1)-4 cardX(i)+cw+4],[306 320 334],C.navy,EdgeColor="none"), end
dataFolder = fullfile(matlabroot,"toolbox","nnet","nndemos","nndatasets","DigitDataset");
imds = imageDatastore(dataFolder,IncludeSubfolders=true,FileExtensions=".png",LabelSource="foldernames");
pick = @(d,k) pickFile(imds,d,k);
show = @(x0,y0,w,h,f) image(ax,[x0 x0+w],[y0 y0+h],repmat(imread(f),1,1,3));

x0 = cardX(1);                                                   % 1 images
digits = [3 7 1 9 4 0 5 2];
for k = 1:8
    show(x0+10+mod(k-1,4)*40, bodyTop+6+floor((k-1)/4)*40, 36,36, pick(digits(k),k))
end
txt(ax,x0+cw/2,bodyTop+98,["handwritten digits," "white on black"],13,C.text)
box(ax,[x0+10 bodyTop+146 cw-20 28],C.paper,"28 × 28 pixels",13.5,C.dark)
box(ax,[x0+10 bodyTop+180 cw-20 28],C.paper,"1,000 per digit",13.5,C.dark)
txt(ax,x0+cw/2,bodyTop+214,["from Deep Learning" "Toolbox"],11.5,C.soft)
txt(ax,x0+cw/2,bodyTop+264,["10,000 images," "10 classes"],14,C.navy,"bold")

x0 = cardX(2);                                                   % 2 prepare
box(ax,[x0+10 bodyTop+6 cw-20 28],C.blue,"train  7,000",13.5,"w")
box(ax,[x0+10 bodyTop+40 cw-20 28],C.orange,"val  1,500",13.5,"w")
box(ax,[x0+10 bodyTop+74 cw-20 28],C.green,"test  1,500",13.5,"w")
txt(ax,x0+cw/2,bodyTop+112,"70 / 15 / 15, random",12,C.soft)
txt(ax,x0+cw/2,bodyTop+136,["augmentation while" "training:"],12,C.text)
box(ax,[x0+10 bodyTop+176 cw-20 24],C.paper,"rotate, shear",12,C.dark)
box(ax,[x0+10 bodyTop+204 cw-20 24],C.paper,"scale, shift",12,C.dark)
txt(ax,x0+cw/2,bodyTop+264,["more writing" "styles seen"],14,C.navy,"bold")

x0 = cardX(3);                                                   % 3 train
sizes = [64 52 40 30]; 
for k = 1:3
    px = x0+14+(k-1)*50; hh = sizes(k)+6;
    rectangle(ax,Position=[px bodyTop+46-hh/2 28 hh],FaceColor=C.blue*(1-0.15*(k-1))+0.12*(k-1),EdgeColor="none")
end
txt(ax,x0+cw/2,bodyTop+88,["small CNN," "28 × 28 input"],13,C.text)
bar(ax,x0+10,bodyTop+132,"Test accuracy",98.9,C,"98.9%")
txt(ax,x0+cw/2,bodyTop+178,["Grad-CAM shows" "where it looks"],12.5,C.text)
txt(ax,x0+cw/2,bodyTop+264,["23,946" "parameters"],14,C.navy,"bold")

x0 = cardX(4);                                                   % 4 compress
box(ax,[x0+10 bodyTop+8 cw-20 40],C.orange,"Taylor pruning",13.5,"w"); arrowDown(ax,x0+cw/2,bodyTop+50,bodyTop+66)
box(ax,[x0+10 bodyTop+68 cw-20 40],C.orange,"projection",13.5,"w")
txt(ax,x0+cw/2,bodyTop+120,["each step followed" "by fine-tuning"],12.5,C.text)
bar(ax,x0+10,bodyTop+168,"Learnables left",33,C,"7,864")
txt(ax,x0+cw/2,bodyTop+222,"test accuracy 99.3%",12.5,C.text)
txt(ax,x0+cw/2,bodyTop+264,["23,946 to 7,864" "(−67%)"],14,C.navy,"bold")

x0 = cardX(5);                                                   % 5 quantize
box(ax,[x0+10 bodyTop+8 cw-20 40],C.orange,"int8 + calibration",13,"w")
txt(ax,x0+cw/2,bodyTop+60,"float32 to 8-bit integers",11.5,C.text)
bar(ax,x0+10,bodyTop+98,"float32",100,C,"93.5 KB")
bar(ax,x0+10,bodyTop+146,"int8",8.5,C,"7.9 KB")
txt(ax,x0+cw/2,bodyTop+200,["accuracy 97.8%;" "same digit as float" "for 98.2%"],11.5,C.text)
txt(ax,x0+cw/2,bodyTop+264,["93.5 KB to 7.9 KB" "(−92%)"],14,C.navy,"bold")

x0 = cardX(6);                                                   % 6 generate
rectangle(ax,Position=[x0+10 bodyTop+6 70 54],FaceColor=[0.92 0.92 0.92],EdgeColor=[0.6 0.6 0.6])
text(ax,x0+45,bodyTop+33,["frame" "480 × 640"],HorizontalAlignment="center",VerticalAlignment="middle",FontSize=10,Color=C.soft)
arrowRight(ax,x0+84,x0+104,bodyTop+33)
show(x0+108,bodyTop+14,38,38,pick(7,5))
txt(ax,x0+127,bodyTop+54,"28 × 28",10.5,C.text)
box(ax,[x0+10 bodyTop+82 cw-20 40],C.orange,["MATLAB Coder:" "digitDetect"],12,"w")
txt(ax,x0+cw/2,bodyTop+132,["C++ for 64-bit ARM" "with frame preparation"],10.5,C.text)
txt(ax,x0+cw/2,bodyTop+182,["same digits and" "probabilities as" "MATLAB"],11.5,C.soft)
txt(ax,x0+cw/2,bodyTop+264,["95.9% on test digits" "placed in frames"],13,C.navy,"bold")

x0 = cardX(7);                                                   % 7 Pi
box(ax,[x0+10 bodyTop+6 cw-20 40],C.dark,["Raspberry Pi 5" "+ Camera Module"],12,[0.85 0.95 0.85])
txt(ax,x0+cw/2,bodyTop+54,["built on the Pi" "from MATLAB"],12.5,C.text)
box(ax,[x0+10 bodyTop+100 cw-20 28],C.paper,"program 163 KB",12.5,C.dark)
box(ax,[x0+10 bodyTop+132 cw-20 28],C.paper,"28 MB of memory",12.5,C.dark)
box(ax,[x0+10 bodyTop+164 cw-20 28],C.green,"digit + confidence",12.5,"w")
txt(ax,x0+cw/2,bodyTop+264,["about 3 ms" "per frame"],14,C.navy,"bold")

rectangle(ax,Position=[10 506 1380 46],Curvature=0.5,FaceColor=[0.89 0.93 0.99],EdgeColor="none")
text(ax,700,529,"Not measured here: accuracy on a camera with your own handwriting (the lab shows how to measure it).",HorizontalAlignment="center",VerticalAlignment="middle",FontSize=16,FontAngle="italic",FontWeight="bold",Color=[0.08 0.18 0.40])
if ~isfolder("images"), mkdir("images"), end
exportgraphics(fig,fullfile("images","overview.png"),Resolution=150); close(fig)
end

function [fig,ax] = newCanvas(wd,ht)
fig = figure(Theme="light",Color="w",Position=[100 100 wd ht],DefaultTextInterpreter="none");
ax = axes(fig,Position=[0 0 1 1]); hold(ax,"on"); axis(ax,[0 wd 0 ht]); axis(ax,"off"); ax.YDir = "reverse"; ax.Clipping = "off";
end
function cardFrame(ax,x0,cw,i,ttl,C)
rectangle(ax,Position=[x0 84 cw 404],Curvature=0.05,FaceColor="w",EdgeColor=C.navy,LineWidth=1.4)
rectangle(ax,Position=[x0 84 cw 78],Curvature=0.1,FaceColor=C.navy,EdgeColor="none")
rectangle(ax,Position=[x0 130 cw 32],FaceColor=C.navy,EdgeColor="none")
rectangle(ax,Position=[x0+8 108 30 30],Curvature=1,FaceColor="w",EdgeColor="none")
text(ax,x0+23,123,string(i),HorizontalAlignment="center",VerticalAlignment="middle",FontSize=16,FontWeight="bold",Color=C.navy)
text(ax,x0+46,123,ttl,HorizontalAlignment="left",VerticalAlignment="middle",FontSize=14.5,FontWeight="bold",Color="w")
end
function txt(ax,x,y,lines,fs,color,weight)
if nargin < 7, weight = "normal"; end
text(ax,x,y,lines,HorizontalAlignment="center",VerticalAlignment="top",FontSize=fs,Color=color,FontWeight=weight)
end
function box(ax,pos,color,txtLines,fs,txtColor)
rectangle(ax,Position=pos,Curvature=0.08,FaceColor=color,EdgeColor="none")
text(ax,pos(1)+pos(3)/2,pos(2)+pos(4)/2,txtLines,HorizontalAlignment="center",VerticalAlignment="middle",FontSize=fs,Color=txtColor,FontName="Helvetica",FontWeight="bold")
end
function bar(ax,x,y,label,pct,C,valueText)
text(ax,x,y,label,HorizontalAlignment="left",VerticalAlignment="top",FontSize=12,Color=C.soft)
rectangle(ax,Position=[x y+20 156 12],Curvature=0.5,FaceColor=[0.9 0.9 0.9],EdgeColor="none")
rectangle(ax,Position=[x y+20 max(156*pct/100,6) 12],Curvature=0.5,FaceColor=C.blue,EdgeColor="none")
text(ax,x+156,y,valueText,HorizontalAlignment="right",VerticalAlignment="top",FontSize=13,FontWeight="bold",Color=C.navy)
end
function arrowDown(ax,x,y1,y2)
plot(ax,[x x],[y1 y2-8],"k",LineWidth=1.8)
patch(ax,[x-7 x x+7],[y2-9 y2 y2-9],"k",EdgeColor="none")
end
function arrowRight(ax,x1,x2,y)
plot(ax,[x1 x2-7],[y y],"k",LineWidth=1.8)
patch(ax,[x2-9 x2 x2-9],[y-6 y y+6],"k",EdgeColor="none")
end
function f = pickFile(imds,d,k)
idx = find(imds.Labels == string(d));
f = imds.Files{idx(k)};
end
