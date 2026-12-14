function makeWorkflowFigure
%makeWorkflowFigure Draw the seven-stage overview of the PyTorch import tutorial.
%   Run it from the tutorial folder after the Live Script has run once (it uses
%   the selected photos in data/selected) and saves images/workflow.png.
C.navy = [0.06 0.19 0.35]; C.blue = [0.00 0.45 0.74]; C.orange = [0.85 0.33 0.10]; C.purple = [0.49 0.18 0.56];
C.dark = [0.13 0.15 0.18]; C.paper = [0.95 0.95 0.95]; C.green = [0.20 0.55 0.25]; C.text = [0.12 0.14 0.18]; C.soft = [0.30 0.33 0.38];
cardX = @(i) 10 + (i-1)*200; cw = 176; bodyTop = 176;
[fig,ax] = newCanvas(1400,580);
text(ax,700,46,"End-to-End Workflow: a PyTorch Model in MATLAB and on a Raspberry Pi 5",HorizontalAlignment="center",VerticalAlignment="middle",FontSize=23,FontWeight="bold",Color=C.text)
nl = newline;
titles = {"Photos","PyTorch" + nl + "model","Import","Prepare","Classify","Generate" + nl + "C++","Run on" + nl + "Pi 5"};
for i = 1:7, cardFrame(ax,cardX(i),cw,i,titles{i},C), end
for i = 1:6, patch(ax,[cardX(i)+cw+4 cardX(i+1)-4 cardX(i)+cw+4],[306 320 334],C.navy,EdgeColor="none"), end
photos = imageDatastore(fullfile("data","selected"),IncludeSubfolders=true,LabelSource="foldernames");
pick = @(c) photos.Files{find(photos.Labels==c,1)};
show = @(x0,y0,w,h,f) image(ax,[x0 x0+w],[y0 y0+h],imresize(centerSquare(imread(f)),[96 96]));

x0 = cardX(1);                                                   % 1 photos
c4 = ["cat" "motorbike" "fruit" "airplane"];
for k = 1:4
    show(x0+10+mod(k-1,2)*84, bodyTop+6+floor((k-1)/2)*84, 76,76, pick(c4(k)))
end
txt(ax,x0+cw/2,bodyTop+182,["Natural Images," "8 categories"],13.5,C.text)
box(ax,[x0+10 bodyTop+212 cw-20 28],C.paper,"6,899 photos",14,C.dark)
txt(ax,x0+cw/2,bodyTop+254,["500 chosen," "evenly"],14.5,C.navy,"bold")

x0 = cardX(2);                                                   % 2 PyTorch model
box(ax,[x0+10 bodyTop+8 cw-20 44],C.orange,"mnasnet1_0.pt",14.5,"w")
txt(ax,x0+cw/2,bodyTop+64,["made and trained" "in PyTorch"],13.5,C.text)
box(ax,[x0+10 bodyTop+116 cw-20 30],C.paper,"ImageNet: 1,000 classes",10.5,C.dark)
box(ax,[x0+10 bodyTop+152 cw-20 30],C.paper,"18 MB file",13.5,C.dark)
txt(ax,x0+cw/2,bodyTop+196,["MathWorks provides" "the file"],13,C.soft)
txt(ax,x0+cw/2,bodyTop+254,["No Python" "needed"],14.5,C.navy,"bold")

x0 = cardX(3);                                                   % 3 import
box(ax,[x0+8 bodyTop+4 cw-16 54],C.blue,["importNetwork" "FromPyTorch"],12.5,"w","FixedWidth")
arrowDown(ax,x0+cw/2,bodyTop+60,bodyTop+78)
box(ax,[x0+10 bodyTop+80 cw-20 34],C.paper,"dlnetwork",14,C.dark)
txt(ax,x0+cw/2,bodyTop+126,["standard MATLAB" "layers only"],13,C.text)
box(ax,[x0+10 bodyTop+176 cw-20 30],C.paper,"156 layers",14,C.dark)
box(ax,[x0+10 bodyTop+212 cw-20 30],C.paper,"4.4 M parameters",13.5,C.dark)
txt(ax,x0+cw/2,bodyTop+254,["about 1 minute"],14.5,C.navy,"bold")

x0 = cardX(4);                                                   % 4 prepare
box(ax,[x0+10 bodyTop+4 cw-20 30],C.paper,"1  resize, short side 256",11,C.dark)
box(ax,[x0+10 bodyTop+40 cw-20 30],C.paper,"2  center crop 224 × 224",11,C.dark)
box(ax,[x0+10 bodyTop+76 cw-20 30],C.paper,"3  scale to 0 … 1",12,C.dark)
box(ax,[x0+10 bodyTop+112 cw-20 30],C.paper,"4  subtract mean, ÷ std",11,C.dark)
show(x0+10,bodyTop+156,72,72,pick("dog")); patch(ax,[x0+88 x0+100 x0+88],[bodyTop+184 bodyTop+192 bodyTop+200],C.navy,EdgeColor="none")
show(x0+104,bodyTop+156,62,62,pick("dog"))
txt(ax,x0+cw/2,bodyTop+254,["same recipe as" "in PyTorch"],14.5,C.navy,"bold")

x0 = cardX(5);                                                   % 5 classify
box(ax,[x0+10 bodyTop+4 cw-20 30],C.paper,"500 photos",14,C.dark); arrowDown(ax,x0+cw/2,bodyTop+36,bodyTop+52)
box(ax,[x0+10 bodyTop+54 cw-20 34],C.orange,"predict + softmax",12.5,"w"); arrowDown(ax,x0+cw/2,bodyTop+90,bodyTop+106)
box(ax,[x0+8 bodyTop+108 cw-16 70],C.dark,["airliner      0.50" "tabby         0.30" "..."],11,[0.85 0.95 0.85],"FixedWidth")
txt(ax,x0+cw/2,bodyTop+190,["top-5 classes" "per photo"],13,C.text)
txt(ax,x0+cw/2,bodyTop+254,["6.0 ms per" "photo on a Mac"],14.5,C.navy,"bold")

x0 = cardX(6);                                                   % 6 C++
box(ax,[x0+10 bodyTop+6 cw-20 30],C.paper,"expandLayers",13,C.dark,"FixedWidth"); arrowDown(ax,x0+cw/2,bodyTop+38,bodyTop+54)
box(ax,[x0+10 bodyTop+56 cw-20 36],C.orange,"codegen",14.5,"w","FixedWidth"); arrowDown(ax,x0+cw/2,bodyTop+94,bodyTop+110)
box(ax,[x0+8 bodyTop+112 cw-16 70],C.paper,["plain C++ code" "+ weights" "21 MB"],13,C.dark)
txt(ax,x0+cw/2,bodyTop+194,["no extra library"],13,C.text)
txt(ax,x0+cw/2,bodyTop+254,["one function:" "photo → scores"],14,C.navy,"bold")

x0 = cardX(7);                                                   % 7 Pi
box(ax,[x0+10 bodyTop+4 cw-20 30],C.paper,"copy to the Pi",13,C.dark); arrowDown(ax,x0+cw/2,bodyTop+36,bodyTop+52)
box(ax,[x0+10 bodyTop+54 cw-20 30],C.paper,"build with g++ (5 s)",12.5,C.dark); arrowDown(ax,x0+cw/2,bodyTop+86,bodyTop+102)
box(ax,[x0+10 bodyTop+104 cw-20 30],C.green,"run 20 photos",13.5,"w")
txt(ax,x0+cw/2,bodyTop+146,["same top-1 as" "MATLAB: 20 of 20"],12.5,C.text)
txt(ax,x0+cw/2,bodyTop+196,["37 MB of memory"],13,C.soft)
txt(ax,x0+cw/2,bodyTop+254,["111 ms per" "photo"],14.5,C.navy,"bold")

rectangle(ax,Position=[10 506 1380 46],Curvature=0.5,FaceColor=[0.89 0.93 0.99],EdgeColor="none")
text(ax,700,529,"Everything runs in MATLAB: no Python is used at any step. The Pi runs generated C++, not MATLAB.",HorizontalAlignment="center",VerticalAlignment="middle",FontSize=16,FontAngle="italic",FontWeight="bold",Color=[0.08 0.18 0.40])
saveFigure(fig,"workflow")
end

function I = centerSquare(I)
if size(I,3)==1, I = repmat(I,1,1,3); end
[h,w,~] = size(I); s = min(h,w); I = I(floor((h-s)/2)+(1:s), floor((w-s)/2)+(1:s), 1:3);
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
function box(ax,pos,color,txtLines,fs,txtColor,font)
if nargin < 7, font = "Helvetica"; end
fontName = "Helvetica"; weight = "bold";
if font == "FixedWidth", fontName = "Menlo"; weight = "normal"; end
rectangle(ax,Position=pos,Curvature=0.08,FaceColor=color,EdgeColor="none")
ha = "center"; xx = pos(1)+pos(3)/2;
text(ax,xx,pos(2)+pos(4)/2,txtLines,HorizontalAlignment=ha,VerticalAlignment="middle",FontSize=fs,Color=txtColor,FontName=fontName,FontWeight=weight)
end
function arrowDown(ax,x,y1,y2)
plot(ax,[x x],[y1 y2-8],"k",LineWidth=1.8)
patch(ax,[x-7 x x+7],[y2-9 y2 y2-9],"k",EdgeColor="none")
end
