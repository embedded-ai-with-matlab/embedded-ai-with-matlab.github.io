function makeWorkflowFigure
%makeWorkflowFigure Draw the seven-stage overview of the rice disease tutorial.
%   Run it from the tutorial folder. It uses the example photo in appTestPhotos, the app screenshot in images, and saves images/workflow.png.
addpath("helpers")
s = settings; s.matlab.appearance.figure.GraphicsTheme.TemporaryValue = "light";
C.navy = [0.06 0.19 0.35]; C.blue = [0.00 0.45 0.74]; C.orange = [0.85 0.33 0.10]; C.purple = [0.49 0.18 0.56];
C.gray = [0.55 0.55 0.55]; C.dark = [0.13 0.15 0.18]; C.paper = [0.95 0.95 0.95]; C.red = [0.64 0.08 0.18]; C.green = [0.20 0.55 0.25];
C.text = [0.12 0.14 0.18]; C.soft = [0.30 0.33 0.38];
cardX = @(i) 10 + (i-1)*200; cw = 176;    % card left edge and width
bodyTop = 176;
[fig,ax] = newCanvas(1400,580);
titleBar(ax,"End-to-End Workflow: Rice Disease Classification on a Phone",C)
nl = newline;
titles = {"Photo","Prepare" + nl + "data","MobileNet-v2","Train and" + nl + "test","MATLAB" + nl + "Coder","Build the" + nl + "app","Run on" + nl + "iPhone"};
for i = 1:7, cardFrame(ax,cardX(i),cw,i,titles{i},C), end
for i = 1:6, chevron(ax,cardX(i)+cw+2,cardX(i+1)-2,320,C), end
img = imread(fullfile("appTestPhotos","bacterial_leaf_blight_103702.jpg"));

% 1 photo
x0 = cardX(1);
hh = 190; ww = hh*size(img,2)/size(img,1);
image(ax,[x0+cw/2-ww/2 x0+cw/2+ww/2],[bodyTop+8 bodyTop+8+hh],img)
txt(ax,x0+cw/2,bodyTop+206,["10,407 labeled" "field photos"],14,C.text)
txt(ax,x0+cw/2,bodyTop+262,["9 diseases +" "healthy"],14.5,C.navy,"bold")

% 2 prepare
x0 = cardX(2);
rectangle(ax,Position=[x0+10 bodyTop+12 60 80],EdgeColor=C.soft,LineWidth=1.2)
text(ax,x0+40,bodyTop+52,["640 ×" "480"],HorizontalAlignment="center",FontSize=12,Color=C.soft)
arrowRight(ax,x0+74,x0+94,bodyTop+52)
image(ax,[x0+100 x0+100+51],[bodyTop+12 bodyTop+12+68],img)
txt(ax,x0+125,bodyTop+84,"224 × 168",12.5,C.text)
box(ax,[x0+12 bodyTop+112 cw-24 28],C.blue,"train  7,286",13,"w")
box(ax,[x0+12 bodyTop+144 cw-24 28],C.orange,"val  1,562",13,"w")
box(ax,[x0+12 bodyTop+176 cw-24 28],C.green,"test  1,559",13,"w")
txt(ax,x0+cw/2,bodyTop+212,["random split," "70 / 15 / 15"],13,C.soft)
txt(ax,x0+cw/2,bodyTop+262,["resize and" "split"],14.5,C.navy,"bold")

% 3 network
x0 = cardX(3);
box(ax,[x0+12 bodyTop+10 cw-24 34],C.gray,"Photo 224 × 168",13.5,"w")
box(ax,[x0+12 bodyTop+52 cw-24 96],C.blue,["MobileNet-v2" "pretrained on" "1.2 million photos"],13,"w")
box(ax,[x0+12 bodyTop+156 cw-24 50],C.purple,["New layer:" "10 classes"],14,"w")
txt(ax,x0+cw/2,bodyTop+262,["2.25 million" "parameters"],14.5,C.navy,"bold")

% 4 train and test
x0 = cardX(4);
bar(ax,x0+10,bodyTop+12,"Accuracy",92.7,C)
bar(ax,x0+10,bodyTop+58,"Macro F1",91.6,C)
bar(ax,x0+10,bodyTop+104,"Top three",98.9,C)
txt(ax,x0+cw/2,bodyTop+164,["1,559 test photos," "transfer learning"],13.5,C.text)
txt(ax,x0+cw/2,bodyTop+262,["50 min training" "on a Mac CPU"],14.5,C.navy,"bold")

% 5 MATLAB Coder
x0 = cardX(5);
box(ax,[x0+12 bodyTop+12 cw-24 54],C.orange,"MATLAB Coder",14,"w")
arrowDown(ax,x0+cw/2,bodyTop+68,bodyTop+92)
box(ax,[x0+8 bodyTop+94 cw-16 90],C.paper,["plain C++" "25 files" "no library"],14.5,C.dark)
txt(ax,x0+cw/2,bodyTop+196,["resizing and" "network together"],13.5,C.text)
txt(ax,x0+cw/2,bodyTop+262,["Same answers" "as MATLAB: 100%"],14.5,C.navy,"bold")

% 6 build the app
x0 = cardX(6);
box(ax,[x0+12 bodyTop+10 cw-24 52],C.navy,"Xcode project",14.5,"w")
box(ax,[x0+12 bodyTop+70 cw-24 52],C.blue,"SwiftUI app",14.5,"w")
box(ax,[x0+12 bodyTop+130 cw-24 52],C.paper,["C++ code" "inside"],13.5,C.dark)
txt(ax,x0+cw/2,bodyTop+194,"free Apple ID",13,C.soft)
txt(ax,x0+cw/2,bodyTop+262,["App: 9.8 MB," "no server"],14.5,C.navy,"bold")

% 7 iPhone
x0 = cardX(7);
scr = imread(fullfile("images","app-screen-1.png")); scr = scr(140:850,:,:);
hh = 232; ww = hh*size(scr,2)/size(scr,1);
rectangle(ax,Position=[x0+cw/2-ww/2-4 bodyTop+4 ww+8 hh+8],Curvature=0.08,FaceColor=C.dark,EdgeColor="none")
image(ax,[x0+cw/2-ww/2 x0+cw/2+ww/2],[bodyTop+8 bodyTop+8+hh],scr)
txt(ax,x0+cw/2,bodyTop+262,["≈110 ms" "per photo"],14.5,C.navy,"bold")

summary(ax,"Not measured yet: accuracy on photos from the phone’s own camera. The test split is random.",C)
saveFigure(fig,"workflow")

end

function [fig,ax] = newCanvas(wd,ht)
fig = figure(Theme="light",Color="w",Position=[100 100 wd ht],DefaultTextInterpreter="none");
ax = axes(fig,Position=[0 0 1 1]);
hold(ax,"on"); axis(ax,[0 wd 0 ht]); axis(ax,"off"); ax.YDir = "reverse"; ax.Clipping = "off";
end
function titleBar(ax,t,C)
text(ax,700,36,t,HorizontalAlignment="center",VerticalAlignment="middle",FontSize=25,FontWeight="bold",Color=C.text)
end
function cardFrame(ax,x0,cw,i,ttl,C)
rectangle(ax,Position=[x0 84 cw 404],Curvature=0.05,FaceColor="w",EdgeColor=C.navy,LineWidth=1.4)
rectangle(ax,Position=[x0 84 cw 78],Curvature=0.1,FaceColor=C.navy,EdgeColor="none")
rectangle(ax,Position=[x0 130 cw 32],FaceColor=C.navy,EdgeColor="none")
rectangle(ax,Position=[x0+8 108 30 30],Curvature=1,FaceColor="w",EdgeColor="none")
text(ax,x0+23,123,string(i),HorizontalAlignment="center",VerticalAlignment="middle",FontSize=16,FontWeight="bold",Color=C.navy)
text(ax,x0+46,123,ttl,HorizontalAlignment="left",VerticalAlignment="middle",FontSize=14.5,FontWeight="bold",Color="w")
end
function chevron(ax,x1,x2,y,C)
patch(ax,[x1+2 x2-2 x1+2],[y-14 y y+14],C.navy,EdgeColor="none")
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
if font == "FixedWidth", ha = "left"; xx = pos(1)+10; end
text(ax,xx,pos(2)+pos(4)/2,txtLines,HorizontalAlignment=ha,VerticalAlignment="middle",FontSize=fs,Color=txtColor,FontName=fontName,FontWeight=weight)
end
function bar(ax,x,y,label,value,C)
text(ax,x,y,label,HorizontalAlignment="left",VerticalAlignment="top",FontSize=13,Color=C.soft)
rectangle(ax,Position=[x y+20 152 14],Curvature=0.5,FaceColor=[0.9 0.9 0.9],EdgeColor="none")
rectangle(ax,Position=[x y+20 152*value/100 14],Curvature=0.5,FaceColor=C.blue,EdgeColor="none")
text(ax,x+152,y,sprintf("%.1f%%",value),HorizontalAlignment="right",VerticalAlignment="top",FontSize=14.5,FontWeight="bold",Color=C.navy)
end
function arrowDown(ax,x,y1,y2)
plot(ax,[x x],[y1 y2-8],"k",LineWidth=1.8)
patch(ax,[x-7 x x+7],[y2-9 y2 y2-9],"k",EdgeColor="none")
end
function arrowRight(ax,x1,x2,y)
plot(ax,[x1 x2-7],[y y],"k",LineWidth=1.8)
patch(ax,[x2-9 x2 x2-9],[y-6 y y+6],"k",EdgeColor="none")
end
function summary(ax,t,C)
rectangle(ax,Position=[10 506 1380 46],Curvature=0.5,FaceColor=[0.89 0.93 0.99],EdgeColor="none")
text(ax,700,529,t,HorizontalAlignment="center",VerticalAlignment="middle",FontSize=16,FontAngle="italic",FontWeight="bold",Color=[0.08 0.18 0.40])
end
