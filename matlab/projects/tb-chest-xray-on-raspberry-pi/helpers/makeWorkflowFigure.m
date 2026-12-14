function makeWorkflowFigure
%makeWorkflowFigure Draw the seven-stage overview of the chest X-ray tutorial.
%   Run it from the tutorial folder after the Live Script has run once. It uses
%   data/demoImages.mat and saves images/workflow.png.
addpath("helpers")
s = settings; s.matlab.appearance.figure.GraphicsTheme.TemporaryValue = "light";
C.navy = [0.06 0.19 0.35]; C.blue = [0.00 0.45 0.74]; C.orange = [0.85 0.33 0.10]; C.purple = [0.49 0.18 0.56];
C.gray = [0.55 0.55 0.55]; C.dark = [0.13 0.15 0.18]; C.paper = [0.95 0.95 0.95]; C.red = [0.64 0.08 0.18]; C.green = [0.20 0.55 0.25];
C.text = [0.12 0.14 0.18]; C.soft = [0.30 0.33 0.38];
cardX = @(i) 10 + (i-1)*200; cw = 176;    % card left edge and width
bodyTop = 176;
[fig,ax] = newCanvas(1400,580);
titleBar(ax,"End-to-End Workflow: Chest X-ray Screening on a Raspberry Pi 5",C)
nl = newline;
titles = {"Public" + nl + "X-rays","Prepare" + nl + "the images","Define the" + nl + "network","Train and" + nl + "test","Simulink" + nl + "model","Deploy" + nl + "to the Pi","Run on" + nl + "the Pi 5"};
for i = 1:7, cardFrame(ax,cardX(i),cw,i,titles{i},C), end
for i = 1:6, chevron(ax,cardX(i)+cw+2,cardX(i+1)-2,320,C), end
load(fullfile("data","demoImages.mat"),"imageBank","trueLabel")
iN = find(trueLabel==0,1); iT = find(trueLabel==1,1);
show = @(x0,y0,w,h,I) image(ax,[x0 x0+w],[y0 y0+h],repmat(uint8(I),1,1,3));

% 1 data
x0 = cardX(1);
show(x0+10,bodyTop+6,74,74,imageBank(:,:,iN)); show(x0+92,bodyTop+6,74,74,imageBank(:,:,iT))
txt(ax,x0+47,bodyTop+84,"Normal",13,C.text); txt(ax,x0+129,bodyTop+84,"TB",13,C.text)
txt(ax,x0+cw/2,bodyTop+122,["Kaggle chest X-ray" "database, 512 × 512"],13.5,C.text)
box(ax,[x0+10 bodyTop+176 cw-20 30],C.paper,"3,500 Normal",14,C.dark)
box(ax,[x0+10 bodyTop+212 cw-20 30],C.paper,"700 TB",14,C.dark)
txt(ax,x0+cw/2,bodyTop+262,["4,200" "X-rays"],14.5,C.navy,"bold")

% 2 prepare
x0 = cardX(2);
rectangle(ax,Position=[x0+10 bodyTop+8 100 100],FaceColor=[0.92 0.92 0.92],EdgeColor=[0.6 0.6 0.6])
text(ax,x0+60,bodyTop+58,"512 × 512",HorizontalAlignment="center",FontSize=13,Color=C.soft)
arrowRight(ax,x0+112,x0+134,bodyTop+58)
show(x0+136,bodyTop+36,30,30,imageBank(:,:,iT))
txt(ax,x0+151,bodyTop+70,"128",12,C.text)
txt(ax,x0+cw/2,bodyTop+118,["average each 4 × 4" "block of pixels"],13,C.text)
box(ax,[x0+10 bodyTop+176 cw-20 28],C.blue,"70% train",13.5,"w"); 
box(ax,[x0+10 bodyTop+208 82 28],C.orange,"15% val",12.5,"w"); box(ax,[x0+94 bodyTop+208 72 28],C.purple,"15% test",12.5,"w")
txt(ax,x0+cw/2,bodyTop+262,["Random split," "same share of TB"],14.5,C.navy,"bold")

% 3 network
x0 = cardX(3);
sizes = [64 52 40 30 22]; ylab = ["128" "64" "32" "16" "8"];
for k = 1:4
    wd = 24; hh = sizes(k)+10; px = x0+10+(k-1)*38;
    rectangle(ax,Position=[px bodyTop+62-hh/2 wd hh],FaceColor=C.blue*(1-0.12*(k-1))+0.1*(k-1),EdgeColor="none")
end
txt(ax,x0+cw/2,bodyTop+108,["4 blocks: Conv, BN," "ReLU, MaxPool"],13,C.text)
box(ax,[x0+10 bodyTop+156 cw-20 28],C.paper,"Average pool",13.5,C.dark)
box(ax,[x0+10 bodyTop+190 cw-20 28],C.paper,"Dropout, Linear 2",13.5,C.dark)
txt(ax,x0+cw/2,bodyTop+226,"Normal / TB scores",13,C.soft)
txt(ax,x0+cw/2,bodyTop+262,["98 thousand" "parameters"],14.5,C.navy,"bold")

% 4 train and test
x0 = cardX(4);
txt(ax,x0+cw/2,bodyTop+8,["Adam, 20 epochs," "TB counted 5×"],13.5,C.text)
bar(ax,x0+10,bodyTop+60,"Accuracy",99.5,C)
bar(ax,x0+10,bodyTop+104,"TB recall",98.1,C)
bar(ax,x0+10,bodyTop+148,"Precision",99.0,C)
txt(ax,x0+cw/2,bodyTop+190,["630 test X-rays:" "2 TB missed," "1 false alarm"],12.5,C.text)
txt(ax,x0+cw/2,bodyTop+262,["about 4 min" "on a laptop CPU"],14.5,C.navy,"bold")

% 5 Simulink
x0 = cardX(5);
box(ax,[x0+10 bodyTop+4 cw-20 28],C.paper,"40 stored X-rays",13,C.dark); arrowDown(ax,x0+cw/2,bodyTop+34,bodyTop+50)
box(ax,[x0+10 bodyTop+52 cw-20 36],C.orange,"Predict (network)",13.5,"w"); arrowDown(ax,x0+cw/2,bodyTop+90,bodyTop+106)
box(ax,[x0+10 bodyTop+108 cw-20 28],C.paper,"TB score ≥ 0.5 ?",13,C.dark); arrowDown(ax,x0+cw/2,bodyTop+138,bodyTop+154)
box(ax,[x0+10 bodyTop+156 82 28],C.green,"LED",13.5,"w"); box(ax,[x0+94 bodyTop+156 72 28],C.green,"Display",13,"w")
txt(ax,x0+cw/2,bodyTop+194,["Simulink + Raspberry" "Pi Blockset"],13,C.text)
txt(ax,x0+cw/2,bodyTop+262,["Matches MATLAB:" "40 of 40 images"],14.5,C.navy,"bold")

% 6 deploy
x0 = cardX(6);
box(ax,[x0+10 bodyTop+8 cw-20 44],C.orange,"Monitor & Tune",14.5,"w"); arrowDown(ax,x0+cw/2,bodyTop+54,bodyTop+72)
box(ax,[x0+8 bodyTop+74 cw-16 100],C.paper,["generate C++" "copy to the Pi" "build with the" "Pi's compiler"],13.5,C.dark)
txt(ax,x0+cw/2,bodyTop+186,["no C++ written" "by hand"],13.5,C.text)
txt(ax,x0+cw/2,bodyTop+262,["85 s the" "first time"],14.5,C.navy,"bold")

% 7 run
x0 = cardX(7);
show(x0+8,bodyTop+6,40,40,imageBank(:,:,iN)); show(x0+52,bodyTop+6,40,40,imageBank(:,:,iT));
box(ax,[x0+98 bodyTop+4 70 44],C.dark,["LED on" "= TB"],12,[0.85 0.95 0.85])
box(ax,[x0+8 bodyTop+60 cw-16 74],C.dark,["#1 TB     99.9%" "#5 Normal   0.1%"],11.5,[0.85 0.95 0.85],"FixedWidth")
box(ax,[x0+12 bodyTop+146 cw-24 32],C.green,"Pi 5: tested",14.5,"w")
txt(ax,x0+cw/2,bodyTop+186,["same answers as" "MATLAB: 20 of 20"],13,C.text)
txt(ax,x0+cw/2,bodyTop+262,["47 ms per" "X-ray"],14.5,C.navy,"bold")

summary(ax,"Teaching demo, not a medical device. The split is random, so the numbers are optimistic. The Pi uses stored X-rays.",C)
saveFigure(fig,"workflow")

end

function [fig,ax] = newCanvas(wd,ht)
fig = figure(Theme="light",Color="w",Position=[100 100 wd ht],DefaultTextInterpreter="none");
ax = axes(fig,Position=[0 0 1 1]);
hold(ax,"on"); axis(ax,[0 wd 0 ht]); axis(ax,"off"); ax.YDir = "reverse"; ax.Clipping = "off";
end
function titleBar(ax,t,C)
text(ax,700,46,t,HorizontalAlignment="center",VerticalAlignment="middle",FontSize=23,FontWeight="bold",Color=C.text)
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
