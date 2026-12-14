function makeOverviewFigure
%makeOverviewFigure Draw the seven-stage overview of the vibration severity tutorial.
%   Run it from the project folder. It reads three recordings from
%   data/raw/Vibration_Dataset and saves images/overview.png.
s = settings; s.matlab.appearance.figure.GraphicsTheme.TemporaryValue = "light";
C.navy = [0.06 0.19 0.35]; C.blue = [0.00 0.45 0.74]; C.orange = [0.85 0.33 0.10]; C.purple = [0.49 0.18 0.56];
C.dark = [0.13 0.15 0.18]; C.paper = [0.95 0.95 0.95]; C.green = [0.20 0.55 0.25]; C.red = [0.64 0.08 0.18]; C.text = [0.12 0.14 0.18]; C.soft = [0.30 0.33 0.38];
cardX = @(i) 10 + (i-1)*200; cw = 176; bodyTop = 176;
[fig,ax] = newCanvas(1400,580);
text(ax,700,46,"End-to-End Workflow: Vibration Severity Monitoring on an Arduino",HorizontalAlignment="center",VerticalAlignment="middle",FontSize=23,FontWeight="bold",Color=C.text)
nl = newline;
titles = {"Recordings","Prepare" + nl + "data","Train" + nl + "networks","Prune and" + nl + "project","Quantize","Generate" + nl + "C code","Run on the" + nl + "Arduino"};
for i = 1:7, cardFrame(ax,cardX(i),cw,i,titles{i},C), end
for i = 1:6, patch(ax,[cardX(i)+cw+4 cardX(i+1)-4 cardX(i)+cw+4],[306 320 334],C.navy,EdgeColor="none"), end

x0 = cardX(1);                                                   % 1 recordings
classes = ["NORMAL" "TAPPING" "GENTLE_SHAKING"]; shown = ["at rest" "tapping" "shaking"];
for k = 1:3
    T = readtable(fullfile("data","raw","Vibration_Dataset",classes(k),classes(k) + "_001.csv"));
    t = (T.timestamp_us - T.timestamp_us(1))/1e6; sel = t >= 5 & t < 8;
    a = [T.ax T.ay T.az]; a = vecnorm(a - mean(a),2,2);
    yy = bodyTop + 6 + (k-1)*58;
    rectangle(ax,Position=[x0+8 yy cw-16 52],FaceColor=C.paper,EdgeColor="none",Curvature=0.08)
    tt = t(sel); aa = a(sel);
    plot(ax,x0+14+(tt-tt(1))/(tt(end)-tt(1))*(cw-110),yy+26-aa/0.45*22,Color=C.blue,LineWidth=1.1)
    text(ax,x0+cw-12,yy+26,shown(k),HorizontalAlignment="right",VerticalAlignment="middle",FontSize=12,Color=C.text,FontWeight="bold")
end
txt(ax,x0+cw/2,bodyTop+184,["3 acceleration axes," "3 gyroscope axes"],12.5,C.text)
box(ax,[x0+10 bodyTop+226 cw-20 24],C.paper,"100 Hz, ~30 s each",12,C.dark)
txt(ax,x0+cw/2,bodyTop+264,["45 recordings," "15 per class"],14,C.navy,"bold")

x0 = cardX(2);                                                   % 2 prepare
box(ax,[x0+10 bodyTop+6 cw-20 30],C.paper,"resample to 100 Hz",12.5,C.dark); arrowDown(ax,x0+cw/2,bodyTop+38,bodyTop+54)
box(ax,[x0+10 bodyTop+56 cw-20 30],C.paper,"1 s windows, 6 channels",10.5,C.dark)
txt(ax,x0+cw/2,bodyTop+100,"split by recording:",13,C.text)
box(ax,[x0+10 bodyTop+130 cw-20 28],C.blue,"train  9 per class",12.5,"w")
box(ax,[x0+10 bodyTop+162 cw-20 28],C.orange,"val  3 per class",12.5,"w")
box(ax,[x0+10 bodyTop+194 cw-20 28],C.green,"test  3 per class",12.5,"w")
txt(ax,x0+cw/2,bodyTop+232,"1,566 / 261 / 261 windows",10.5,C.soft)
txt(ax,x0+cw/2,bodyTop+264,["whole recordings" "never shared"],14,C.navy,"bold")

x0 = cardX(3);                                                   % 3 train
box(ax,[x0+10 bodyTop+4 cw-20 44],C.blue,["1-D CNN" "classifier"],13.5,"w")
txt(ax,x0+cw/2,bodyTop+54,"level 0, 1, or 2",12.5,C.text)
box(ax,[x0+10 bodyTop+82 cw-20 44],C.purple,["autoencoder" "(normal data only)"],12,"w")
txt(ax,x0+cw/2,bodyTop+132,["flags vibration it" "does not recognize"],12.5,C.text)
box(ax,[x0+10 bodyTop+184 cw-20 28],C.paper,"threshold baseline 98.9%",10,C.dark)
box(ax,[x0+10 bodyTop+216 cw-20 28],C.paper,"CNN test accuracy 100%",10,C.dark)
txt(ax,x0+cw/2,bodyTop+264,["7,347" "parameters"],14,C.navy,"bold")

x0 = cardX(4);                                                   % 4 compress
box(ax,[x0+10 bodyTop+8 cw-20 40],C.orange,"Taylor pruning",13.5,"w"); arrowDown(ax,x0+cw/2,bodyTop+50,bodyTop+66)
box(ax,[x0+10 bodyTop+68 cw-20 40],C.orange,"projection",13.5,"w")
txt(ax,x0+cw/2,bodyTop+120,["each step followed" "by fine-tuning"],12.5,C.text)
bar(ax,x0+10,bodyTop+168,"Learnables left",24,C,"1,745")
txt(ax,x0+cw/2,bodyTop+222,"accuracy stays 100%",12.5,C.text)
txt(ax,x0+cw/2,bodyTop+264,["7,347 to 1,745" "(−76%)"],14,C.navy,"bold")

x0 = cardX(5);                                                   % 5 quantize
box(ax,[x0+10 bodyTop+8 cw-20 40],C.orange,"int8 + calibration",13,"w")
txt(ax,x0+cw/2,bodyTop+60,"float32 to 8-bit integers",11.5,C.text)
bar(ax,x0+10,bodyTop+98,"float32",100,C,"28.7 KB")
bar(ax,x0+10,bodyTop+146,"int8",6.9,C,"2.0 KB")
txt(ax,x0+cw/2,bodyTop+200,["same class on all" "261 test windows"],12.5,C.text)
txt(ax,x0+cw/2,bodyTop+264,["28.7 KB to 2.0 KB" "(−93%)"],14,C.navy,"bold")

x0 = cardX(6);                                                   % 6 generate
box(ax,[x0+10 bodyTop+6 cw-20 40],C.orange,["Embedded Coder" "MATLAB Coder"],12.5,"w"); arrowDown(ax,x0+cw/2,bodyTop+48,bodyTop+64)
box(ax,[x0+8 bodyTop+66 cw-16 70],C.paper,["C code" "for Arm Cortex-M4"],13.5,C.dark)
txt(ax,x0+cw/2,bodyTop+148,["made from the" "int8 networks"],12.5,C.text)
txt(ax,x0+cw/2,bodyTop+198,["compared with" "MATLAB first"],12.5,C.soft)
txt(ax,x0+cw/2,bodyTop+264,["identical levels" "and flags"],14,C.navy,"bold")

x0 = cardX(7);                                                   % 7 Arduino
box(ax,[x0+10 bodyTop+6 cw-20 40],C.dark,["Arduino Nano 33" "BLE Sense Rev1"],12,[0.85 0.95 0.85])
box(ax,[x0+10 bodyTop+58 49 24],C.green,"0",12,"w"); box(ax,[x0+63 bodyTop+58 49 24],[0.93 0.69 0.13],"1",12,"w"); box(ax,[x0+116 bodyTop+58 50 24],C.red,"2",12,"w")
txt(ax,x0+cw/2,bodyTop+84,["LED shows the level;" "blue = unknown"],11,C.soft)
box(ax,[x0+10 bodyTop+128 cw-20 28],C.paper,"11% flash, 18% RAM",12.5,C.dark)
box(ax,[x0+10 bodyTop+160 cw-20 28],C.paper,"65 ms per window",12.5,C.dark)
txt(ax,x0+cw/2,bodyTop+264,["live test: 34 of 34" "windows matched"],13.5,C.navy,"bold")

rectangle(ax,Position=[10 506 1380 46],Curvature=0.5,FaceColor=[0.89 0.93 0.99],EdgeColor="none")
text(ax,700,529,"Teaching classes for three conditions of one board, not machine-severity grades. A threshold on energy already gets 98.9%.",HorizontalAlignment="center",VerticalAlignment="middle",FontSize=15,FontAngle="italic",FontWeight="bold",Color=[0.08 0.18 0.40])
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
