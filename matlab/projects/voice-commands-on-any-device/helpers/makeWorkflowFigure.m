function makeWorkflowFigure
%makeWorkflowFigure Draw the seven-stage overview of the voice command tutorial.
%   Run it from the tutorial folder. It uses the clip testClips/yes_272.wav, the log-mel function, and saves images/workflow.png.
addpath("helpers")
s = settings; s.matlab.appearance.figure.GraphicsTheme.TemporaryValue = "light";
C.navy = [0.06 0.19 0.35]; C.blue = [0.00 0.45 0.74]; C.orange = [0.85 0.33 0.10]; C.purple = [0.49 0.18 0.56];
C.gray = [0.55 0.55 0.55]; C.dark = [0.13 0.15 0.18]; C.paper = [0.95 0.95 0.95]; C.red = [0.64 0.08 0.18]; C.green = [0.20 0.55 0.25];
C.text = [0.12 0.14 0.18]; C.soft = [0.30 0.33 0.38];
cardX = @(i) 10 + (i-1)*200; cw = 176;    % card left edge and width
bodyTop = 176;
[fig,ax] = newCanvas(1400,580);
titleBar(ax,"End-to-End Workflow: Voice Commands on Any Device",C)
nl = newline;
titles = {"Audio" + nl + "clip","Frames" + nl + "and FFT","Mel and" + nl + "log","Train and" + nl + "test","MATLAB" + nl + "Coder","Build" + nl + "with g++","Run on any" + nl + "device"};
for i = 1:7, cardFrame(ax,cardX(i),cw,i,titles{i},C), end
for i = 1:6, chevron(ax,cardX(i)+cw+2,cardX(i+1)-2,320,C), end
[x,~] = audioread(fullfile("testClips","yes_272.wav")); x(end+1:16000) = 0; x = x(1:16000);

% 1 audio
x0 = cardX(1);
rectangle(ax,Position=[x0+8 bodyTop+6 cw-16 130],FaceColor=[0.97 0.97 0.97],EdgeColor=[0.8 0.8 0.8])
plot(ax,x0+12+(cw-24)*linspace(0,1,16000),bodyTop+71-55*x/max(abs(x)),Color=C.blue,LineWidth=0.6)
txt(ax,x0+cw/2,bodyTop+146,["1 second of sound" "16,000 numbers"],14,C.text)
txt(ax,x0+cw/2,bodyTop+196,["Speech Commands," "unseen test speakers"],13,C.soft)
txt(ax,x0+cw/2,bodyTop+262,["28,420 clips" "12 classes"],14.5,C.navy,"bold")

% 2 frames and FFT
x0 = cardX(2);
wf = bodyTop+8;
plot(ax,x0+12+(cw-24)*linspace(0,1,16000),wf+22-18*x/max(abs(x)),Color=C.blue,LineWidth=0.5)
[~,iMax] = max(movmean(x.^2,400)); st = min(max(iMax-200,1),16000-399);
for k = 0:2
    px = x0+12+(cw-24)*(st+k*320*0.6)/16000;
    rectangle(ax,Position=[px wf+k*3 (cw-24)*400/16000*2.2 44-k*6],EdgeColor=[0.85 0.33 0.10],LineWidth=1)
end
win = 0.5-0.5*cos(2*pi*(0:399)'/400); sp = abs(fft(x(st:st+399).*win,512)); sp = 20*log10(sp(1:257)+1e-6);
sp = (sp-min(sp))/(max(sp)-min(sp));
rectangle(ax,Position=[x0+8 bodyTop+66 cw-16 90],FaceColor=[0.97 0.97 0.97],EdgeColor=[0.8 0.8 0.8])
plot(ax,x0+12+(cw-24)*linspace(0,1,257),bodyTop+150-76*sp,Color=C.blue,LineWidth=1.1)
txt(ax,x0+cw/2,bodyTop+162,["25 ms frames, every" "20 ms, Hann window,"],13.5,C.text)
txt(ax,x0+cw/2,bodyTop+208,"FFT: energy per pitch",13.5,C.text)
txt(ax,x0+cw/2,bodyTop+262,["49 frames" "per clip"],14.5,C.navy,"bold")

% 3 mel and log
x0 = cardX(3);
edges = 700*(10.^(linspace(0,2595*log10(1+8000/700),12)/2595)-1); edges = edges/8000;
for b = 1:10
    xs = x0+12+(cw-24)*[edges(b) edges(b+1) edges(b+2)];
    plot(ax,xs,[bodyTop+52 bodyTop+16 bodyTop+52],Color=C.blue,LineWidth=1.2)
end
plot(ax,[x0+12 x0+cw-12],[bodyTop+52 bodyTop+52],"k",LineWidth=0.8)
txt(ax,x0+cw/2,bodyTop+58,"40 mel bands",13.5,C.text)
S = logMelSpectrogram(x)'; lo = prctile(S(:),2); hi = max(S(:));
sc = min(max((flipud(S)-lo)/(hi-lo),0),1);
image(ax,[x0+22 x0+cw-22],[bodyTop+92 bodyTop+212],ind2rgb(uint8(255*sc),parula(256)))
txt(ax,x0+cw/2,bodyTop+218,"log of the energy",13.5,C.text)
txt(ax,x0+cw/2,bodyTop+262,["49 × 40" "picture"],14.5,C.navy,"bold")

% 4 train and test
x0 = cardX(4);
for k = 1:3
    rectangle(ax,Position=[x0+12+(k-1)*50 bodyTop+10+(k-1)*8 44 70-(k-1)*14],Curvature=0.1,FaceColor=C.blue*(1-0.15*(k-1))+0.12*(k-1),EdgeColor="none")
end
txt(ax,x0+cw/2,bodyTop+90,["Small CNN," "57 thousand" "parameters"],13.5,C.text)
bar(ax,x0+10,bodyTop+172,"Accuracy",91.1,C)
bar(ax,x0+10,bodyTop+216,"Macro F1",91.4,C)
txt(ax,x0+cw/2,bodyTop+262,["5 min training" "on a Mac CPU"],14.5,C.navy,"bold")

% 5 MATLAB Coder
x0 = cardX(5);
box(ax,[x0+12 bodyTop+12 cw-24 54],C.orange,"MATLAB Coder",14,"w")
arrowDown(ax,x0+cw/2,bodyTop+68,bodyTop+92)
box(ax,[x0+8 bodyTop+94 cw-16 90],C.paper,["plain C++" "30 files" "no library"],14.5,C.dark)
txt(ax,x0+cw/2,bodyTop+196,["spectrogram and" "network together"],13.5,C.text)
txt(ax,x0+cw/2,bodyTop+262,["Same answers" "as MATLAB: 100%"],14.5,C.navy,"bold")

% 6 build
x0 = cardX(6);
box(ax,[x0+8 bodyTop+10 cw-16 112],C.dark,["$ make" "g++ -O3 *.cpp" "-> ./voice"],12,[0.85 0.95 0.85],"FixedWidth")
txt(ax,x0+cw/2,bodyTop+136,["main.cpp reads a" "WAV file or sound" "from stdin"],13.5,C.text)
txt(ax,x0+cw/2,bodyTop+262,["Built in 2 s," "program 304 KB"],14.5,C.navy,"bold")

% 7 run
x0 = cardX(7);
box(ax,[x0+8 bodyTop+10 cw-16 76],C.dark,["$ ./voice" "yes 0.851 5.7"],12.5,[0.85 0.95 0.85],"FixedWidth")
txt(ax,x0+cw/2,bodyTop+94,"word, probability, ms",13,C.soft)
box(ax,[x0+12 bodyTop+126 cw-24 36],C.green,"Mac: tested",14.5,"w")
box(ax,[x0+12 bodyTop+170 cw-24 36],C.gray,"Pi, phone: next",14.5,"w")
txt(ax,x0+cw/2,bodyTop+262,["2–6 ms per clip" "on one Mac core"],14.5,C.navy,"bold")

summary(ax,"Not measured yet: accuracy with a live microphone, and speed on a board. Only the Mac is tested.",C)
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
