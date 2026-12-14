function makeResultFigures
%makeResultFigures Make the figures used in the written tutorial (light theme).
%   Run it from the tutorial folder after the Live Script has trained the network.
addpath("helpers")
s = settings; s.matlab.appearance.figure.GraphicsTheme.TemporaryValue = "light";
load(fullfile("data","xray128.mat"),"X","Y","split","classNames")
load(fullfile("models","tbNet.mat"),"net")
t = split == "test";
Xtest = X(:,:,:,t); Ytest = Y(t);
score = minibatchpredict(net, Xtest); tb = score(:,2);

% Layer diagram of the network
fig = plotImageNetworkArchitecture(net,[128 128 1],"Chest X-ray CNN on a 128 × 128 gray image");
saveFigure(fig,"architecture")

% Sample X-rays: 4 normal, 4 TB from the test set
rng(3)
nIdx = find(Ytest=="Normal"); tIdx = find(Ytest=="TB");
pick = [nIdx(randperm(numel(nIdx),4)); tIdx(randperm(numel(tIdx),4))];
fig = figure(Theme="light",Color="w",Position=[100 100 1000 520]);
tl = tiledlayout(fig,2,4,TileSpacing="compact",Padding="compact");
for k = 1:8
    ax = nexttile(tl); image(ax,repmat(Xtest(:,:,1,pick(k)),1,1,3)); axis(ax,"image","off")
    title(ax,sprintf("%s, TB score %.1f%%",string(Ytest(pick(k))),100*tb(pick(k))),Interpreter="none",FontSize=12)
end
saveFigure(fig,"samples")

% Confusion matrix at threshold 0.5
pred = categorical(classNames(1+(tb>=0.5)),classNames);
fig = figure(Theme="light",Color="w",Position=[100 100 520 440]);
cc = confusionchart(fig,Ytest,pred); cc.FontSize = 14; title(cc,"Test set, threshold 0.5")
saveFigure(fig,"confusion")

% Recall and precision against the threshold
th = linspace(0,1,201); rec = zeros(size(th)); prec = rec; spec = rec;
isTB = Ytest=="TB";
for i = 1:numel(th)
    p = tb >= th(i);
    rec(i) = nnz(p & isTB)/nnz(isTB); spec(i) = nnz(~p & ~isTB)/nnz(~isTB);
    if nnz(p) > 0, prec(i) = nnz(p & isTB)/nnz(p); else, prec(i) = 1; end
end
fig = figure(Theme="light",Color="w",Position=[100 100 760 440]);
plot(th,100*rec,LineWidth=2), hold on, plot(th,100*spec,LineWidth=2), plot(th,100*prec,LineWidth=2)
xline(0.5,"--",Color=[0.4 0.4 0.4]), hold off, grid on, ylim([80 100.5])
legend("TB recall","Normal recall","TB precision",Location="southwest")
xlabel("Threshold on the TB score"), ylabel("Percent"), title("What the threshold trades off")
saveFigure(fig,"threshold")
end
