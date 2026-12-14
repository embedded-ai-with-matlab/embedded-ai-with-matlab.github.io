function makeResultFigures
%makeResultFigures Draw the example photos with their top-5 classes and the speed histogram.
%   Run it from the tutorial folder after the Live Script has run once. It reads
%   data/results.mat and saves images/examples.png and images/latency.png.
load(fullfile("data","results.mat"),"results")
categoryNames = unique(results.Category);
rng(1)
fig = figure(Theme="light",Visible="off",Position=[100 100 1500 1000]);
tiledlayout(4,4,TileSpacing="compact",Padding="compact");
for c = 1:numel(categoryNames)
    rows = find(results.Category == categoryNames(c));
    k = rows(randi(numel(rows)));
    nexttile, imshow(imread(results.File(k))), title(categoryNames(c) + ":  " + results.Photo(k), Interpreter="none")
    nexttile
    barh(flipud(results.Top5Probability(k,:)'), FaceColor=[0.2 0.45 0.75])
    yticks(1:5), yticklabels(flipud(results.Top5(k,:)')), xlim([0 1]), xlabel("Probability")
end
saveFigure(fig,"examples")
fig = figure(Theme="light",Visible="off",Position=[100 100 800 420]);
typical = results.NetworkMs(results.NetworkMs <= 15);          % the few slower calls are left out of the plot
histogram(typical,30,FaceColor=[0.2 0.45 0.75])
xline(median(results.NetworkMs),"r--",sprintf("median %.1f ms",median(results.NetworkMs)))
xlabel("Time per photo (ms)"), ylabel("Photos"), title(sprintf("%d of 500 photos shown (%d slower calls not shown)",numel(typical),500-numel(typical)))
saveFigure(fig,"latency")
end
