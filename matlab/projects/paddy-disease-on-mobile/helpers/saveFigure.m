function saveFigure(fig,name)
%saveFigure Save a figure as a PNG file in the images folder and close it.
%   The tutorial scripts call this so that every figure is kept on disk.
if ~isfolder("images"), mkdir("images"), end
exportgraphics(fig,fullfile("images",name + ".png"),Resolution=150);
close(fig)
end
