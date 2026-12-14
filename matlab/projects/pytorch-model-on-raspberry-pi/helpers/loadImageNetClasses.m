function classNames = loadImageNetClasses()
%LOADIMAGENETCLASSES The 1,000 ImageNet class names, in the standard order.
% The PyTorch model ships without a label list, so we borrow the list from
% MATLAB's ResNet-50 (also trained on ImageNet-1k, same class order).
    cacheFile = fullfile("models","imagenetClasses.mat");
    if isfile(cacheFile)
        s = load(cacheFile);
        classNames = s.classNames;
    else
        [~,classNames] = imagePretrainedNetwork("resnet50");
        classNames = string(classNames(:));
        save(cacheFile,"classNames")
    end
end
