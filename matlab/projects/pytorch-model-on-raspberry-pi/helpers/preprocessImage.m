function x = preprocessImage(img)
%PREPROCESSIMAGE Prepare one photo for MNASNet (the standard ImageNet recipe).
%   1. Make sure the image has three colour channels (RGB).
%   2. Resize so the SHORTER side is 256 pixels (bilinear).
%   3. Cut the central 224-by-224 square.
%   4. Scale to 0..1, subtract the ImageNet mean and divide by its standard
%      deviation, channel by channel.
% The result is a 224x224x3 single array, the format the imported network expects.
    if size(img,3) == 1
        img = repmat(img,1,1,3);
    end
    img = img(:,:,1:3);

    [h,w,~] = size(img);
    if h <= w
        img = imresize(img, [256 NaN], Method="bilinear");
    else
        img = imresize(img, [NaN 256], Method="bilinear");
    end
    img = single(img)/255;

    [h,w,~] = size(img);
    top  = floor((h-224)/2) + 1;
    left = floor((w-224)/2) + 1;
    img  = img(top:top+223, left:left+223, :);

    meanRGB = reshape(single([0.485 0.456 0.406]),1,1,3);
    stdRGB  = reshape(single([0.229 0.224 0.225]),1,1,3);
    x = (img - meanRGB) ./ stdRGB;
end
