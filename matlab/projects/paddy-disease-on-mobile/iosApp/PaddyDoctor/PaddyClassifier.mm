#import "PaddyClassifier.h"
#include "paddyClassify.h"
#include "paddyClassify_initialize.h"
#include <vector>
#include <mach/mach_time.h>

@implementation PaddyResult
@end

static const int kHeight = 640, kWidth = 480;   // the photo size that the generated function expects

@implementation PaddyClassifier

/// Draw the image into a 480 x 640 (width x height) RGBA bitmap. A landscape photo is rotated
/// to portrait first, and a photo with another shape is cropped in the center to 3:4.
+ (nullable NSData *)rgbaBitmapFrom:(UIImage *)image {
    CGImageRef cg = image.CGImage;
    if (!cg) return nil;
    CGFloat w = image.size.width, h = image.size.height;   // already upright (UIImage applies orientation)
    BOOL rotate = w > h;
    CGFloat sw = rotate ? h : w, sh = rotate ? w : h;       // size of the upright portrait photo
    CGFloat targetAspect = (CGFloat)kWidth / kHeight;
    CGFloat cropW = sw, cropH = sh;
    if (sw / sh > targetAspect) cropW = sh * targetAspect; else cropH = sw / targetAspect;
    CGFloat scale = kWidth / cropW;
    NSMutableData *data = [NSMutableData dataWithLength:(NSUInteger)kWidth * kHeight * 4];
    CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
    CGContextRef ctx = CGBitmapContextCreate(data.mutableBytes, kWidth, kHeight, 8, kWidth * 4, cs,
                                             kCGImageAlphaNoneSkipLast | kCGBitmapByteOrder32Big);
    CGColorSpaceRelease(cs);
    if (!ctx) return nil;
    CGContextSetInterpolationQuality(ctx, kCGInterpolationHigh);
    UIGraphicsPushContext(ctx);
    // UIKit drawing uses a top-left origin, so flip the context
    CGContextTranslateCTM(ctx, 0, kHeight);
    CGContextScaleCTM(ctx, 1, -1);
    CGContextTranslateCTM(ctx, kWidth / 2.0, kHeight / 2.0);
    if (rotate) CGContextRotateCTM(ctx, M_PI_2);
    CGContextScaleCTM(ctx, scale, scale);
    [image drawInRect:CGRectMake(-w / 2, -h / 2, w, h)];
    UIGraphicsPopContext();
    CGContextRelease(ctx);
    return data;
}

+ (nullable PaddyResult *)classify:(UIImage *)image {
    NSData *rgba = [self rgbaBitmapFrom:image];
    if (!rgba) return nil;
    // MATLAB order: photo(row, column, channel), the row index changes fastest
    std::vector<unsigned char> photo((size_t)kHeight * kWidth * 3);
    const unsigned char *p = (const unsigned char *)rgba.bytes;
    for (int r = 0; r < kHeight; r++)
        for (int c = 0; c < kWidth; c++)
            for (int ch = 0; ch < 3; ch++)
                photo[(size_t)r + (size_t)kHeight * c + (size_t)kHeight * kWidth * ch] = p[((size_t)r * kWidth + c) * 4 + ch];

    __block double classIndex = 0; __block double ms = 0;
    std::vector<float> probVec(10, 0.0f);
    float *prob = probVec.data();                 // plain pointers are captured by the block
    const unsigned char *photoData = photo.data();
    dispatch_semaphore_t done = dispatch_semaphore_create(0);
    NSThread *thread = [[NSThread alloc] initWithBlock:^{
        static dispatch_once_t once;
        dispatch_once(&once, ^{ paddyClassify_initialize(); });
        mach_timebase_info_data_t tb; mach_timebase_info(&tb);
        uint64_t t0 = mach_absolute_time();
        paddyClassify(photoData, &classIndex, prob);
        ms = (double)(mach_absolute_time() - t0) * tb.numer / tb.denom / 1e6;
        dispatch_semaphore_signal(done);
    }];
    thread.stackSize = 64 * 1024 * 1024;   // the generated code keeps large arrays on the stack
    [thread start];
    dispatch_semaphore_wait(done, DISPATCH_TIME_FOREVER);

    PaddyResult *result = [PaddyResult new];
    result.classIndex = (NSInteger)classIndex - 1;   // MATLAB counts from 1
    NSMutableArray *a = [NSMutableArray array];
    for (int i = 0; i < 10; i++) [a addObject:@(prob[i])];
    result.probabilities = a;
    result.milliseconds = ms;
    return result;
}
@end
