#import <Foundation/Foundation.h>
#import <UIKit/UIKit.h>

NS_ASSUME_NONNULL_BEGIN

/// Result of reading one photo: the class index (0 to 9) and the 10 probabilities.
@interface PaddyResult : NSObject
@property (nonatomic) NSInteger classIndex;
@property (nonatomic, strong) NSArray<NSNumber *> *probabilities;
@property (nonatomic) double milliseconds;   // time of the generated C++ function alone
@end

/// Thin wrapper around the C++ code that MATLAB Coder generated (paddyClassify).
@interface PaddyClassifier : NSObject
+ (nullable PaddyResult *)classify:(UIImage *)image;
@end

NS_ASSUME_NONNULL_END
