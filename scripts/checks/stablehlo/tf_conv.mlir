module @a_inference__lambda__30__.1 {
  func.func @main(%arg0: tensor<1x5x5x2xf32>, %arg1: tensor<3x3x2x3xf32>) -> tensor<1x5x5x3xf32> {
    %0 = stablehlo.reshape %arg0 : (tensor<1x5x5x2xf32>) -> tensor<1x5x5x2xf32>
    %1 = stablehlo.reshape %arg1 : (tensor<3x3x2x3xf32>) -> tensor<3x3x2x3xf32>
    %2 = stablehlo.convolution(%0, %1) dim_numbers = [b, 0, 1, f]x[0, 1, i, o]->[b, 0, 1, f], window = {stride = [1, 1], pad = [[1, 1], [1, 1]], lhs_dilate = [1, 1], rhs_dilate = [1, 1], reverse = [false, false]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64, precision_config = [#stablehlo<precision DEFAULT>, #stablehlo<precision DEFAULT>]} : (tensor<1x5x5x2xf32>, tensor<3x3x2x3xf32>) -> tensor<1x5x5x3xf32>
    %3 = stablehlo.reshape %2 : (tensor<1x5x5x3xf32>) -> tensor<1x5x5x3xf32>
    return %3 : tensor<1x5x5x3xf32>
  }
}
