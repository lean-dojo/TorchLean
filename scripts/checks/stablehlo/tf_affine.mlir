module @a_inference__lambda__11__.2 {
  func.func private @Sum_reduction.1(%arg0: tensor<f32>, %arg1: tensor<f32>) -> tensor<f32> {
    %0 = stablehlo.add %arg0, %arg1 : tensor<f32>
    return %0 : tensor<f32>
  }
  func.func @main(%arg0: tensor<5x4xf32>, %arg1: tensor<4x3xf32>, %arg2: tensor<3xf32>) -> tensor<5xf32> {
    %0 = stablehlo.reshape %arg0 : (tensor<5x4xf32>) -> tensor<5x4xf32>
    %1 = stablehlo.reshape %arg1 : (tensor<4x3xf32>) -> tensor<4x3xf32>
    %2 = stablehlo.dot %0, %1, precision = [DEFAULT, DEFAULT] {mhlo.frontend_attributes = {grad_x = "false", grad_y = "false"}} : (tensor<5x4xf32>, tensor<4x3xf32>) -> tensor<5x3xf32>
    %3 = stablehlo.transpose %2, dims = [0, 1] : (tensor<5x3xf32>) -> tensor<5x3xf32>
    %4 = stablehlo.reshape %arg2 : (tensor<3xf32>) -> tensor<3xf32>
    %5 = stablehlo.broadcast_in_dim %4, dims = [1] : (tensor<3xf32>) -> tensor<5x3xf32>
    %6 = stablehlo.add %3, %5 : tensor<5x3xf32>
    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %7 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<5x3xf32>
    %8 = stablehlo.maximum %6, %7 : tensor<5x3xf32>
    %9 = stablehlo.convert %8 : tensor<5x3xf32>
    %cst_0 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %10 = stablehlo.convert %cst_0 : tensor<f32>
    %11 = stablehlo.reduce(%9 init: %10) applies stablehlo.add across dimensions = [1] : (tensor<5x3xf32>, tensor<f32>) -> tensor<5xf32>
    %12 = stablehlo.convert %11 : tensor<5xf32>
    %13 = stablehlo.reshape %12 : (tensor<5xf32>) -> tensor<5xf32>
    return %13 : tensor<5xf32>
  }
}
