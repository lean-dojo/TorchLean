module @IrToHlo.53 {
  func.func @main(%arg0: tensor<3xi64>, %arg1: tensor<4x3xf32>) -> (tensor<3x3xf32>, tensor<4xi64>) {
    %c = stablehlo.constant dense<4> : tensor<3xi64>
    %c_0 = stablehlo.constant dense<0> : tensor<i32>
    %cst = stablehlo.constant dense<0xFF800000> : tensor<f32>
    %cst_1 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %c_2 = stablehlo.constant dense<0> : tensor<3xi64>
    %0 = stablehlo.compare LT, %arg0, %c_2 : (tensor<3xi64>, tensor<3xi64>) -> tensor<3xi1>
    %1 = stablehlo.add %arg0, %c : tensor<3xi64>
    %2 = stablehlo.select %0, %1, %arg0 : tensor<3xi1>, tensor<3xi64>
    %3 = stablehlo.reshape %2 : (tensor<3xi64>) -> tensor<3x1xi64>
    %4 = "stablehlo.gather"(%arg1, %3) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1, 3>}> : (tensor<4x3xf32>, tensor<3x1xi64>) -> tensor<3x3xf32>
    %5 = "stablehlo.reduce_window"(%4, %cst_1) <{base_dilations = array<i64: 1, 1>, padding = dense<[[2, 0], [0, 0]]> : tensor<2x2xi64>, window_dilations = array<i64: 1, 1>, window_dimensions = array<i64: 3, 1>, window_strides = array<i64: 1, 1>}> ({
    ^bb0(%arg2: tensor<f32>, %arg3: tensor<f32>):
      %10 = stablehlo.add %arg2, %arg3 : tensor<f32>
      stablehlo.return %10 : tensor<f32>
    }) : (tensor<3x3xf32>, tensor<f32>) -> tensor<3x3xf32>
    %6 = stablehlo.iota dim = 0 : tensor<3xi32>
    %7 = stablehlo.broadcast_in_dim %6, dims = [1] : (tensor<3xi32>) -> tensor<4x3xi32>
    %8:2 = stablehlo.reduce(%arg1 init: %cst), (%7 init: %c_0) across dimensions = [1] : (tensor<4x3xf32>, tensor<4x3xi32>, tensor<f32>, tensor<i32>) -> (tensor<4xf32>, tensor<4xi32>)
     reducer(%arg2: tensor<f32>, %arg4: tensor<f32>) (%arg3: tensor<i32>, %arg5: tensor<i32>)  {
      %10 = stablehlo.compare GE, %arg2, %arg4 : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %11 = stablehlo.select %10, %arg2, %arg4 : tensor<i1>, tensor<f32>
      %12 = stablehlo.compare EQ, %arg2, %arg4 : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %13 = stablehlo.minimum %arg3, %arg5 : tensor<i32>
      %14 = stablehlo.select %10, %arg3, %arg5 : tensor<i1>, tensor<i32>
      %15 = stablehlo.select %12, %13, %14 : tensor<i1>, tensor<i32>
      stablehlo.return %11, %15 : tensor<f32>, tensor<i32>
    }
    %9 = stablehlo.convert %8#1 : (tensor<4xi32>) -> tensor<4xi64>
    return %5, %9 : tensor<3x3xf32>, tensor<4xi64>
  }
}
