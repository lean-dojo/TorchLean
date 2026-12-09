module @a_inference__lambda__50__.1 {
  func.func @main(%arg0: tensor<5x3xf32>, %arg1: tensor<4xi32>) -> tensor<4x3xf32> {
    %0 = stablehlo.reshape %arg0 : (tensor<5x3xf32>) -> tensor<5x3xf32>
    %1 = stablehlo.reshape %arg1 : (tensor<4xi32>) -> tensor<4xi32>
    %2 = "stablehlo.gather"(%0, %1) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1, 3>}> : (tensor<5x3xf32>, tensor<4xi32>) -> tensor<4x3xf32>
    %cst = stablehlo.constant dense<2.000000e+00> : tensor<f32>
    %3 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<4x3xf32>
    %4 = stablehlo.multiply %2, %3 : tensor<4x3xf32>
    %5 = stablehlo.reshape %4 : (tensor<4x3xf32>) -> tensor<4x3xf32>
    return %5 : tensor<4x3xf32>
  }
}
