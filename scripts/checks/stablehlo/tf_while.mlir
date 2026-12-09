module @a_inference__lambda__135__.6 {
  func.func private @while_cond_101_const_0__.3(%arg0: tensor<i32>, %arg1: tensor<i32>, %arg2: tensor<i32>, %arg3: tensor<4xf32>) -> tensor<i1> {
    %c = stablehlo.constant dense<5> : tensor<i32>
    %0 = stablehlo.compare LT, %arg2, %c : (tensor<i32>, tensor<i32>) -> tensor<i1>
    %1 = stablehlo.reshape %0 : (tensor<i1>) -> tensor<i1>
    return %1 : tensor<i1>
  }
  func.func private @cond_wrapper.4(%arg0: tensor<i32>, %arg1: tensor<i32>, %arg2: tensor<i32>, %arg3: tensor<4xf32>) -> tensor<i1> {
    %0 = call @while_cond_101_const_0__.3(%arg0, %arg1, %arg2, %arg3) : (tensor<i32>, tensor<i32>, tensor<i32>, tensor<4xf32>) -> tensor<i1>
    return %0 : tensor<i1>
  }
  func.func private @while_body_102_const_0__.5(%arg0: tensor<i32>, %arg1: tensor<i32>, %arg2: tensor<i32>, %arg3: tensor<4xf32>) -> (tensor<i32>, tensor<i32>, tensor<i32>, tensor<4xf32>) {
    %c = stablehlo.constant dense<1> : tensor<i32>
    %0 = stablehlo.add %arg0, %c : tensor<i32>
    %1 = stablehlo.reshape %0 : (tensor<i32>) -> tensor<i32>
    %2 = stablehlo.reshape %arg1 : (tensor<i32>) -> tensor<i32>
    %c_0 = stablehlo.constant dense<1> : tensor<i32>
    %3 = stablehlo.add %arg2, %c_0 : tensor<i32>
    %4 = stablehlo.reshape %3 : (tensor<i32>) -> tensor<i32>
    %cst = stablehlo.constant dense<1.500000e+00> : tensor<f32>
    %5 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %6 = stablehlo.multiply %arg3, %5 : tensor<4xf32>
    %cst_1 = stablehlo.constant dense<1.000000e+00> : tensor<f32>
    %7 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %8 = stablehlo.add %6, %7 : tensor<4xf32>
    %9 = stablehlo.reshape %8 : (tensor<4xf32>) -> tensor<4xf32>
    return %1, %2, %4, %9 : tensor<i32>, tensor<i32>, tensor<i32>, tensor<4xf32>
  }
  func.func @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
    %c = stablehlo.constant dense<0> : tensor<i32>
    %c_0 = stablehlo.constant dense<-1> : tensor<i32>
    %c_1 = stablehlo.constant dense<0> : tensor<i32>
    %c_2 = stablehlo.constant dense<0> : tensor<i32>
    %c_3 = stablehlo.constant dense<-1> : tensor<i32>
    %c_4 = stablehlo.constant dense<0> : tensor<i32>
    %0 = stablehlo.reshape %arg0 : (tensor<4xf32>) -> tensor<4xf32>
    %1:4 = stablehlo.while(%iterArg = %c_2, %iterArg_5 = %c_3, %iterArg_6 = %c_4, %iterArg_7 = %0) : tensor<i32>, tensor<i32>, tensor<i32>, tensor<4xf32>
    cond {
      %3 = func.call @while_cond_101_const_0__.3(%iterArg, %iterArg_5, %iterArg_6, %iterArg_7) : (tensor<i32>, tensor<i32>, tensor<i32>, tensor<4xf32>) -> tensor<i1>
      stablehlo.return %3 : tensor<i1>
    } do {
      %c_8 = stablehlo.constant dense<1> : tensor<i32>
      %3 = stablehlo.add %iterArg, %c_8 : tensor<i32>
      %4 = stablehlo.reshape %3 : (tensor<i32>) -> tensor<i32>
      %5 = stablehlo.reshape %iterArg_5 : (tensor<i32>) -> tensor<i32>
      %c_9 = stablehlo.constant dense<1> : tensor<i32>
      %6 = stablehlo.add %iterArg_6, %c_9 : tensor<i32>
      %7 = stablehlo.reshape %6 : (tensor<i32>) -> tensor<i32>
      %cst = stablehlo.constant dense<1.500000e+00> : tensor<f32>
      %8 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<4xf32>
      %9 = stablehlo.multiply %iterArg_7, %8 : tensor<4xf32>
      %cst_10 = stablehlo.constant dense<1.000000e+00> : tensor<f32>
      %10 = stablehlo.broadcast_in_dim %cst_10, dims = [] : (tensor<f32>) -> tensor<4xf32>
      %11 = stablehlo.add %9, %10 : tensor<4xf32>
      %12 = stablehlo.reshape %11 : (tensor<4xf32>) -> tensor<4xf32>
      stablehlo.return %4, %5, %7, %12 : tensor<i32>, tensor<i32>, tensor<i32>, tensor<4xf32>
    }
    %2 = stablehlo.reshape %1#3 : (tensor<4xf32>) -> tensor<4xf32>
    return %2 : tensor<4xf32>
  }
}
