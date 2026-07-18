// RUN: enzymexlamlir-opt %s --enzyme-batch --enzyme --canonicalize | FileCheck %s

// Regression test for composing a Reactant `enzyme.batch` elementwise broadcast
// with a width-2 forward derivative.  The batch pass first turns `@scalar_tanh`
// into a tensor<4xf32> function; forward AD then needs to broadcast the primal
// into tensor<2x4xf32> before combining it with the tangent.
module {
  func.func @scalar_tanh(%arg0: tensor<f32>) -> tensor<f32> {
    %0 = stablehlo.tanh %arg0 : tensor<f32>
    return %0 : tensor<f32>
  }

  func.func @batched_tanh(%arg0: tensor<4xf32>) -> tensor<4xf32> {
    %0 = enzyme.batch @scalar_tanh(%arg0) {batch_shape = array<i64: 4>} : (tensor<4xf32>) -> tensor<4xf32>
    return %0 : tensor<4xf32>
  }

  func.func @main(%arg0: tensor<4xf32>, %arg1: tensor<2x4xf32>) -> tensor<2x4xf32> {
    %0 = enzyme.fwddiff @batched_tanh(%arg0, %arg1) {activity = [#enzyme<activity enzyme_dup>], ret_activity = [#enzyme<activity enzyme_dupnoneed>], width = 2 : i64} : (tensor<4xf32>, tensor<2x4xf32>) -> tensor<2x4xf32>
    return %0 : tensor<2x4xf32>
  }
}

// CHECK-LABEL: func.func private @fwddiffe2batched_tanh
// CHECK: stablehlo.constant dense<1.000000e+00> : tensor<2x4xf32>
// CHECK: "enzyme.broadcast"(%arg0) <{shape = array<i64: 2>}> : (tensor<4xf32>) -> tensor<2x4xf32>
// CHECK: stablehlo.tanh
// CHECK: stablehlo.multiply
