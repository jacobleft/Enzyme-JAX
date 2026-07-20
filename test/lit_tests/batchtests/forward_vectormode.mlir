// RUN: enzymexlamlir-opt %s --enzyme-batch --enzyme --canonicalize | FileCheck %s

// Regression for composing `enzyme.batch` with a width-2 forward derivative
// whose rule contains an operand-less floating constant. The generated
// constant must be width-stacked before it is combined with a tangent.
module {
  func.func @scalar_rule(%arg0: tensor<f32>) -> tensor<f32> {
    %0 = stablehlo.tanh %arg0 : tensor<f32>
    return %0 : tensor<f32>
  }

  func.func @batched_rule(%arg0: tensor<4xf32>) -> tensor<4xf32> {
    %0 = enzyme.batch @scalar_rule(%arg0) {batch_shape = array<i64: 4>} : (tensor<4xf32>) -> tensor<4xf32>
    return %0 : tensor<4xf32>
  }

  func.func @main(%arg0: tensor<4xf32>, %arg1: tensor<2x4xf32>) -> tensor<2x4xf32> {
    %0 = enzyme.fwddiff @batched_rule(%arg0, %arg1) {activity = [#enzyme<activity enzyme_dup>], ret_activity = [#enzyme<activity enzyme_dupnoneed>], width = 2 : i64} : (tensor<4xf32>, tensor<2x4xf32>) -> tensor<2x4xf32>
    return %0 : tensor<2x4xf32>
  }
}

// CHECK-LABEL: func.func private @fwddiffe2batched_rule
// CHECK: stablehlo.constant dense<1.000000e+00> : tensor<2x4xf32>
// CHECK: "enzyme.broadcast"(%arg0) <{shape = array<i64: 2>}> : (tensor<4xf32>) -> tensor<2x4xf32>
// CHECK: stablehlo.tanh
// CHECK: stablehlo.multiply
