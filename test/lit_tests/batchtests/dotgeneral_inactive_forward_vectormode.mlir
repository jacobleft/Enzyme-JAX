// RUN: enzymexlamlir-opt %s --enzyme | FileCheck %s

// A width-stacked tangent through a dot with a constant left operand.  The
// primal result already has two dimensions, as in Lux.Dense after its input is
// normalized to a singleton batch.  The inactive contribution must be a
// tensor<4x4x1xf32>, not a primal tensor or a second width-broadcast.
module {
  func.func @dot(%weights: tensor<4x4xf32>, %input: tensor<4x1xf32>) -> tensor<4x1xf32> {
    %0 = stablehlo.dot_general %weights, %input, contracting_dims = [1] x [0] : (tensor<4x4xf32>, tensor<4x1xf32>) -> tensor<4x1xf32>
    return %0 : tensor<4x1xf32>
  }

  func.func @main(%weights: tensor<4x4xf32>, %input: tensor<4x1xf32>, %dinput: tensor<4x4x1xf32>) -> tensor<4x4x1xf32> {
    %0 = enzyme.fwddiff @dot(%weights, %input, %dinput) {activity = [#enzyme<activity enzyme_const>, #enzyme<activity enzyme_dup>], ret_activity = [#enzyme<activity enzyme_dupnoneed>], width = 4 : i64} : (tensor<4x4xf32>, tensor<4x1xf32>, tensor<4x4x1xf32>) -> tensor<4x4x1xf32>
    return %0 : tensor<4x4x1xf32>
  }
}

// CHECK-LABEL: func.func private @fwddiffe4dot
// CHECK: stablehlo.constant dense<0.000000e+00> : tensor<4x4x1xf32>
// CHECK: "enzyme.broadcast"(%arg0) <{shape = array<i64: 4>}> : (tensor<4x4xf32>) -> tensor<4x4x4xf32>
// CHECK: stablehlo.dot_general {{.*}} : (tensor<4x4x4xf32>, tensor<4x4x1xf32>) -> tensor<4x4x1xf32>
// CHECK: stablehlo.add {{.*}} : tensor<4x4x1xf32>
